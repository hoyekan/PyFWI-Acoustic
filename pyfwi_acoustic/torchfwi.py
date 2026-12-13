from copy import copy

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from . import processing as process


class Fwi(torch.autograd.Function):
    """
    Fwi is a custom function to integrate PyFWI with PyTorch.
    The gradient of the cost function with respect to acoustic model parameters
    is obtained using the adjoint-state method.
    The propagator must use raw gradients: g_smooth=0 and energy_balancing=False.

    Parameters
    ----------
    W : wave_propagation.WavePropagator
        The OpenCL WavePropagator instance used for forward modeling and
        adjoint-state backpropagation.
    vp : Tensor
        P-wave velocity
    rho : Tensor
        Density

    Returns
    -------
    p : Tensor
        Acoustic pressure wavefield
    """

    @staticmethod
    def forward(ctx, W, vp, rho):
        if vp.device != rho.device or vp.dtype != rho.dtype:
            raise ValueError("vp and rho must use the same device and dtype.")
        if vp.dtype not in (torch.float32, torch.float64):
            raise ValueError("vp and rho must use float32 or float64.")
        if (vp.requires_grad or rho.requires_grad) and W.nchp < 2:
            raise ValueError("Autograd requires chpr > 0 for checkpoint replay.")
        if W.g_smooth or W.energy_balancing:
            raise ValueError(
                "Autograd requires raw gradients: disable g_smooth and energy_balancing."
            )

        # 1. Package acoustic parameters into dictionary
        model = {
            "vp": vp.detach().cpu().numpy().astype(np.float32),
            "rho": rho.detach().cpu().numpy().astype(np.float32),
        }

        # 2. Call the OpenCL forward modelling engine
        db_obs = W.forward_modeling(
            model, show=False
        )  # show=True can show wave propagation

        # 3. Save the propagator instance for the backward pass
        ctx.WavePropagator = W
        ctx.model = model
        ctx.generation = W._forward_generation
        # Each autograd call owns its source samples even when W is reused.
        ctx.source = copy(W.src)
        ctx.source.w = W._forward_source.copy()
        ctx.source.w.setflags(write=False)
        ctx.save_for_backward(vp, rho)

        # 4. Return the acoustic pressure field as a PyTorch Tensor
        return torch.as_tensor(db_obs["p"], device=vp.device, dtype=vp.dtype)

    @staticmethod
    @once_differentiable
    def backward(ctx, adj_p):
        """
        backward calculates the gradient of cost function with
        respect to model parameters

        Parameters
        ----------
        adj_p : Tensor
            Adjoint source / gradient of loss with respect to recorded pressure

        Returns
        -------
        tuple of Tensors
            Gradients of the cost function w.r.t. inputs: (W, vp, rho)
        """
        # 1. Detach and convert PyTorch tensor to NumPy array
        vp, rho = ctx.saved_tensors
        if ctx.WavePropagator._forward_generation != ctx.generation:
            source = ctx.WavePropagator.src
            try:
                ctx.WavePropagator.src = ctx.source
                ctx.WavePropagator.forward_modeling(ctx.model)
            finally:
                ctx.WavePropagator.src = source
        adj_p_np = adj_p.detach().cpu().numpy()

        # 2. Reshape from (nt, nr, ns) to (nt, nr * ns) if necessary
        # The OpenCL engine expects 2D arrays: Time x (Receivers * Sources)
        if adj_p_np.ndim == 3:
            (nt, nr, ns) = adj_p_np.shape
            adj_p_np = np.reshape(adj_p_np, (nt, nr * ns), order="F")

        # 3. Format the residual using PyFWI's processing module.
        # PyTorch passes adj_p = dL/d(p_pred) = p_pred - p_obs.
        # The FWI adjoint source convention requires -(p_pred - p_obs) = p_obs - p_pred,
        # so we negate adj_p_np before passing it to the OpenCL gradient engine.
        adj_src = process.prepare_residual({"p": -adj_p_np}, s=1.0)

        # 4. Call the OpenCL adjoint-state gradient engine
        result = ctx.WavePropagator.gradient(adj_src, show=False)

        # 5. Return gradients. Order MUST match the `forward` signature: (W, vp, rho)
        return (
            None,
            torch.as_tensor(result["vp"], device=vp.device, dtype=vp.dtype),
            torch.as_tensor(result["rho"], device=rho.device, dtype=rho.dtype),
        )
