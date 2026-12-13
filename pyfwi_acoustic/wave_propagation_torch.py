## The PyTorch code is a highly optimized engine for generating synthetic seismograms (d_obs or d_est)

import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn.functional as F

from . import fwi_tools as tools
from ._numerics import (
    density_sampling,
    recording_samples,
    source_samples,
    validate_source_sampling,
)


class Fdm:
    def __init__(self, order):
        self._order = order
        if order == 4:
            self._c1 = 9 / 8
            self._c2 = -1 / 24
            self._c3 = 0
            self._c4 = 0
        elif order == 8:
            # Exact 8th-order staggered-grid Taylor coefficients
            # (c1 + 3*c2 + 5*c3 + 7*c4 = 1 exactly; matches fwi_tools.Fdm)
            self._c1 = 1225 / 1024
            self._c2 = -245 / 3072
            self._c3 = 49 / 5120
            self._c4 = -5 / 7168
        else:
            raise AssertionError("Order of the derivative has be either 4 or 8!")

    # Match each spatial derivative to its requested staggered stencil order.
    def dzp(self, *args):
        return self.dzp4(*args) if self._order == 4 else self.dzp8(*args)

    def dzm(self, *args):
        return self.dzm4(*args) if self._order == 4 else self.dzm8(*args)

    def dxp(self, *args):
        return self.dxp4(*args) if self._order == 4 else self.dxp8(*args)

    def dxm(self, *args):
        return self.dxm4(*args) if self._order == 4 else self.dxm8(*args)

    # NOTE: In PyTorch 2D arrays, indexing is [z, x].
    # F.pad format is (pad_left_x, pad_right_x, pad_top_z, pad_bottom_z)
    def dxm4(self, x, dx):
        # Backward difference in x
        y = (
            self._c1 * (x[2:-2, 2:-2] - x[2:-2, 1:-3])
            + self._c2 * (x[2:-2, 3:-1] - x[2:-2, :-4])
        ) / dx
        return F.pad(input=y, pad=(2, 2, 2, 2), mode="constant", value=0)

    def dxp4(self, x, dx):
        # Forward difference in x
        y = (
            self._c1 * (x[2:-2, 3:-1] - x[2:-2, 2:-2])
            + self._c2 * (x[2:-2, 4:] - x[2:-2, 1:-3])
        ) / dx
        return F.pad(input=y, pad=(2, 2, 2, 2), mode="constant", value=0)

    def dzm4(self, x, dx):
        # Backward difference in z
        y = (
            self._c1 * (x[2:-2, 2:-2] - x[1:-3, 2:-2])
            + self._c2 * (x[3:-1, 2:-2] - x[:-4, 2:-2])
        ) / dx
        return F.pad(input=y, pad=(2, 2, 2, 2), mode="constant", value=0)

    def dzp4(self, x, dx):
        # Forward difference in z
        y = (
            self._c1 * (x[3:-1, 2:-2] - x[2:-2, 2:-2])
            + self._c2 * (x[4:, 2:-2] - x[1:-3, 2:-2])
        ) / dx
        return F.pad(input=y, pad=(2, 2, 2, 2), mode="constant", value=0)

    def dxm8(self, x, dx):
        # 8th-order backward difference in x (mirrors fwi_tools.Fdm._dxm8)
        y = (
            self._c1 * (x[4:-4, 4:-4] - x[4:-4, 3:-5])
            + self._c2 * (x[4:-4, 5:-3] - x[4:-4, 2:-6])
            + self._c3 * (x[4:-4, 6:-2] - x[4:-4, 1:-7])
            + self._c4 * (x[4:-4, 7:-1] - x[4:-4, :-8])
        ) / dx
        return F.pad(input=y, pad=(4, 4, 4, 4), mode="constant", value=0)

    def dxp8(self, x, dx):
        # 8th-order forward difference in x (mirrors fwi_tools.Fdm._dxp8)
        y = (
            self._c1 * (x[4:-4, 5:-3] - x[4:-4, 4:-4])
            + self._c2 * (x[4:-4, 6:-2] - x[4:-4, 3:-5])
            + self._c3 * (x[4:-4, 7:-1] - x[4:-4, 2:-6])
            + self._c4 * (x[4:-4, 8:] - x[4:-4, 1:-7])
        ) / dx
        return F.pad(input=y, pad=(4, 4, 4, 4), mode="constant", value=0)

    def dzm8(self, x, dx):
        # 8th-order backward difference in z (mirrors fwi_tools.Fdm._dzm8)
        y = (
            self._c1 * (x[4:-4, 4:-4] - x[3:-5, 4:-4])
            + self._c2 * (x[5:-3, 4:-4] - x[2:-6, 4:-4])
            + self._c3 * (x[6:-2, 4:-4] - x[1:-7, 4:-4])
            + self._c4 * (x[7:-1, 4:-4] - x[:-8, 4:-4])
        ) / dx
        return F.pad(input=y, pad=(4, 4, 4, 4), mode="constant", value=0)

    def dzp8(self, x, dx):
        # 8th-order forward difference in z (mirrors fwi_tools.Fdm._dzp8)
        y = (
            self._c1 * (x[5:-3, 4:-4] - x[4:-4, 4:-4])
            + self._c2 * (x[6:-2, 4:-4] - x[3:-5, 4:-4])
            + self._c3 * (x[7:-1, 4:-4] - x[2:-6, 4:-4])
            + self._c4 * (x[8:, 4:-4] - x[1:-7, 4:-4])
        ) / dx
        return F.pad(input=y, pad=(4, 4, 4, 4), mode="constant", value=0)


class WavePreparation:
    """Torch simulation setup, using the same fixed CFL and source quadrature as OpenCL."""

    def __init__(
        self,
        inpa,
        src,
        rec_loc,
        model_shape,
        n_well_rec=0,
        chpr=0,
        components=0,
        device="cpu",
    ):
        from ._numerics import (
            STAGGERED_COEFFICIENTS,
            internal_time_step,
            positive_scalar,
        )

        self.device = torch.device(device)
        self.src = src
        self.dh = positive_scalar(inpa["dh"], "dh")
        self.dt_ext = positive_scalar(inpa["dt"], "dt")
        validate_source_sampling(src, self.dh, self.dt_ext)
        self.t = positive_scalar(inpa["t"], "t")
        order = inpa.get("sdo", 8)
        if order not in STAGGERED_COEFFICIENTS:
            raise ValueError("sdo must be 4 or 8.")
        self.order = order
        self.half = order // 2
        self.max_velocity = positive_scalar(
            inpa.get("max_velocity", 6000.0), "max_velocity"
        )
        safety = positive_scalar(inpa.get("cfl_safety", 0.9), "cfl_safety")
        if safety > 1:
            raise ValueError("cfl_safety must not exceed 1.")
        self.nt_ext = recording_samples(inpa["t"], inpa["dt"])
        self.density_sampling = density_sampling(inpa)
        if self.nt_ext < 2:
            raise ValueError("Require t >= dt.")
        if len(model_shape) != 2 or any(int(n) != n or n <= order for n in model_shape):
            raise ValueError(
                "model_shape must contain two integer dimensions larger than sdo."
            )
        self.nz, self.nx = map(int, model_shape)
        self.npml = inpa.get("npml", 0)
        if int(self.npml) != self.npml or self.npml < 0:
            raise ValueError("npml must be a non-negative integer.")
        self.npml = int(self.npml)
        self.tnz, self.tnx = self.nz + 2 * self.npml, self.nx + 2 * self.npml
        self.srcx, self.srcz = src.i + self.npml, src.j + self.npml
        self.ns = len(src.i)
        if np.iscomplexobj(rec_loc):
            raise ValueError("Receiver coordinates must be real-valued.")
        locations = np.asarray(rec_loc, dtype=float)
        if (
            locations.ndim != 2
            or locations.shape[1] != 2
            or len(locations) == 0
            or not np.isfinite(locations).all()
        ):
            raise ValueError("rec_loc must be a nonempty finite (nr, 2) array.")
        self.nr = len(locations)
        receivers = np.rint(locations / self.dh).astype(np.int64)
        self.rec_x = receivers[:, 0] + self.npml
        self.rec_z = receivers[:, 1] + self.npml
        for x, z in ((self.srcx, self.srcz), (self.rec_x, self.rec_z)):
            if (
                np.any(x < max(self.half, self.npml))
                or np.any(z < max(self.half, self.npml))
                or np.any(x >= min(self.tnx - self.half, self.npml + self.nx))
                or np.any(z >= min(self.tnz - self.half, self.npml + self.nz))
            ):
                raise ValueError(
                    "Source or receiver lies outside the active physical grid."
                )
        if components not in (None, 0, 1):
            raise ValueError("Only pressure recording is supported.")
        self.seismo_shape = inpa.get("seismogram_shape", "2d")
        if self.seismo_shape not in ("2d", "3d"):
            raise ValueError("seismogram_shape must be 2d or 3d.")
        self.dx_pml, self.dz_pml = tools.pml_construction(
            self.tnz,
            self.tnx,
            self.dh,
            self.dh,
            self.npml,
            inpa.get("pmlR", 1e-5),
            inpa.get("pml_dir", 2),
        )
        self.dt, self.dt_scale = internal_time_step(
            self.dt_ext,
            self.dh,
            order,
            self.max_velocity,
            safety,
            self.dx_pml,
            self.dz_pml,
        )
        self.nt = (self.nt_ext - 1) * self.dt_scale + 1


class WavePropagator(WavePreparation, Fdm):
    """Differentiable tensor forward model; NumPy input returns NumPy data.

    Autograd stores the operations needed for differentiation. The ``chpr``
    argument does not implement checkpoint replay in this tensor engine.
    """

    def __init__(
        self,
        inpa,
        src,
        rec_loc,
        model_shape,
        n_well_rec=0,
        chpr=0,
        components=0,
        device="cpu",
    ):
        WavePreparation.__init__(
            self, inpa, src, rec_loc, model_shape, n_well_rec, chpr, components, device
        )
        Fdm.__init__(self, self.order)

    def forward_modeling(self, model0, show=False):
        validate_source_sampling(self.src, self.dh, self.dt_ext)
        wavelet = source_samples(self.src, self.nt_ext)
        tensor_input = any(torch.is_tensor(value) for value in model0.values())
        template = next(
            (value for value in model0.values() if torch.is_tensor(value)), None
        )
        device = self.device if template is None else template.device
        dtype = torch.float32 if template is None else template.dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Model tensors must use float32 or float64.")
        fields = {}
        for name in ("vp", "rho"):
            if name not in model0:
                raise ValueError(f"Model must contain '{name}'.")
            raw = model0[name]
            if torch.is_complex(raw) if torch.is_tensor(raw) else np.iscomplexobj(raw):
                raise ValueError("Model must be real-valued.")
            value = torch.as_tensor(raw, dtype=dtype, device=device)
            if (
                value.shape != (self.nz, self.nx)
                or not torch.isfinite(value).all()
                or torch.any(value <= 0)
            ):
                raise ValueError(
                    "Model fields must be finite, positive, and match model_shape."
                )
            fields[name] = expand_model(
                value, self.tnz, self.tnx, self.npml, tensor="torch"
            )
        vp, rho = fields["vp"], fields["rho"]
        effective_bound = torch.sqrt(torch.max(rho * vp**2) / torch.min(rho))
        if effective_bound.item() > self.max_velocity * (1 + 1e-7):
            raise ValueError("Model exceeds max_velocity, including density contrast.")
        kappa = rho * vp**2
        if self.density_sampling == "face":
            bx = 1 / (0.5 * rho + 0.5 * torch.cat((rho[:, :1], rho[:, :-1]), dim=1))
            bz = 1 / (0.5 * rho + 0.5 * torch.cat((rho[:1], rho[:-1]), dim=0))
        else:
            bx = bz = 1 / rho
        dx = (
            torch.as_tensor(self.dx_pml, dtype=dtype, device=device) * self.max_velocity
        )
        dz = (
            torch.as_tensor(self.dz_pml, dtype=dtype, device=device) * self.max_velocity
        )
        mask = torch.zeros_like(vp)
        mask[self.half : -self.half, self.half : -self.half] = 1
        dampx = torch.exp(-self.dt * dx) * mask + 1 - mask
        dampz = torch.exp(-self.dt * dz) * mask + 1 - mask
        dampp = torch.exp(-self.dt * (dx + dz)) * mask + 1 - mask
        gathers = []
        for shot in range(self.ns):
            p, vx, vz = (torch.zeros_like(vp) for _ in range(3))
            source_mask = torch.zeros_like(vp)
            source_mask[self.srcz[shot], self.srcx[shot]] = 1
            samples = []
            for step in range(self.nt):
                if step % self.dt_scale == 0:
                    p = (
                        p
                        + self.dt_ext
                        * kappa
                        * float(wavelet[step // self.dt_scale])
                        * source_mask
                    )
                    samples.append(p[self.rec_z, self.rec_x])
                if step == self.nt - 1:
                    break
                vx = dampx * vx - self.dt * bx * self.dxm(p, self.dh)
                vz = dampz * vz - self.dt * bz * self.dzm(p, self.dh)
                p = dampp * p - self.dt * kappa * (
                    self.dxp(vx, self.dh) + self.dzp(vz, self.dh)
                )
                if show and step % 20 == 0:
                    plt.clf()
                    plt.imshow(p.detach().cpu().numpy(), cmap="seismic")
                    plt.pause(0.01)
            gathers.append(torch.stack(samples))
        data = (
            torch.stack(gathers, dim=2)
            if self.seismo_shape == "3d"
            else torch.cat(gathers, dim=1)
        )
        self.seismogram = {"p": data}
        return {"p": data if tensor_input else data.detach().cpu().numpy().copy()}

    forward_propagator = forward_modeling


def expand_model(parameter, TNz, TNx, n_pml=10, tensor="numpy"):
    if tensor == "torch":
        if parameter.ndim != 2 or tuple(np.array(parameter.shape) + 2 * n_pml) != (
            TNz,
            TNx,
        ):
            raise ValueError(
                "Expanded dimensions must match physical shape plus padding."
            )
        return F.pad(parameter[None, None], (n_pml,) * 4, mode="replicate")[0, 0]
    return tools.expand_model(parameter, TNz, TNx, n_pml)


def inj_src(p_b, srcx, srcz, src_val, kappa, dt):
    """Out-of-place pressure injection that preserves autograd history."""
    mask = torch.zeros_like(p_b)
    mask[srcz, srcx] = 1
    return p_b + dt * kappa * src_val * mask
