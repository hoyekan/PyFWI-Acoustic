"""Armijo line search and matrix-free Gauss-Newton inversion."""

import numpy as np

from ._inversion import FWI as BaseFWI
from ._numerics import MemoizeJac, source_samples, validate_source_sampling
from . import fwi_tools as tools


def linesearch(
    fun,
    fprime,
    xk,
    pk,
    gk=None,
    fval_old=None,
    f_max=30,
    alpha0=None,
    show=False,
    min_alpha=1e-12,
    args=(),
):
    """Armijo step with min_alpha measured relative to the initial step."""
    x = np.asarray(xk, dtype=float)
    direction = np.asarray(pk, dtype=float)
    gradient = np.asarray(fprime(x, *args) if gk is None else gk)
    initial = float(fun(x, *args) if fval_old is None else fval_old)
    slope = float(np.dot(gradient, direction))
    if not np.isfinite(initial) or not np.isfinite(slope) or slope >= 0:
        return 0.0, initial, gradient
    if alpha0 is None or alpha0 <= 0:
        alpha0 = (
            0.01
            * max(float(np.max(np.abs(x))), 1.0)
            / max(float(np.max(np.abs(direction))), 1e-30)
        )
    alpha = float(alpha0)
    minimum = alpha * min_alpha
    for _ in range(f_max):
        trial = x + alpha * direction
        if np.array_equal(trial, x):
            break
        try:
            value = float(fun(trial, *args))
        except (ValueError, FloatingPointError):
            value = np.inf
        if (
            np.isfinite(value)
            and value < initial
            and value <= initial + 1e-4 * alpha * slope
        ):
            return alpha, value, fprime(trial, *args)
        alpha *= 0.5
        if alpha < minimum:
            break
    return 0.0, initial, gradient


class FWI(BaseFWI):
    """Gauss-Newton for L2 data, with velocity and density tangent directions."""

    def __init__(
        self,
        d_obs,
        inpa,
        src,
        rec_loc,
        model_shape,
        n_well_rec=0,
        chpr=10,
        components=0,
    ):
        if inpa.get("cost_function_type", "l2") != "l2":
            raise ValueError("Gauss-Newton currently supports l2 data misfit only.")
        super().__init__(
            d_obs, inpa, src, rec_loc, model_shape, components, chpr, n_well_rec
        )
        self.cg_maxiter = int(inpa.get("cg_maxiter", 10))
        self.gn_damping = float(inpa.get("gn_damping", 0.0))
        if (
            self.cg_maxiter < 1
            or not np.isfinite(self.gn_damping)
            or self.gn_damping < 0
        ):
            raise ValueError("cg_maxiter must be positive and gn_damping non-negative.")

    def __call__(
        self, m0, method="gn", iter=5, freqs=(None,), n_params=2, k_0=1, k_end=3
    ):
        aliases = {"0": "sd", "3": "gn"}
        return super().__call__(
            m0, aliases.get(str(method), method), iter, freqs, n_params, k_0, k_end
        )

    def run(self, *args, **kwargs):
        return self(*args, **kwargs)

    def hessian_vector_product(self, m_vec, v_vec, freq=None):
        """Apply J_model.T @ C_data @ J_model in physical model coordinates."""
        model = tools.vec2vel_dict(m_vec, self.nz, self.nx)
        core = self._core_slice()
        validate_source_sampling(self.src, float(self.dh), self.dt_ext)
        samples = source_samples(self.src, self.nt_ext).astype(np.float32)
        if (
            not getattr(self, "_has_forward", False)
            or not np.array_equal(self._forward_source, samples)
            or not np.array_equal(self.vp[core], np.asarray(model["vp"], np.float32))
            or not np.array_equal(self.rho[core], np.asarray(model["rho"], np.float32))
        ):
            self.forward_modeling(model)
        tangent = self.born_modeling(tools.vec2vel_dict(v_vec, self.nz, self.nx))["p"]
        action = self.gradient({"p": -self.data_hessian(tangent, freq)})
        return tools.vel_dict2vec(action) + self.gn_damping * np.asarray(v_vec)

    def truncated_cg(
        self, m_current, grad, max_iter=None, tol=1e-3, freq=None, active=None
    ):
        """Solve a restricted positive-semidefinite system, updating the residual each step."""
        indices = np.arange(len(grad)) if active is None else np.asarray(active)
        rhs = -np.asarray(grad, dtype=float)[indices]
        result = np.zeros_like(rhs)
        residual = rhs.copy()
        direction = residual.copy()
        norm0 = np.linalg.norm(rhs)
        if norm0 == 0:
            return np.zeros_like(grad, dtype=float)
        for _ in range(self.cg_maxiter if max_iter is None else max_iter):
            full = np.zeros_like(grad, dtype=float)
            full[indices] = direction
            action = self.hessian_vector_product(m_current, full, freq)[indices]
            curvature = np.dot(direction, action)
            if curvature <= 0 or not np.isfinite(curvature):
                break
            norm_squared = np.dot(residual, residual)
            alpha = norm_squared / curvature
            result += alpha * direction
            next_residual = residual - alpha * action
            if np.linalg.norm(next_residual) <= tol * norm0:
                break
            direction = (
                next_residual
                + np.dot(next_residual, next_residual) / norm_squared * direction
            )
            residual = next_residual
        full = np.zeros_like(grad, dtype=float)
        full[indices] = result if np.any(result) else rhs
        return full

    def gauss_newton(self, m0, ITER, freq, n_params=2, k0=0, k_end=2):
        model = np.array(m0, dtype=float, copy=True)
        self._validate_initial_vector(model, k0, k_end)
        if not hasattr(self, "optimizer_status"):
            self.optimizer_status = []
        history = []
        for block in range(k0, k_end, n_params):
            start, end = block * self.n_elements, (block + n_params) * self.n_elements
            active = np.arange(start, end)
            before, after = model[:start].copy(), model[end:].copy()
            bounds = self._bounds(block, n_params)
            steps = evaluations = 0
            reason = "limit" if ITER else "evaluation_only"
            for _ in range(ITER):
                # Fresh evaluation is essential: previous line-search trials may
                # have left checkpoints at a different model.
                cost, local_gradient = self.fprime_single(
                    model[start:end], before, after, freq
                )
                evaluations += 1
                if not np.any(local_gradient):
                    reason = "stationary"
                    break
                gradient = np.zeros_like(model)
                gradient[start:end] = local_gradient
                direction = self.truncated_cg(model, gradient, freq=freq, active=active)
                if np.dot(gradient, direction) >= 0:
                    direction = -gradient
                objective = MemoizeJac(
                    lambda x: self._bounded_objective(x, before, after, freq, bounds)
                )
                alpha, cost, _ = linesearch(
                    objective,
                    objective.derivative,
                    model[start:end],
                    direction[start:end],
                    local_gradient,
                    fval_old=cost,
                    alpha0=1.0,
                )
                model[start:end] += alpha * direction[start:end]
                evaluations += objective.evaluations
                if alpha == 0:
                    reason = "line_search_failed"
                    break
                steps += 1
            if ITER == 0:
                cost, _ = self.fprime_single(model[start:end], before, after, freq)
                evaluations += 1
            self.optimizer_status.append(
                dict(
                    method="gn",
                    frequency=freq,
                    block=block,
                    status=reason,
                    iterations=steps,
                    evaluations=evaluations,
                )
            )
            history.append(float(cost))
        return model, history
