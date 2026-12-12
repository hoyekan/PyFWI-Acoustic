"""Shared numerical contracts for the acoustic engines and optimizers."""

import numpy as np


STAGGERED_COEFFICIENTS = {
    4: (9 / 8, -1 / 24, 0.0, 0.0),
    8: (1225 / 1024, -245 / 3072, 49 / 5120, -5 / 7168),
}


def positive_scalar(value, name):
    """Validate a real physical scalar without dropping imaginary components."""
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real-valued.")
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0:
        raise ValueError(f"{name} must be a finite positive scalar.")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be finite and positive.") from error
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return value


def validate_source_sampling(source, spacing, recording_dt):
    """Keep source grid indices and wavelet samples on the simulation grid."""
    for name, expected in (("dh", spacing), ("dt", recording_dt)):
        actual = positive_scalar(getattr(source, name), f"Source {name}")
        if not np.isclose(actual, expected, rtol=1e-6, atol=0.0):
            raise ValueError(f"Source {name} must equal the simulation {name}.")


def internal_time_step(
    recording_dt, spacing, order, velocity_bound, safety, dx_profile, dz_profile
):
    """Choose an integer subdivision stable for the damped staggered update.

    In energy-scaled variables, Q = dt * sqrt(R) G sqrt(K). A sufficient
    condition is ||Q||^2 < (1 + min(Sv)) * (1 + min(Sp)); the undamped CFL
    limit alone does not enforce this when sponge attenuation is strong.
    Profiles contain inverse-length damping before multiplication by the fixed
    velocity bound. Only updated cells participate; the outer halo stays zero.
    """
    omega = (
        2
        * velocity_bound
        * sum(abs(c) for c in STAGGERED_COEFFICIENTS[order])
        * np.sqrt(2.0)
        / spacing
    )
    half = order // 2
    x = np.asarray(dx_profile, dtype=float)[half:-half, half:-half] * velocity_bound
    z = np.asarray(dz_profile, dtype=float)[half:-half, half:-half] * velocity_bound
    sigma_v = max(float(np.max(x)), float(np.max(z)))
    sigma_p = float(np.max(x + z))
    first = max(
        1, int(np.ceil(recording_dt / min(0.0006, 2 * safety * (1 - 1e-6) / omega)))
    )

    def stable(subdivision):
        step = recording_dt / subdivision
        bound = np.sqrt((1 + np.exp(-step * sigma_v)) * (1 + np.exp(-step * sigma_p)))
        # Keep a small margin even at safety=1, including float32 coefficient rounding.
        return step * omega <= safety * bound * (1 - 1e-6)

    if stable(first):
        return recording_dt / first, first
    # Twice the undamped subdivision is sufficient even if all damping factors
    # approach zero. Binary search finds the smallest admissible integer.
    lower, upper = first, 2 * first
    while upper - lower > 1:
        middle = (lower + upper) // 2
        if stable(middle):
            upper = middle
        else:
            lower = middle
    return recording_dt / upper, upper


def validate_model(model, shape, max_velocity=None):
    result = {}
    for name in ("vp", "rho"):
        if name not in model:
            raise ValueError(f"Model must contain '{name}'.")
        if np.iscomplexobj(model[name]):
            raise ValueError(f"Model '{name}' must be real-valued.")
        field = np.asarray(model[name], dtype=np.float32)
        if field.shape != tuple(shape):
            raise ValueError(f"Model '{name}' must have shape {tuple(shape)}.")
        if not np.all(np.isfinite(field)) or np.any(field <= 0):
            raise ValueError(f"Model '{name}' must be finite and positive.")
        result[name] = np.ascontiguousarray(field)
    # The existing staggered implementation samples buoyancy without averaging.
    # This conservative bound also accounts for heterogeneous density contrasts.
    effective_bound = np.sqrt(
        np.max(result["rho"].astype(float) * result["vp"].astype(float) ** 2)
        / np.min(result["rho"])
    )
    if max_velocity is not None and effective_bound > max_velocity * (1 + 1e-7):
        raise ValueError(
            "Model exceeds max_velocity (including density contrast); increase this fixed simulation bound."
        )
    return result


def fold_padding(field, padding):
    """Transpose of edge replication: sum padded sensitivities into edge pixels."""
    field = np.asarray(field, dtype=np.float64)
    if padding == 0:
        return field.copy()
    nz, nx = np.array(field.shape) - 2 * padding
    z = np.clip(np.arange(field.shape[0]) - padding, 0, nz - 1)
    x = np.clip(np.arange(field.shape[1]) - padding, 0, nx - 1)
    result = np.zeros((nz, nx), dtype=np.float64)
    np.add.at(result, (z[:, None], x[None, :]), field)
    return result


class MemoizeJac:
    """Cache a value/gradient pair, including changes to the function arguments."""

    def __init__(self, fun):
        self.fun = fun
        self.x = None
        self.args = None
        self.value = self.jac = None

    def compute(self, x, *args):
        unchanged = self.args is not None and len(args) == len(self.args)
        if unchanged:
            unchanged = all(np.array_equal(a, b) for a, b in zip(args, self.args))
        if self.x is not None and np.array_equal(self.x, x) and unchanged:
            return
        # A failed trial must never associate a new key with the previous result.
        trial_x = np.array(x, copy=True)
        trial_args = tuple(np.array(arg, copy=True) for arg in args)
        value, jac = self.fun(x, *args)
        self.x, self.args = trial_x, trial_args
        self.value, self.jac = value, jac

    def __call__(self, x, *args):
        self.compute(x, *args)
        return self.value

    def derivative(self, x, *args):
        self.compute(x, *args)
        return self.jac
