"""Common objective and parameter-block optimization for acoustic FWI."""

import numpy as np
from scipy.optimize import fmin_cg, fmin_l_bfgs_b

from . import fwi_tools as tools
from ._numerics import MemoizeJac, positive_scalar, validate_model
from .processing import prepare_residual
from .wave_propagation import WavePropagator


class FWI(WavePropagator):
    """Invert pressure data with either waveform misfit or compressibility-gradient norm.

    ``grad_coeff`` specifies positive parameter preconditioners for L-BFGS,
    nonlinear CG and steepest descent. Those methods apply a coordinate change,
    keeping returned costs and gradients exact. The Gauss-Newton subclass uses
    physical-coordinate CG without this preconditioner.
    ``k_0`` and ``k_end`` use one-based, end-exclusive parameter-block indices.
    """

    def __init__(
        self,
        d_obs,
        inpa,
        src,
        rec_loc,
        model_shape,
        components=0,
        chpr=10,
        n_well_rec=0,
        param_functions=None,
        objective_type="conventional",
    ):
        if objective_type not in ("conventional", "second_order"):
            raise ValueError("objective_type must be conventional or second_order.")
        if inpa.get("energy_balancing", False) or inpa.get("g_smooth", 0):
            raise ValueError(
                "Optimizers require raw gradients; disable energy_balancing and g_smooth."
            )
        if chpr <= 0:
            raise ValueError("FWI requires chpr > 0 for adjoint checkpoint replay.")
        cost_type = inpa.get("cost_function_type", "l2")
        if objective_type == "second_order" and cost_type != "l2":
            raise ValueError(
                "The second-order data Hessian currently supports the l2 cost only."
            )
        super().__init__(inpa, src, rec_loc, model_shape, components, n_well_rec, chpr)
        self.objective_type = objective_type
        self.CF = tools.CostFunction(cost_type, tau=inpa.get("exponential_tau", 6.5))
        self.optimizer_status = []
        self.fn = 0.5 / self.dt_ext
        self.sd_scale = positive_scalar(inpa.get("sd", 1.0), "sd")
        self.grad_coeff = np.asarray(inpa.get("grad_coeff", [1.0, 1.0]), dtype=float)
        if (
            self.grad_coeff.ndim != 1
            or not np.isfinite(self.grad_coeff).all()
            or np.any(self.grad_coeff <= 0)
        ):
            raise ValueError(
                "grad_coeff must contain finite positive coordinate preconditioners."
            )
        self.d_obs = self._prepare_gather(d_obs)
        self.n_elements = int(self.nz * self.nx)
        self.regularization = tools.Regularization(self.nx, self.nz, self.dh, self.dh)
        self.tv_properties = inpa.get("tv")
        self.tikhonov_properties = inpa.get("tikhonov")
        self.tikhonov0_properties = inpa.get("tikhonov0")
        self.param_relation = inpa.get("param_relation", {})
        self.prior_model = inpa.get("prior_model")
        self.parameter_bounds = inpa.get("bounds", {})
        self._default_parameters = param_functions is None
        if param_functions is None:
            self.dict2vec = tools.vel_dict2vec
            self.vec2dict = tools.vec2vel_dict
            self.model_to_dv = lambda model, args: model
            self.grad_from_dv = lambda gradient, args, model: gradient
            self.param_functions_args = []
            self._param_names = ("vp", "rho")
        else:
            for name in ("dict2vec", "vec2dict", "model_to_dv", "grad_from_dv"):
                setattr(self, name, param_functions[name])
            self.param_functions_args = param_functions.get("args", [])
            self._param_names = tuple(param_functions.get("names", ()))

    def __call__(self, m0, method, iter, freqs, n_params=1, k_0=1, k_end=2):
        if self._default_parameters:
            validate_model(m0, (self.nz, self.nx), self.max_velocity)
        else:
            if isinstance(m0, dict) and not getattr(self, "_param_names", ()):
                self._param_names = tuple(m0.keys())
            validate_model(
                self.model_to_dv(m0, self.param_functions_args),
                (self.nz, self.nx),
                self.max_velocity,
            )
        model = self.dict2vec(m0)
        blocks = model.size // self.n_elements
        if (
            any(int(v) != v for v in (n_params, k_0, k_end))
            or n_params < 1
            or not 1 <= k_0 < k_end <= blocks + 1
            or (k_end - k_0) % n_params
        ):
            raise ValueError("Parameter range must contain whole blocks of n_params.")
        if len(self.grad_coeff) != blocks:
            raise ValueError("grad_coeff must have one entry per parameter block.")
        methods = {
            "lbfgs": self.lbfgs,
            "cg": self.cg,
            "sd": self.sd,
            "steepest_descent": self.sd,
        }
        if hasattr(self, "gauss_newton"):
            methods.update(gn=self.gauss_newton, gauss_newton=self.gauss_newton)
        if str(method).lower() not in methods:
            raise ValueError(f"Unknown optimizer: {method}.")
        frequencies = list(freqs)
        if not frequencies:
            raise ValueError("At least one frequency band is required.")
        iterations = [iter] * len(frequencies) if np.isscalar(iter) else list(iter)
        if len(iterations) != len(frequencies) or any(
            int(n) != n or n < 0 for n in iterations
        ):
            raise ValueError(
                "iter must provide a non-negative integer for each frequency band."
            )
        self.optimizer_status = []
        histories = []
        for frequency, count in zip(frequencies, iterations):
            if frequency is not None and not 0 < frequency < self.fn:
                raise ValueError(
                    "Frequency must lie strictly between zero and Nyquist."
                )
            model, history = methods[str(method).lower()](
                model,
                int(count),
                frequency,
                int(n_params),
                int(k_0 - 1),
                int(k_end - 1),
            )
            histories.append(history)
        return self.vec2dict(model, self.nz, self.nx), np.asarray(
            histories, dtype=float
        )

    def _bounds(self, block, n_params):
        if self._default_parameters:
            names = ("vp", "rho")
            defaults = {"vp": (1.0, self.max_velocity), "rho": (1e-6, None)}
            return [
                self.parameter_bounds.get(names[k], defaults[names[k]])
                for k in range(block, block + n_params)
                for _ in range(self.n_elements)
            ]
        if not self.parameter_bounds:
            return None
        names = getattr(self, "_param_names", ())
        result = []
        for k in range(block, block + n_params):
            bound = None
            if k < len(names) and names[k] in self.parameter_bounds:
                bound = self.parameter_bounds[names[k]]
            elif k in self.parameter_bounds:
                bound = self.parameter_bounds[k]
            if bound is None:
                bound = (None, None)
            result.extend([bound] * self.n_elements)
        if all(lo is None and hi is None for lo, hi in result):
            return None
        return result

    def _bounded_objective(self, parameters, before, after, frequency, bounds):
        """Reject trial parameters outside configured or simulation bounds."""
        if bounds is not None and any(
            (lo is not None and value < lo) or (hi is not None and value > hi)
            for value, (lo, hi) in zip(parameters, bounds)
        ):
            return np.inf, np.zeros_like(parameters)
        full_vector = np.concatenate((before, parameters, after))
        try:
            candidate = self.vec2dict(full_vector, self.nz, self.nx)
            dv_model = (
                candidate
                if self._default_parameters
                else self.model_to_dv(candidate, self.param_functions_args)
            )
            validate_model(dv_model, (self.nz, self.nx), self.max_velocity)
        except (ValueError, FloatingPointError):
            return np.inf, np.zeros_like(parameters)
        try:
            return self.fprime_single(parameters, before, after, frequency)
        except (ValueError, FloatingPointError):
            return np.inf, np.zeros_like(parameters)

    def _validate_initial_vector(self, model, k0, kend):
        """Require a feasible initial model instead of silently projecting it."""
        candidate = self.vec2dict(model, self.nz, self.nx)
        if not self._default_parameters and not getattr(self, "_param_names", ()):
            if isinstance(candidate, dict):
                self._param_names = tuple(candidate.keys())
        dv_model = (
            candidate
            if self._default_parameters
            else self.model_to_dv(candidate, self.param_functions_args)
        )
        validate_model(dv_model, (self.nz, self.nx), self.max_velocity)
        for block in range(k0, kend):
            parameters = model[block * self.n_elements : (block + 1) * self.n_elements]
            bounds = self._bounds(block, 1)
            if bounds is not None and any(
                (lo is not None and value < lo) or (hi is not None and value > hi)
                for value, (lo, hi) in zip(parameters, bounds)
            ):
                raise ValueError(
                    "Initial model is outside the configured parameter bounds."
                )

    def _optimize(self, model, count, frequency, n_params, k0, kend, method):
        result = np.array(model, dtype=float, copy=True)
        self._validate_initial_vector(result, k0, kend)
        history = []
        for block in range(k0, kend, n_params):
            start, end = block * self.n_elements, (block + n_params) * self.n_elements
            before, after = result[:start].copy(), result[end:].copy()
            scale = np.repeat(
                np.sqrt(self.grad_coeff[block : block + n_params]), self.n_elements
            )
            physical_bounds = self._bounds(block, n_params)

            evaluations = 0
            best_cost, best_x = np.inf, None

            def objective(coordinates):
                nonlocal evaluations, best_cost, best_x
                evaluations += 1
                physical = coordinates * scale
                cost, gradient = self._bounded_objective(
                    physical, before, after, frequency, physical_bounds
                )
                if (
                    np.isfinite(cost)
                    and cost < best_cost
                    and np.isfinite(gradient).all()
                ):
                    best_cost, best_x = cost, coordinates.copy()
                return cost, gradient * scale

            cached = MemoizeJac(objective)
            coordinates = result[start:end] / scale

            def report(reason, iterations, **details):
                if not hasattr(self, "optimizer_status"):
                    self.optimizer_status = []
                self.optimizer_status.append(
                    dict(
                        method=method,
                        frequency=frequency,
                        block=block,
                        status=reason,
                        iterations=iterations,
                        evaluations=evaluations,
                        **details,
                    )
                )

            if count == 0:
                history.append(float(cached(coordinates)))
                report("evaluation_only", 0)
                continue
            if method == "lbfgs":
                bounds = physical_bounds
                if bounds is not None:
                    bounds = [
                        (None if lo is None else lo / s, None if hi is None else hi / s)
                        for (lo, hi), s in zip(bounds, scale)
                    ]
                coordinates, cost, info = fmin_l_bfgs_b(
                    cached,
                    coordinates,
                    fprime=cached.derivative,
                    bounds=bounds,
                    m=10,
                    factr=1e7,
                    pgtol=1e-8,
                    maxiter=count,
                    maxfun=15000,
                )
                report(
                    {0: "converged", 1: "limit"}.get(info.get("warnflag"), "failed"),
                    info.get("nit"),
                    message=str(info.get("task", "")),
                )
            elif method == "cg":
                accepted = []
                coordinates, cost, _, _, flag = fmin_cg(
                    cached,
                    coordinates,
                    fprime=cached.derivative,
                    gtol=1e-8,
                    maxiter=count,
                    callback=lambda _: accepted.append(None),
                    full_output=True,
                    disp=False,
                )
                report(
                    {
                        0: "converged",
                        1: "limit",
                        2: "precision_loss",
                        3: "nonfinite",
                    }.get(flag, "failed"),
                    len(accepted),
                )
            else:
                from .optimization import linesearch

                reason = "limit"
                steps = 0
                for _ in range(count):
                    cost = cached(coordinates)
                    gradient = cached.derivative(coordinates)
                    if not np.any(gradient):
                        reason = "stationary"
                        break
                    alpha, cost, _ = linesearch(
                        cached,
                        cached.derivative,
                        coordinates,
                        -gradient,
                        gradient,
                        fval_old=cost,
                    )
                    coordinates -= alpha * gradient
                    if alpha == 0:
                        reason = "line_search_failed"
                        break
                    steps += 1
                report(reason, steps)
            # A failed SciPy search can report a rejected point (the coupled
            # velocity/density bound is stricter than the box constraints).
            if method in ("cg", "lbfgs"):
                cost = cached(coordinates)
                if not np.isfinite(cost):
                    if best_x is None:
                        raise FloatingPointError("No feasible objective evaluation")
                    from .optimization import linesearch

                    coordinates = best_x
                    cost = cached(coordinates)
                    gradient = cached.derivative(coordinates)
                    alpha, cost, _ = linesearch(
                        cached,
                        cached.derivative,
                        coordinates,
                        -gradient,
                        gradient,
                        fval_old=cost,
                    )
                    coordinates = coordinates - alpha * gradient
                    self.optimizer_status[-1].update(
                        status="armijo_recovery" if alpha else "restored_feasible",
                        recovery_steps=int(alpha > 0),
                    )
                self.optimizer_status[-1]["evaluations"] = evaluations
            result[start:end] = coordinates * scale
            history.append(float(cost))
        return result, history

    def lbfgs(self, m0, ITER, freq, n_params=1, k0=0, k_end=1):
        return self._optimize(m0, ITER, freq, n_params, k0, k_end, "lbfgs")

    def cg(self, m0, ITER, freq, n_params=1, k0=0, k_end=1):
        return self._optimize(m0, ITER, freq, n_params, k0, k_end, "cg")

    def sd(self, m0, ITER, freq, n_params=1, k0=0, k_end=1):
        return self._optimize(m0, ITER, freq, n_params, k0, k_end, "sd")

    def data_hessian(self, values, frequency):
        """L2 data curvature, including both filtering and modeled-data gain."""
        result = np.asarray(values, dtype=float)
        if frequency is not None:
            result = tools.lowpass(result, frequency, self.fn, order=3, axis=0)
            result = tools.adj_lowpass(result, frequency, self.fn, order=3, axis=0)
        return self.sd_scale**2 * result

    def fprime(self, m0, freq):
        """Return the exact unregularized objective and its physical gradient."""
        old = self.vec2dict(np.array(m0, copy=True), self.nz, self.nx)
        model = self.model_to_dv(old, self.param_functions_args)
        predicted = self._prepare_gather(self.forward_modeling(model), self.sd_scale)
        cost, residual = tools.cost_seismic(
            predicted, self.d_obs, self.CF, fn=self.fn, freq=freq, order=3, axis=1
        )
        gradient = self.gradient(prepare_residual(residual, self.sd_scale))
        if self.objective_type == "second_order":
            # Use the same rounded physical fields as the forward and adjoint.
            core = self._core_slice()
            vp, rho = self.vp[core].astype(float), self.rho[core].astype(float)
            gm = gradient["vp"] / (-2 / (rho * vp**3))
            cost = 0.5 * float(np.sum(gm**2))
            gradient = self.gradient_second_order(
                prepare_residual(residual, self.sd_scale),
                gradient["vp"],
                data_hessian=lambda values: self.data_hessian(values, freq),
            )
        gradient = self.grad_from_dv(gradient, self.param_functions_args, old)
        return float(cost), self.dict2vec(gradient)

    def fprime_single(self, m0, m_1, m1, freq):
        model = np.concatenate((m_1, m0, m1))
        start, end = len(m_1), len(m_1) + len(m0)
        k0, kend = start // self.n_elements, end // self.n_elements
        cost, gradient = self.fprime(model, freq)
        penalty, regularizer = self.regularization.cost_regularization(
            model,
            self.tv_properties,
            self.tikhonov_properties,
            self.tikhonov0_properties,
        )
        relation_cost, relation_gradient = self.regularization.parameter_relation(
            model, self.param_relation, k0, kend, freq
        )
        prior_cost, prior_gradient = self.regularization.priori_regularization(
            model, self.prior_model, k0, kend, freq
        )
        return (
            cost + penalty + relation_cost + prior_cost,
            gradient[start:end]
            + regularizer[start:end]
            + relation_gradient[start:end]
            + prior_gradient,
        )
