from scipy.optimize import fmin_l_bfgs_b
import numpy as np
import copy
import timeit

# Ensure these modules exist in your environment
from . import fwi_tools as tools
from .fwi import FWI

from ._numerics import MemoizeJac, validate_model


class TimeLapse:
    """
    TimeLapse is a class to perform time-lapse FWI.

    Parameters
    ----------
    b_dobs : dict
        Observed data from baseline
    m_dobs : dict
        Observed data from monitor vintage
    inpa : dict
        Dictionary of required parameters for FWI
    src : obj
        Source function
    rec_loc : ndarray
        Location of receivers
    model_shape : tuple
        Shape of model (nz, nx)
    n_well_rec : int
        Number of receivers in the wells
    chpr : int
        Checkpoint percentage
    components : int
        Code for components to be recorded
    """

    def __init__(
        self,
        b_dobs,
        m_dobs,
        inpa,
        src,
        rec_loc,
        model_shape,
        components,
        chpr,
        n_well_rec=0,
        param_functions=None,
    ):
        if param_functions is not None:
            raise ValueError(
                "Time-lapse strategies currently use the vp/rho parameterization."
            )
        self.gamma = np.asarray(inpa.get("tl_gamma", [1e-10, 1e-10]), dtype=float)
        if self.gamma.ndim == 0:
            self.gamma = np.repeat(self.gamma, 2)
        if (
            self.gamma.shape != (2,)
            or not np.isfinite(self.gamma).all()
            or np.any(self.gamma < 0)
        ):
            raise ValueError("tl_gamma must contain two finite non-negative weights.")
        self.wa_weight = float(inpa.get("wa_weight", 0.5))
        if not 0 <= self.wa_weight <= 1:
            raise ValueError("wa_weight must be in [0, 1].")
        # Initialize the single-vintage FWI object helper
        self.inv_obj = FWI(
            b_dobs,
            inpa,
            src,
            rec_loc,
            model_shape=model_shape,
            n_well_rec=n_well_rec,
            chpr=chpr,
            components=components,
        )

        self.b_dobs = copy.deepcopy(self.inv_obj.d_obs)
        self.m_dobs = self.inv_obj._prepare_gather(m_dobs)

        # Ensure dimensions are standard python ints for slicing
        self.n_elements = int(self.nz * self.nx)

        self.CF = self.inv_obj.CF
        self.fn = self.inv_obj.fn

    def __getattr__(self, name):
        # Reuse one propagator/context for sequential vintage evaluations.
        if name == "inv_obj":
            raise AttributeError(name)
        return getattr(self.inv_obj, name)

    def __call__(self, b_m0, iter, freqs, tl_method, n_params, k_0, k_end):
        """
        Main execution routing for time-lapse FWI.
        """
        validate_model(b_m0, (self.nz, self.nx), self.max_velocity)
        if (
            any(int(v) != v for v in (n_params, k_0, k_end))
            or n_params < 1
            or not 1 <= k_0 < k_end <= 3
            or (k_end - k_0) % n_params
        ):
            raise ValueError("Invalid acoustic parameter-block range.")
        freqs = list(freqs)
        counts = [iter] * len(freqs) if np.isscalar(iter) else list(iter)
        if (
            not freqs
            or len(counts) != len(freqs)
            or any(int(n) != n or n < 0 for n in counts)
        ):
            raise ValueError(
                "iter must provide one non-negative integer per frequency band."
            )
        if any(freq is not None and not 0 < freq < self.fn for freq in freqs):
            raise ValueError("Frequency must lie strictly between zero and Nyquist.")
        iter = counts
        if tl_method == "pa":
            m, rms = self.parallel_inversion(
                b_m0, freqs, iter, n_params=n_params, k_0=k_0, k_end=k_end
            )
        elif tl_method == "cc":
            m, rms = self.cascaded_inversion(
                b_m0, freqs, iter, n_params=n_params, k_0=k_0, k_end=k_end
            )
        elif tl_method == "dd":
            m, rms = self.double_difference_inversion(
                b_m0, freqs, iter, n_params, k_0, k_end
            )
        elif tl_method == "sim":
            m, rms = self.sim_inversion(
                b_m0,
                freqs,
                iter,
                data_to_invert=self.b_dobs,
                n_params=n_params,
                k_0=k_0,
                k_end=k_end,
            )
        elif tl_method == "wa":
            m, rms = self.weighted_averaged_cascaded(
                b_m0, freqs, iter, n_params=n_params, k_0=k_0, k_end=k_end
            )
        elif tl_method == "cj":
            m, rms = self.cascaded_joint(
                b_m0, freqs, iter, n_params=n_params, k_0=k_0, k_end=k_end
            )
        elif tl_method == "cd":
            m, rms = self.central_difference(
                b_m0, freqs, iter, n_params=n_params, k_0=k_0, k_end=k_end
            )
        elif tl_method == "cu":
            m, rms = self.cross_updating(
                b_m0, freqs, iter, n_params=n_params, k_0=k_0, k_end=k_end
            )
        else:
            raise ValueError(f"Unknown time-lapse method: {tl_method}")

        return m, rms

    def tl_lbfgs(self, x0, iter, freq, n_params, k_0, k_end):
        if not hasattr(self, "optimizer_status"):
            self.optimizer_status = []
        x0 = np.array(x0, dtype=float, copy=True)
        offset = 2 * self.n_elements
        for vintage in (x0[:offset], x0[offset:]):
            self.inv_obj._validate_initial_vector(vintage, k_0 - 1, k_end - 1)
        history = []
        for block in range(k_0 - 1, k_end - 1, n_params):
            self.xrest = x0.copy()
            start, end = block * self.n_elements, (block + n_params) * self.n_elements
            active = np.r_[
                np.arange(start, end), np.arange(offset + start, offset + end)
            ]
            scale = np.tile(
                np.repeat(
                    np.sqrt(self.inv_obj.grad_coeff[block : block + n_params]),
                    self.n_elements,
                ),
                2,
            )

            best_cost, best_x = np.inf, None

            def objective(coordinates):
                nonlocal best_cost, best_x
                trial = self.xrest.copy()
                trial[active] = coordinates * scale
                try:
                    for vintage in (trial[:offset], trial[offset:]):
                        validate_model(
                            tools.vec2vel_dict(vintage, self.nz, self.nx),
                            (self.nz, self.nx),
                            self.max_velocity,
                        )
                except ValueError:
                    return np.inf, np.zeros_like(coordinates)
                cost, gradient = self.tl_fprime(
                    coordinates * scale, freq, block, n_params
                )
                scaled_grad = gradient * scale
                if (
                    np.isfinite(cost)
                    and cost < best_cost
                    and np.isfinite(scaled_grad).all()
                ):
                    best_cost, best_x = cost, coordinates.copy()
                return cost, scaled_grad

            fun = MemoizeJac(objective)
            coordinates = x0[active] / scale
            bounds = self.inv_obj._bounds(block, n_params) * 2
            bounds = [
                (None if lo is None else lo / sc, None if hi is None else hi / sc)
                for (lo, hi), sc in zip(bounds, scale)
            ]
            if iter:
                coordinates, cost, info = fmin_l_bfgs_b(
                    fun,
                    coordinates,
                    fun.derivative,
                    bounds=bounds,
                    m=10,
                    factr=1e7,
                    pgtol=1e-8,
                    maxiter=int(iter),
                    maxfun=15000,
                )
                self.optimizer_status.append(
                    dict(
                        block=block,
                        frequency=freq,
                        status={0: "converged", 1: "limit"}.get(
                            info.get("warnflag"), "failed"
                        ),
                        iterations=info.get("nit"),
                        evaluations=info.get("funcalls"),
                        message=str(info.get("task", "")),
                    )
                )
            else:
                cost = fun(coordinates)
                self.optimizer_status.append(
                    dict(
                        block=block,
                        frequency=freq,
                        status="evaluation_only",
                        iterations=0,
                        evaluations=1,
                    )
                )
            if not np.isfinite(cost) or not np.isfinite(fun(coordinates)):
                coordinates = best_x if best_x is not None else x0[active] / scale
                cost = fun(coordinates)
                if not np.isfinite(cost):
                    raise FloatingPointError(
                        "No feasible time-lapse objective evaluation"
                    )
                self.optimizer_status[-1].update(
                    status="restored_feasible", evaluations=fun.evaluations
                )
            x0[active] = coordinates * scale
            history.append(float(cost))
        return x0, history

    def tl_fprime(self, x, freq, k, n_params):
        """Exact joint-vintage objective with per-parameter cross-model weights."""
        model = self.xrest.copy()
        start, end = k * self.n_elements, (k + n_params) * self.n_elements
        offset = 2 * self.n_elements
        half = n_params * self.n_elements
        model[start:end] = x[:half]
        model[offset + start : offset + end] = x[half:]
        costs, gradients = [], []
        previous_data = self.inv_obj.d_obs
        try:
            for vector, observed in (
                (model[:offset], self.b_dobs),
                (model[offset:], self.m_dobs),
            ):
                self.inv_obj.d_obs = observed
                cost, gradient = self.inv_obj.fprime_single(
                    vector[start:end], vector[:start], vector[end:], freq
                )
                costs.append(cost)
                gradients.append(gradient)
        finally:
            self.inv_obj.d_obs = previous_data
        difference = model[offset:] - model[:offset]
        weights = np.repeat(self.gamma, self.n_elements)
        cross_gradient = (weights * difference)[start:end]
        cost = sum(costs) + 0.5 * np.dot(weights * difference, difference)
        return float(cost), np.concatenate(
            (gradients[0] - cross_gradient, gradients[1] + cross_gradient)
        )

    def sim_inversion(
        self, b_m0, freqs, iter, n_params, k_0, k_end, data_to_invert=None
    ):
        rms2 = []
        tic = timeit.default_timer()
        hist = {}
        self.optimizer_status = []

        if data_to_invert is not None:
            self.inv_obj.d_obs = data_to_invert  # Assign to inv_obj
            # Run FWI to get a good starting model for both if needed
            model_ref0, rms1 = self.inv_obj(
                b_m0,
                method="lbfgs",
                freqs=freqs,
                iter=iter,
                n_params=n_params,
                k_0=k_0,
                k_end=k_end,
            )

            b_model0 = copy.deepcopy(model_ref0)
            m_model0 = copy.deepcopy(model_ref0)
            hist["b1"] = rms1
        else:
            b_model0 = copy.deepcopy(b_m0)
            m_model0 = copy.deepcopy(b_m0)

        # Stack vectors using tools
        x0 = np.hstack((tools.vel_dict2vec(b_model0), tools.vel_dict2vec(m_model0)))

        c = 0
        for freq in freqs:
            current_iter = (
                iter[c] if isinstance(iter, (list, tuple, np.ndarray)) else iter
            )
            x0, hist1 = self.tl_lbfgs(x0, current_iter, freq, n_params, k_0, k_end)

            rms2.append(hist1)
            c += 1

        models = self.ins_TL_output(x0, False)
        process_time = timeit.default_timer() - tic

        inverted = {
            "dm": self.ins_TL_output(x0, True),
            "b1": models["model_b"],
            "m1": models["model_m"],
            "pt": process_time,
        }

        hist["sim"] = rms2
        return inverted, hist

    def ins_TL_output(self, xk, diff=True):
        """Make data which exist in vectorial form, into dictionary form."""
        total_len = xk.shape[0]
        tn_elements = int(total_len / 2)

        if diff:
            x = xk[tn_elements:] - xk[:tn_elements]
            # Use tools
            model = tools.vec2vel_dict(x, self.nz, self.nx)
        else:
            # Use tools
            model = {
                "model_b": tools.vec2vel_dict(xk[:tn_elements], self.nz, self.nx),
                "model_m": tools.vec2vel_dict(
                    xk[tn_elements : 2 * tn_elements], self.nz, self.nx
                ),
            }
        return model

    # -------------------------------------------------------------------------
    # Time-Lapse Wrapper Strategies
    # Each strategy explicitly selects the common L-BFGS driver.
    # -------------------------------------------------------------------------
    def parallel_inversion(self, b_m0, freqs, iter, n_params, k_0, k_end):
        tic = timeit.default_timer()
        self.inv_obj.d_obs = self.b_dobs
        model_b1, rms1 = self.inv_obj(
            b_m0,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        print("===== Inversion of baseline is done ======")

        self.inv_obj.d_obs = self.m_dobs
        model_m1, rms2 = self.inv_obj(
            b_m0,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )
        process_time = timeit.default_timer() - tic

        inverted = {
            "b1": model_b1,
            "m1": model_m1,
            "dm": tools.dict_diff(model_m1, model_b1, positivity=False),
            "pt": process_time,
        }
        print("Parallel")
        hist = {"b1": rms1, "m1": rms2}
        return inverted, hist

    def cascaded_inversion(self, b_m0, freqs, iter, n_params, k_0, k_end):
        tic = timeit.default_timer()
        self.inv_obj.d_obs = self.b_dobs
        model_b1, rms1 = self.inv_obj(
            b_m0,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )
        initial = copy.deepcopy(model_b1)

        print("===== Inversion of baseline is done ======")

        self.inv_obj.d_obs = self.m_dobs
        model_m1, rms2 = self.inv_obj(
            model_b1,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        process_time = timeit.default_timer() - tic
        inverted = {
            "b1": model_b1,
            "m1": model_m1,
            "dm": tools.dict_diff(model_m1, initial, positivity=False),
            "pt": process_time,
        }
        print("Cascaded")
        hist = {"b1": rms1, "m1": rms2}
        return inverted, hist

    def double_difference_inversion(self, b_m0, freqs, iter, n_params, k_0, k_end):
        tic = timeit.default_timer()

        self.inv_obj.d_obs = self.b_dobs
        model_b1, rms1 = self.inv_obj(
            b_m0,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        print("===== Inversion of baseline is done ======")
        d_ref = self.forward_modeling(model_b1, show=False)
        d_ref = self.inv_obj._prepare_gather(d_ref, self.inv_obj.sd_scale)

        d_composit = tools.dict_summation(
            tools.dict_diff(self.m_dobs, self.b_dobs), d_ref
        )
        self.inv_obj.d_obs = d_composit

        model_ref1 = copy.deepcopy(model_b1)
        model_composite, rms2 = self.inv_obj(
            model_ref1,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        model_dm = tools.dict_diff(model_composite, model_b1, positivity=False)
        process_time = timeit.default_timer() - tic

        inverted = {
            "b1": model_b1,
            "m1": model_composite,
            "dm": model_dm,
            "pt": process_time,
        }
        print("Double Difference Inversion")
        hist = {"b1": rms1, "m1": rms2}
        return inverted, hist

    def weighted_averaged_cascaded(self, b_m0, freqs, iter, n_params, k_0, k_end):
        m0 = copy.deepcopy(b_m0)

        print("*** First inversion ***")
        self.inv_obj.d_obs = self.b_dobs
        model_b1, rms_b1 = self.inv_obj(
            m0,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        print("*** Second inversion ***")
        self.inv_obj.d_obs = self.m_dobs
        model_m1, rms_m1 = self.inv_obj(
            model_b1,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        print("*** Third inversion ***")
        self.inv_obj.d_obs = self.b_dobs
        model_b2, rms_b2 = self.inv_obj(
            model_m1,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        inverted = {
            "dm": tools.dict_summation(
                {
                    key: self.wa_weight * value
                    for key, value in tools.dict_diff(model_m1, model_b1).items()
                },
                {
                    key: (1 - self.wa_weight) * value
                    for key, value in tools.dict_diff(model_m1, model_b2).items()
                },
            ),
            "dm11": tools.dict_diff(model_m1, model_b1),
            "dm12": tools.dict_diff(model_m1, model_b2),
            "m1": model_m1,
            "b1": model_b1,
            "b2": model_b2,
        }
        print("Weighted average")
        hist = {"b1": rms_b1, "m1": rms_m1, "b2": rms_b2}
        return inverted, hist

    def central_difference(self, b_m0, freqs, iter, n_params, k_0, k_end):
        m0 = copy.deepcopy(b_m0)
        tic = timeit.default_timer()

        print("*** Central time lapse *** ")
        self.inv_obj.d_obs = self.b_dobs
        model_b1, rms_b1 = self.inv_obj(
            m0,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        print("*** Second INVERSION ***")
        self.inv_obj.d_obs = self.m_dobs
        model_b1m, rms_b1m = self.inv_obj(
            model_b1,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        print("*** Third INVERSION ***")
        self.inv_obj.d_obs = self.m_dobs
        model_m1, rms_m1 = self.inv_obj(
            m0,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        print("*** Fourth INVERSION ***")
        self.inv_obj.d_obs = self.b_dobs
        model_m1b, rms_m1b = self.inv_obj(
            model_m1,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        process_time = timeit.default_timer() - tic

        inverted = {
            "dm": tools.dict_summation(
                tools.dict_diff(model_b1m, model_b1),
                tools.dict_diff(model_m1, model_m1b),
                division=2,
            ),
            "dm0": tools.dict_diff(model_m1, model_b1),
            "dm1": tools.dict_diff(model_b1m, model_m1b),
            "dm3": tools.dict_diff(model_b1m, model_b1),
            "dm4": tools.dict_diff(model_m1, model_m1b),
            "dm34": tools.dict_summation(
                tools.dict_diff(model_b1m, model_b1),
                tools.dict_diff(model_m1, model_m1b),
                division=2,
            ),
            "b1": model_b1,
            "m1": model_m1,
            "m2": model_b1m,
            "b2": model_m1b,
            "pt": process_time,
        }
        print("Central difference")
        hist = {"b1": rms_b1, "m1": rms_m1, "m2": rms_b1m, "b2": rms_m1b}
        return inverted, hist

    def cascaded_joint(self, m0, freqs, iter, n_params, k_0, k_end):
        tic = timeit.default_timer()
        print("*** FIRST INVERSION ***")
        model1, rms1 = self.sim_inversion(
            m0,
            freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
            data_to_invert=None,
        )
        model_b1 = model1["b1"]
        model_m1 = model1["m1"]

        ave_model = tools.dict_summation(model_b1, model_m1, division=2)

        print("*** SECOND INVERSION ***")
        model_b1x, rms2 = self.sim_inversion(
            ave_model,
            freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
            data_to_invert=None,
        )
        model_b1b = model_b1x["b1"]
        model_b1m = model_b1x["m1"]

        process_time = timeit.default_timer() - tic

        inverted = {
            "dm": tools.dict_diff(model_b1m, model_b1b),
            "dm0": tools.dict_diff(model_m1, model_b1),
            "dm7": tools.dict_diff(model_b1m, model_b1b),
            "dm3": tools.dict_diff(model_b1m, model_b1),
            "dm6": tools.dict_diff(model_m1, model_b1b),
            "b1": model_b1,
            "m1": model_m1,
            "b2": model_b1b,
            "m2": model_b1m,
            "pt": process_time,
        }

        print("Joint Cascaded")
        hist = {"sim1": rms1, "sim2": rms2}
        return inverted, hist

    def cross_updating(self, b_m0, freqs, iter, n_params, k_0, k_end):
        m0 = copy.deepcopy(b_m0)

        print("*** First inversion ***")
        tic = timeit.default_timer()
        self.inv_obj.d_obs = self.b_dobs
        model_b1, rms_b1 = self.inv_obj(
            m0,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )

        print("*** Second inversion ***")
        self.inv_obj.d_obs = self.m_dobs
        model_m1, rms_m1 = self.inv_obj(
            model_b1,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )
        process_time_cc = timeit.default_timer() - tic

        print("*** Third inversion ***")
        self.inv_obj.d_obs = self.b_dobs
        model_b2, rms_b2 = self.inv_obj(
            model_m1,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )
        process_time_wa = timeit.default_timer() - tic

        print("*** Fourth inversion ***")
        self.inv_obj.d_obs = self.m_dobs
        model_m2, rms_m2 = self.inv_obj(
            model_b2,
            method="lbfgs",
            freqs=freqs,
            iter=iter,
            n_params=n_params,
            k_0=k_0,
            k_end=k_end,
        )
        process_time_cu = timeit.default_timer() - tic

        inverted = {
            "dm": tools.dict_diff(model_m2, model_b2),
            "dm11": tools.dict_diff(model_m1, model_b1),
            "dm12": tools.dict_diff(model_m1, model_b2),
            "dm21": tools.dict_diff(model_m2, model_b1),
            "dm22": tools.dict_diff(model_m2, model_b2),
            "b1": model_b1,
            "m1": model_m1,
            "b2": model_b2,
            "m2": model_m2,
            "pt_cc": process_time_cc,
            "pt_wa": process_time_wa,
            "pt_cu": process_time_cu,
        }
        print("Cross Updating")

        hist = {"b1": rms_b1, "m1": rms_m1, "b2": rms_b2, "m2": rms_m2}
        return inverted, hist
