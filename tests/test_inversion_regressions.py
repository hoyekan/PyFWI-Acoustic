"""Independent checks of fitted-data derivatives and optimizer trial constraints."""

from types import SimpleNamespace

import numpy as np
import pytest

from pyfwi_acoustic import fwi_tools as tools
from pyfwi_acoustic.optimization import FWI as NewtonFWI
from pyfwi_acoustic.tlfwi import TimeLapse


@pytest.mark.parametrize("cost_name", ["l2", "l2_envelope", "l2_intensity"])
@pytest.mark.parametrize("frequency", [None, 30.0])
def test_fitted_source_gain_differentiates_the_complete_objective(cost_name, frequency):
    rng = np.random.default_rng(7)
    predicted, observed, direction = (rng.normal(size=(19, 4)) for _ in range(3))
    cost = tools.CostFunction(cost_name)
    weights = np.linspace(0.5, 1.5, 19)[:, None]

    def objective(values):
        return tools.cost_seismic(
            {"p": values}, {"p": observed}, cost, fn=250.0, freq=frequency,
            source_weight=True, ns=2, nr=2, params_oh=weights,
        )

    _, negative_gradient = objective(predicted)
    step = 1e-5
    numerical = (
        objective(predicted + step * direction)[0]
        - objective(predicted - step * direction)[0]
    ) / (2 * step)
    np.testing.assert_allclose(
        numerical, -np.vdot(negative_gradient["p"], direction), rtol=2e-5, atol=1e-8
    )


def test_envelope_derivative_is_independent_of_pressure_scale():
    rng = np.random.default_rng(19)
    predicted, observed, direction = (rng.normal(size=(19, 4)) * 1e-14 for _ in range(3))
    cost = tools.CostFunction("l2_envelope")
    _, negative_gradient = cost(predicted, observed)
    step = 1e-4
    numerical = (
        cost(predicted + step * direction, observed)[0]
        - cost(predicted - step * direction, observed)[0]
    ) / (2 * step)
    np.testing.assert_allclose(numerical, -np.vdot(negative_gradient, direction), rtol=2e-6)
    _, zero_subgradient = cost(np.zeros_like(predicted), observed)
    np.testing.assert_array_equal(zero_subgradient, np.zeros_like(predicted))


def test_filtered_cost_defaults_to_first_order_filter():
    rng = np.random.default_rng(9)
    predicted, observed = (rng.normal(size=(19, 2)) for _ in range(2))
    arguments = ({"p": predicted}, {"p": observed}, tools.CostFunction("l2"))
    actual = tools.cost_seismic(*arguments, fn=250.0, freq=30.0)
    explicit = tools.cost_seismic(*arguments, fn=250.0, freq=30.0, order=1)
    assert actual[0] == explicit[0]
    np.testing.assert_array_equal(actual[1]["p"], explicit[1]["p"])


def test_gauss_newton_respects_configured_model_bounds():
    # A quadratic with an unconstrained minimizer beyond the allowed vp range
    # isolates the optimizer's bound handling from wave-propagation errors.
    engine = object.__new__(NewtonFWI)
    engine.n_elements = engine.nz = engine.nx = 1
    engine._default_parameters = True
    engine.max_velocity = 6000.0
    engine.parameter_bounds = {"vp": (1000.0, 1100.0), "rho": (500.0, 2000.0)}
    engine.vec2dict = tools.vec2vel_dict
    target = np.array([2000.0, 1000.0])
    evaluated = []

    def objective(values, before, after, frequency):
        evaluated.append(values.copy())
        difference = values - target
        return 0.5 * float(np.dot(difference, difference)), difference

    engine.fprime_single = objective
    engine.truncated_cg = lambda model, gradient, **kwargs: -gradient
    initial = np.array([1050.0, 1000.0])
    recovered, history = engine.gauss_newton(initial, 1, None, n_params=2, k0=0, k_end=2)
    assert initial[0] < recovered[0] <= 1100.0
    assert history[0] < 0.5 * float(np.dot(initial - target, initial - target))
    assert all(1000.0 <= values[0] <= 1100.0 for values in evaluated)


@pytest.mark.parametrize("density_index", [2, 6])
def test_joint_time_lapse_rejects_invalid_density_contrast_trials(monkeypatch, density_index):
    import pyfwi_acoustic.tlfwi as module

    engine = object.__new__(TimeLapse)
    engine.n_elements = 2
    engine.inv_obj = SimpleNamespace(
        nz=1, nx=2, max_velocity=2000.0, grad_coeff=np.ones(2),
        _bounds=lambda block, count: [(1.0, 2000.0)] * 2 + [(1e-6, None)] * 2,
        _validate_initial_vector=lambda *args: None,
    )
    evaluations = []

    def objective(values, frequency, block, count):
        evaluations.append(values.copy())
        return float(np.dot(values, values)), 2 * values

    def optimizer(function, coordinates, derivative, **kwargs):
        invalid = coordinates.copy()
        invalid[density_index] = 1.0
        # All individual parameter bounds permit this trial, but the fixed
        # simulation bound cannot accommodate its heterogeneous density.
        assert np.isinf(function(invalid))
        np.testing.assert_array_equal(derivative(invalid), np.zeros_like(invalid))
        return coordinates, function(coordinates), {}

    engine.tl_fprime = objective
    monkeypatch.setattr(module, "fmin_l_bfgs_b", optimizer)
    initial = np.full(8, 1000.0)
    recovered, _ = engine.tl_lbfgs(initial, 1, None, 2, 1, 3)
    np.testing.assert_array_equal(recovered, initial)
    assert len(evaluations) == 1


@pytest.mark.parametrize("method", ["lbfgs", "cg", "sd", "gn"])
@pytest.mark.parametrize("iterations", [0, 1])
def test_optimizers_reject_initial_models_outside_configured_bounds(method, iterations):
    engine = object.__new__(NewtonFWI)
    engine.n_elements = engine.nz = engine.nx = 1
    engine._default_parameters = True
    engine.max_velocity = 6000.0
    engine.grad_coeff = np.ones(2)
    engine.parameter_bounds = {"vp": (1000.0, 1100.0)}
    engine.vec2dict = tools.vec2vel_dict
    initial = np.array([1200.0, 1000.0])
    optimizer = engine.gauss_newton if method == "gn" else getattr(engine, method)
    with pytest.raises(ValueError, match="Initial model.*bounds"):
        optimizer(initial, iterations, None, n_params=2, k0=0, k_end=2)
    np.testing.assert_array_equal(initial, [1200.0, 1000.0])


def test_zero_prior_weight_disables_a_constant_density_prior():
    regularizer = tools.Regularization(3, 3, 1.0, 1.0)
    prior_velocity = np.arange(9.0).reshape(3, 3) + 1000.0
    prior = {
        "mp": {"vp": prior_velocity, "rho": np.full((3, 3), 1000.0)},
        "lam": [0.2, 0.0], "freqs": [None],
    }
    vector = np.r_[prior_velocity.ravel() + 1.0, np.full(9, 1000.0)]
    cost, gradient = regularizer.priori_regularization(vector, prior, 0, 2, None)
    assert cost > 0
    np.testing.assert_array_equal(gradient[9:], np.zeros(9))
    direction = np.random.default_rng(11).normal(size=vector.shape)
    step = 1e-4
    numerical = (
        regularizer.priori_regularization(vector + step * direction, prior, 0, 2, None)[0]
        - regularizer.priori_regularization(vector - step * direction, prior, 0, 2, None)[0]
    ) / (2 * step)
    np.testing.assert_allclose(numerical, np.dot(gradient, direction), rtol=1e-7)


def test_initial_model_shape_is_checked_before_flattening():
    from pyfwi_acoustic._inversion import FWI

    engine = object.__new__(FWI)
    engine.n_elements, engine.nz, engine.nx = 12, 3, 4
    engine.max_velocity = 6000.0
    engine._default_parameters = True
    engine.dict2vec, engine.vec2dict = tools.vel_dict2vec, tools.vec2vel_dict
    engine.grad_coeff = np.ones(2)
    engine.parameter_bounds = {}
    engine.fn = 500.0
    engine.fprime_single = lambda values, *args: (0.0, np.zeros_like(values))
    wrong_shape = {"vp": np.arange(12.0).reshape(4, 3) + 1000, "rho": np.full((4, 3), 1000.0)}
    with pytest.raises(ValueError, match="shape"):
        engine(wrong_shape, method="lbfgs", iter=0, freqs=[None])

    time_lapse = object.__new__(TimeLapse)
    time_lapse.inv_obj = engine
    with pytest.raises(ValueError, match="shape"):
        time_lapse(
            wrong_shape, iter=0, freqs=[None], tl_method="sim", n_params=2, k_0=1, k_end=3
        )


def test_l1_cost_preserves_float64_precision_on_small_residuals():
    cost = tools.CostFunction("l1")
    predicted = np.array([[1e-45, -2e-45]], dtype=np.float64)
    observed = np.zeros_like(predicted)
    rms, adj = cost(predicted, observed)
    assert isinstance(rms, float)
    np.testing.assert_allclose(rms, 3e-45, rtol=1e-12)
    np.testing.assert_array_equal(adj, [[-1.0, 1.0]])


def test_tl_fprime_single_block_prior_and_best_feasible_recovery(monkeypatch):
    import pyfwi_acoustic.tlfwi as module

    regularizer = tools.Regularization(3, 3, 1.0, 1.0)
    prior_vp = np.arange(9.0).reshape(3, 3) + 1500.0
    prior = {"mp": {"vp": prior_vp}, "lam": [0.2], "freqs": [None]}

    class StubFWI:
        nz = nx = 3
        n_elements = 9
        max_velocity = 6000.0
        grad_coeff = np.ones(2)
        d_obs = None
        regularization = regularizer
        tv_properties = tikhonov_properties = tikhonov0_properties = None
        param_relation = {}
        prior_model = prior

        def _bounds(self, block, count):
            return [(1.0, 6000.0)] * (count * self.n_elements)

        def _validate_initial_vector(self, *args):
            pass

        def fprime_single(self, m0, m_1, m1, freq):
            model = np.concatenate((m_1, m0, m1))
            k0 = len(m_1) // self.n_elements
            kend = (len(m_1) + len(m0)) // self.n_elements
            return self.regularization.priori_regularization(
                model, self.prior_model, k0, kend, freq
            )

    tl = object.__new__(TimeLapse)
    tl.inv_obj = StubFWI()
    tl.n_elements = 9
    tl.gamma = np.array([0.1, 0.2])
    tl.b_dobs = {"p": np.zeros((2, 1))}
    tl.m_dobs = {"p": np.zeros((2, 1))}
    base_vec = np.r_[prior_vp.ravel() + 5.0, np.full(9, 1800.0)]
    tl.xrest = np.concatenate((base_vec, base_vec))

    # Single-block vp-only evaluation must succeed with a 1-block prior_model.
    cost, grad = tl.tl_fprime(np.r_[base_vec[:9], base_vec[:9]], None, 0, 1)
    assert np.isfinite(cost) and grad.shape == (18,)

    # If L-BFGS ends on an infeasible point, tl_lbfgs restores the best feasible trial.
    better = np.r_[prior_vp.ravel() + 1.0, prior_vp.ravel() + 1.0]
    infeasible = np.full(18, 9000.0)

    def fake_lbfgs(fun, x0, fprime, **kwargs):
        fun(x0)
        fun(better)
        return infeasible, fun(infeasible), {"warnflag": 2, "nit": 1, "funcalls": 3}

    monkeypatch.setattr(module, "fmin_l_bfgs_b", fake_lbfgs)
    tl.optimizer_status = []
    recovered, _ = tl.tl_lbfgs(tl.xrest, 1, None, 1, 1, 2)
    np.testing.assert_allclose(recovered[:9], better[:9])
    np.testing.assert_allclose(recovered[18:27], better[9:])
    assert tl.optimizer_status[-1]["status"] == "restored_feasible"
    # Second frequency band appends instead of overwriting earlier status entries.
    tl.tl_lbfgs(recovered, 0, 10.0, 1, 1, 2)
    assert len(tl.optimizer_status) == 2


def test_pcs2dv_gassmann_fluid_mixing_methods():
    from pyfwi_acoustic import rock_physics as rp

    pcs = {"phi": np.full((2, 2), 0.25), "cc": np.full((2, 2), 0.2), "sw": np.full((2, 2), 0.5)}
    props = dict(
        k_q=37e9, k_c=21e9, k_w=2.25e9, k_h=0.05e9,
        mu_q=44e9, mu_c=7e9,
        rho_q=2650.0, rho_c=2580.0, rho_w=1000.0, rho_h=150.0, cs=10.0,
    )
    default = rp.pcs2dv_gassmann(pcs, props, "vrh")
    voigt = rp.pcs2dv_gassmann(pcs, props, "vrh", fluid_method="voigt")
    reuss = rp.pcs2dv_gassmann(pcs, props, "vrh", fluid_method="reuss")
    np.testing.assert_array_equal(default["vp"], voigt["vp"])
    assert np.all(reuss["vp"] < voigt["vp"])
    np.testing.assert_array_equal(reuss["vs"], voigt["vs"])


def test_priori_regularization_accepts_full_two_block_weights_for_single_block_passes():
    regularizer = tools.Regularization(3, 3, 1.0, 1.0)
    prior_vp = np.arange(9.0).reshape(3, 3) + 1500.0
    prior_rho = np.arange(9.0).reshape(3, 3) + 1000.0
    prior = {"mp": {"vp": prior_vp, "rho": prior_rho}, "lam": [0.3, 0.7], "freqs": [None]}
    vector = np.r_[prior_vp.ravel() + 4.0, prior_rho.ravel() - 2.0]

    cost_joint, grad_joint = regularizer.priori_regularization(vector, prior, 0, 2, None)
    cost_vp, grad_vp = regularizer.priori_regularization(vector, prior, 0, 1, None)
    cost_rho, grad_rho = regularizer.priori_regularization(vector, prior, 1, 2, None)

    assert cost_vp == pytest.approx(cost_joint)
    assert cost_rho == pytest.approx(cost_joint)
    np.testing.assert_allclose(grad_vp, grad_joint[:9])
    np.testing.assert_allclose(grad_rho, grad_joint[9:])


def test_custom_param_functions_honor_bounds_and_reject_infeasible_trials(monkeypatch):
    import pyfwi_acoustic._inversion as inv_mod

    engine = object.__new__(NewtonFWI)
    engine.n_elements = engine.nz = engine.nx = 1
    engine._default_parameters = False
    engine._param_names = ("phi", "cc", "sw")
    engine.max_velocity = 5000.0
    engine.grad_coeff = np.ones(3)
    engine.parameter_bounds = {"phi": (0.05, 0.4), "cc": (0.0, 1.0), "sw": (0.0, 1.0)}
    engine.dict2vec = tools.pcs_dict2vec
    engine.vec2dict = tools.vec2pcs_dict
    engine.param_functions_args = []

    def pcs_to_dv(pcs, _args):
        phi = np.asarray(pcs["phi"], dtype=float)
        if np.any((phi <= 0) | (phi >= 0.5)):
            raise ValueError("Invalid porosity")
        return {"vp": 3000.0 * (1.0 - phi), "rho": np.full_like(phi, 2200.0)}

    engine.model_to_dv = pcs_to_dv
    engine.fprime_single = lambda p, b, a, f: (
        0.5 * float(np.sum((p - 0.2) ** 2)),
        p - 0.2,
    )

    bounds = engine._bounds(0, 3)
    assert bounds == [(0.05, 0.4), (0.0, 1.0), (0.0, 1.0)]

    # Infeasible trial outside model_to_dv domain returns (inf, 0) instead of crashing L-BFGS/CG.
    bad_cost, bad_grad = engine._bounded_objective(
        np.array([0.8, 0.2, 0.5]), np.empty(0), np.empty(0), None, None
    )
    assert np.isinf(bad_cost)
    np.testing.assert_array_equal(bad_grad, np.zeros(3))

    def fake_cg(fun, x0, fprime, **kwargs):
        assert np.isinf(fun(np.array([0.9, 0.2, 0.5])))
        return x0, fun(x0), 1, 1, 0

    monkeypatch.setattr(inv_mod, "fmin_cg", fake_cg)
    recovered, _ = engine.cg(np.array([0.25, 0.2, 0.5]), 1, None, n_params=3, k0=0, k_end=3)
    np.testing.assert_allclose(recovered, [0.25, 0.2, 0.5])


def test_zero_frequency_is_rejected_consistently_and_receiver_validation_precedes_spacing():
    from pyfwi_acoustic.acquisition import Source
    from pyfwi_acoustic.wave_propagation import WavePropagator

    data = {"p": np.ones((8, 2))}
    with pytest.raises(ValueError, match="highcut must be positive"):
        tools.cost_seismic(data, data, tools.CostFunction("l2"), fn=100.0, freq=0.0)

    src = Source(np.array([[20.0, 20.0]]), 10.0, 0.001)
    inpa = dict(dt=0.001, t=0.01, dh=10.0, sdo=4, npml=4)
    with pytest.raises(ValueError, match="Receiver coordinates must be finite"):
        WavePropagator(inpa, src, [[20.0, 20.0], [float("inf"), 20.0]], (12, 12))
