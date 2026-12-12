"""Regression checks for numerical contracts outside the propagation kernels."""

import numpy as np
import pytest

from pyfwi_acoustic import (
    acquisition,
    fwi_tools,
    model_dataset,
    processing,
    rock_physics,
    seismic_io,
)
from pyfwi_acoustic._numerics import MemoizeJac, fold_padding, positive_scalar, validate_model
from pyfwi_acoustic.optimization import FWI as NewtonFWI, linesearch


def test_padding_transpose_and_zero_padding():
    rng = np.random.default_rng(8)
    model = rng.standard_normal((5, 6))
    for pad in (0, 3):
        expanded = fwi_tools.expand_model(model, 5 + 2 * pad, 6 + 2 * pad, pad)
        covector = rng.standard_normal(expanded.shape)
        np.testing.assert_allclose(
            np.sum(expanded * covector),
            np.sum(model * fold_padding(covector, pad)),
            rtol=2e-6,
        )


@pytest.mark.parametrize("parameter", ["vp", "rho"])
def test_complex_model_values_are_rejected(parameter):
    model = {"vp": np.full((3, 3), 1500.0), "rho": np.full((3, 3), 1000.0)}
    model[parameter] = model[parameter].astype(complex) + 1j
    with pytest.raises(ValueError, match="real-valued"):
        validate_model(model, (3, 3))


def test_complex_physical_scalars_and_pressure_are_rejected():
    with pytest.raises(ValueError, match="real-valued"):
        positive_scalar(np.complex128(2 + 1j), "dt")
    with pytest.raises(ValueError, match="real-valued"):
        processing.prepare_residual(np.ones((5, 2), complex))
    with pytest.raises(ValueError, match="real-valued"):
        fwi_tools.CostFunction("l2")(np.ones((5, 2), complex), np.zeros((5, 2)))


@pytest.mark.parametrize("name", ["plot_trace", "list2dict", "__init__"])
def test_only_loss_methods_can_be_selected(name):
    with pytest.raises(ValueError, match="Unknown cost"):
        fwi_tools.CostFunction(name)


@pytest.mark.parametrize("complex_data", [False, True])
def test_gain_preserves_input_precision(complex_data):
    data = np.full((5, 2), 1.0 + 1e-12)
    if complex_data:
        data = data + 1j
    gain = processing.GainFunction(t=0.4, dt=0.1, nt=5)
    gain.constant(0.5)
    np.testing.assert_array_equal(gain.apply(data), 0.5 * data)


def test_filter_is_self_adjoint():
    rng = np.random.default_rng(5)
    x, y = rng.standard_normal((2, 41, 3)), rng.standard_normal((2, 41, 3))
    fx = fwi_tools.lowpass(x, 25.0, 250.0, order=3, axis=1)
    fy = fwi_tools.adj_lowpass(y, 25.0, 250.0, order=3, axis=1)
    np.testing.assert_allclose(np.vdot(fx, y), np.vdot(x, fy), atol=1e-12)


@pytest.mark.parametrize(
    "cost_name",
    ["l1", "l2", "l2_intensity", "exponential_cost", "l2_hilbert", "l2_envelope"],
)
def test_data_cost_derivatives(cost_name):
    rng = np.random.default_rng(2)
    predicted = rng.standard_normal((1, 17, 2)) * 0.1
    observed = rng.standard_normal(predicted.shape) * 0.1
    direction = rng.standard_normal(predicted.shape)
    cost = fwi_tools.CostFunction(cost_name)
    _, negative_gradient = cost(predicted, observed)
    step = 1e-4 if cost_name == "l1" else 1e-5
    numerical = (
        cost(predicted + step * direction, observed)[0]
        - cost(predicted - step * direction, observed)[0]
    ) / (2 * step)
    np.testing.assert_allclose(
        numerical, -np.vdot(negative_gradient, direction), rtol=2e-3, atol=1e-6
    )


@pytest.mark.parametrize("method", ["tv", "tikhonov", "tikhonov_0", "relation"])
def test_regularization_derivatives(method):
    rng = np.random.default_rng(3)
    regularization = fwi_tools.Regularization(6, 5, 2.0, 3.0, npml=1)
    model, direction = rng.standard_normal(60), rng.standard_normal(60)
    functions = {
        "tv": lambda x: regularization.tv(x, 1e-3, 0.8, 1.2, [0.3, 0.7]),
        "tikhonov": lambda x: regularization.tikhonov(x, 0.8, 1.2, [0.3, 0.7]),
        "tikhonov_0": lambda x: regularization.tikhonov_0(x, [0.3, 0.7]),
        "relation": lambda x: regularization.parameter_relation(
            x,
            {"12": {"model": np.poly1d([0.2, 0.5, 1]), "lam": 0.7, "freqs": [None]}},
            0,
            2,
            None,
        ),
    }
    function = functions[method]
    _, gradient = function(model)
    h = 1e-5
    numerical = (
        function(model + h * direction)[0] - function(model - h * direction)[0]
    ) / (2 * h)
    np.testing.assert_allclose(numerical, np.dot(gradient, direction), rtol=2e-5)


def test_cache_includes_fixed_arguments():
    cached = MemoizeJac(lambda x, offset: (float(np.sum(x) + offset), np.ones_like(x)))
    assert cached(np.ones(2), 1) == 3
    assert cached(np.ones(2), 2) == 4


def test_failed_evaluation_does_not_cache_a_stale_cost_or_gradient():
    calls = []

    def objective(x, offset):
        calls.append((x[0], offset))
        if x[0] < 0 or offset < 0:
            raise ValueError("Invalid trial")
        return float(x @ x + offset), 2 * x

    cached = MemoizeJac(objective)
    valid = np.array([2.0])
    assert cached(valid, 1) == 5
    for x, offset in ((-valid, 1), (valid, -1)):
        for evaluate in (cached, cached.derivative, cached):
            with pytest.raises(ValueError, match="Invalid trial"):
                evaluate(x, offset)
    np.testing.assert_array_equal(cached.derivative(valid, 1), [4.0])
    assert calls.count((2.0, 1)) == 1


def test_cg_solves_multiple_eigenvalues():
    engine = object.__new__(NewtonFWI)
    engine.cg_maxiter = 10
    matrix = np.diag([1.0, 3.0, 7.0])
    engine.hessian_vector_product = lambda model, vector, freq: matrix @ vector
    gradient = np.array([2.0, -3.0, 4.0])
    solution = engine.truncated_cg(np.zeros(3), gradient, tol=1e-10)
    np.testing.assert_allclose(matrix @ solution, -gradient, atol=1e-10)


def test_line_search_rejects_ascent_and_invalid_steps():
    function = lambda x: 0.5 * np.dot(x, x)
    derivative = lambda x: x
    x = np.array([2.0, 3.0])
    assert linesearch(function, derivative, x, x)[0] == 0
    alpha, cost, _ = linesearch(function, derivative, x, -x, alpha0=100.0)
    assert alpha > 0 and cost < function(x)


@pytest.mark.parametrize("pathlike", [False, True])
def test_hdf5_matlab_data_is_not_empty(pathlike):
    pytest.importorskip("hdf5storage")
    from pathlib import Path

    filename = Path(__file__).parents[1] / "pyfwi_acoustic/data/Dupuy2011_Moduli_data.mat"
    data = seismic_io.load_mat(filename if pathlike else str(filename))
    assert "phi" in data and data["phi"].shape == (230, 230)


def test_model_crop_then_resample_and_sloping_layer():
    model = {"vp": np.arange(100).reshape(10, 10).astype(float)}
    resized = model_dataset.model_resizing(model, bx=2, ex=8, bz=2, ez=8, ssr=(2, 2))
    np.testing.assert_allclose(resized["vp"], model["vp"][2:8:2, 2:8:2], atol=1e-5)
    layer = model_dataset.background((10, 10), {"vp": 1})
    model_dataset.add_layer(layer, {"vp": 2}, (0, 1), (0, 3), (10, 6), (10, 8))
    assert layer["vp"][1, 0] == 2 and layer["vp"][1, 9] == 1
    assert layer["vp"][6, 9] == 2


def test_rock_physics_limits_and_units():
    density = rock_physics.Density()
    rho_si = density.gardner(2000.0)
    rho_imperial = density.gardner(2000.0 / 0.3048, units="imperial")
    np.testing.assert_allclose(rho_imperial * 16.01846337396014, rho_si, rtol=1e-6)
    phi, clay = np.array([0.1, 0.2]), np.array([0.2, 0.3])
    np.testing.assert_allclose(
        rock_physics.reverse_Han(*rock_physics.Han(phi, clay)), [phi, clay], atol=2e-6
    )
    np.testing.assert_allclose(
        rock_physics._normalize_porosity([0.0, 20.0]), [0.0, 0.2]
    )
    saturated, _, _ = rock_physics.biot_gassmann(0.0, 2e9, 35e9, 35e9)
    assert saturated == 35e9
    assert rock_physics.vrh(10.0, 0.0, 0.5, method="reuss") == 0
    assert rock_physics.vrh(10.0, 0.0, 1.0, method="reuss") == 10


def test_anomalies_preserve_physical_geometry_and_clip_at_boundaries():
    model = model_dataset.background((13, 13), {"vp": 1.0})
    circle = model_dataset.add_anomaly(
        model, {"vp": 2.0}, x=12, z=6, dx=2, dz=1, height=8
    )["vp"]
    # Equidistant physical nodes must agree despite different sample spacings.
    assert circle[6, 5] == circle[4, 6] == 2.0
    assert circle[6, 4] == circle[2, 6] == 1.0
    assert circle[3, 6] == 2.0
    square = model_dataset.add_anomaly(
        model, {"vp": 2.0}, x=0, z=6, dx=1, dz=1, height=4,
        anomaly_type="rectangle",
    )["vp"]
    np.testing.assert_array_equal(np.flatnonzero(np.any(square == 2.0, axis=0)), [0, 1])
    assert np.all(model["vp"] == 1.0)


def test_two_layer_monitor_clips_anomaly_above_model():
    generator = model_dataset.ModelGenerator("two_layers")
    baseline = generator(nx=5, nz=20, interface_depth=-10, vintage=1)
    monitor = generator(nx=5, nz=20, interface_depth=-10, vintage=2)
    np.testing.assert_allclose(monitor["vp"][:10], 0.9 * baseline["vp"][:10])
    np.testing.assert_array_equal(monitor["vp"][10:], baseline["vp"][10:])


def test_model_upsampling_preserves_original_node_extent():
    z, x = np.mgrid[:4, :4]
    model = {"vp": (2.0 * z + x).astype(float)}
    resized = model_dataset.model_resizing(model, ssr=(0.5, 0.5))["vp"]
    fine_z, fine_x = np.meshgrid(np.arange(0, 3.1, 0.5), np.arange(0, 3.1, 0.5), indexing="ij")
    np.testing.assert_allclose(resized, 2.0 * fine_z + fine_x, atol=1e-6)


@pytest.mark.parametrize("shape", [(5,), (5, 2, 3)])
def test_gain_display_accepts_trace_and_multishot_data(shape, monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: None)
    gain = processing.GainFunction(t=0.4, dt=0.1, nt=5)
    gain.time_linear()
    data = np.ones(shape, dtype=np.float32)
    try:
        result = gain.apply(data, show=True)
        expected = (np.arange(5) * 0.1).reshape((5,) + (1,) * (len(shape) - 1))
        np.testing.assert_allclose(result, np.broadcast_to(expected, shape))
        assert np.all(data == 1.0)
    finally:
        plt.close("all")


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        acquisition.Source(np.array([[np.nan, 0]]), 1.0, 0.01)
    source = acquisition.Source(np.array([[0, 0]]), 1.0, 0.01)
    with pytest.raises(ValueError):
        source.Ricker(100.0)
    with pytest.raises(ValueError):
        fwi_tools.vec2vel_dict(np.zeros(5), 2, 2)


def test_regularization_rejects_invalid_block_weights():
    regularization = fwi_tools.Regularization(6, 5, 2.0, 3.0)
    for weight in ([-1.0, 1.0], [np.nan, 1.0], [1.0]):
        with pytest.raises(ValueError):
            regularization.tikhonov_0(np.ones(60), weight)
        with pytest.raises(ValueError):
            regularization.tv(np.ones(60), 1e-3, 1.0, 1.0, weight)
    with pytest.raises(ValueError):
        regularization.tikhonov_0(np.ones(61), 1.0)


def test_pcs_porosity_units_apply_to_density_and_moduli():
    properties = dict(
        k_q=37e9,
        k_c=20e9,
        k_w=2.2e9,
        k_h=0.1e9,
        mu_q=44e9,
        mu_c=10e9,
        rho_q=2650.0,
        rho_c=2500.0,
        rho_w=1000.0,
        rho_h=200.0,
        cs=10.0,
    )
    fraction = dict(phi=np.array([0.0, 0.2]), cc=0.25, sw=0.8)
    percent = dict(fraction, phi=np.array([0.0, 20.0]), porosity_units="percent")
    for convert in (
        rock_physics.pcs2dv_vrh,
        rock_physics.pcs2dv_han,
        lambda pcs, props: rock_physics.pcs2dv_gassmann(pcs, props, "vrh"),
    ):
        expected = convert(fraction, properties)
        actual = convert(percent, properties)
        for name in expected:
            np.testing.assert_allclose(actual[name], expected[name])
