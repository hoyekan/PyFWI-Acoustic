"""Independent autograd checks of the complete discrete OpenCL experiment."""

import numpy as np
import pytest

from pyfwi_acoustic.acquisition import Source
from pyfwi_acoustic.wave_propagation import WavePropagator


def reference_data(engine, vp, rho):
    """Small double-precision reference, including padding, sources and sampling."""
    import torch
    import torch.nn.functional as functional

    from pyfwi_acoustic._numerics import STAGGERED_COEFFICIENTS

    pad = engine.npml
    vp = functional.pad(vp[None, None], (pad,) * 4, mode="replicate")[0, 0]
    rho = functional.pad(rho[None, None], (pad,) * 4, mode="replicate")[0, 0]
    kappa = rho * vp**2
    if engine.density_sampling == "face":
        # Only interior stencils are active, so the rolled exterior never contributes.
        bx = 2 / (rho + torch.roll(rho, 1, 1))
        bz = 2 / (rho + torch.roll(rho, 1, 0))
    else:
        bx = bz = 1 / rho
    half = int(engine.sdo)
    coefficients = STAGGERED_COEFFICIENTS[2 * half]

    def derivative(field, axis, forward):
        core = (slice(half, -half), slice(half, -half))
        result = torch.zeros_like(field[core])
        for j, coefficient in enumerate(coefficients[:half], 1):
            plus = j if forward else j - 1
            minus = 1 - j if forward else -j
            slices = []
            for shift in (plus, minus):
                sl = list(core)
                start = half + shift
                end = field.shape[axis] - half + shift
                sl[axis] = slice(start, end)
                slices.append(tuple(sl))
            result = (
                result + coefficient * (field[slices[0]] - field[slices[1]]) / engine.dh
            )
        return functional.pad(result, (half,) * 4)

    mask = torch.zeros_like(vp)
    mask[half:-half, half:-half] = 1
    dx = torch.tensor(engine.dx_pml.astype(np.float64) * engine.max_velocity)
    dz = torch.tensor(engine.dz_pml.astype(np.float64) * engine.max_velocity)
    dampx = torch.exp(-engine.dt * dx) * mask + 1 - mask
    dampz = torch.exp(-engine.dt * dz) * mask + 1 - mask
    dampp = torch.exp(-engine.dt * (dx + dz)) * mask + 1 - mask
    gathers = []
    for shot in range(engine.ns):
        p, vx, vz = (torch.zeros_like(vp) for _ in range(3))
        source_mask = torch.zeros_like(vp)
        source_mask[engine.srcz[shot], engine.srcx[shot]] = 1
        samples = []
        for step in range(engine.nt):
            if step % engine.dt_scale == 0:
                p = (
                    p
                    + engine.dt_ext
                    * kappa
                    * float(engine.src(step // engine.dt_scale))
                    * source_mask
                )
                samples.append(p.reshape(-1)[engine.receiver_indices.astype(np.int64)])
            if step < engine.nt - 1:
                vx = dampx * vx - engine.dt * bx * derivative(p, 1, False)
                vz = dampz * vz - engine.dt * bz * derivative(p, 0, False)
                p = dampp * p - engine.dt * kappa * (
                    derivative(vx, 1, True) + derivative(vz, 0, True)
                )
        gathers.append(torch.stack(samples))
    return torch.cat(gathers, dim=1)


@pytest.fixture(params=[(4, "node"), (8, "node"), (4, "face"), (8, "face")])
def experiment(request, opencl_config, record_property):
    inpa = dict(
        **opencl_config,
        dt=0.002,
        t=0.06,
        dh=10.0,
        sdo=request.param[0],
        density_sampling=request.param[1],
        npml=5,
        max_velocity=2500.0,
        energy_balancing=False,
        g_smooth=0,
    )
    sources = np.array([[0.0, 0.0], [80.0, 20.0]], dtype=np.float32)
    receivers = np.array(
        [[0.0, 0.0], [70.0, 10.0], [120.0, 40.0], [0.0, 0.0]], dtype=np.float32
    )
    source = Source(sources, inpa["dh"], inpa["dt"])
    source.Ricker(35.0, scale_factor=1e6)
    engine = WavePropagator(inpa, source, receivers, (18, 20), chpr=15)
    record_property("opencl_device", engine.ctx.devices[0].name.strip())
    record_property("opencl_driver", engine.ctx.devices[0].driver_version.strip())
    zz, xx = np.mgrid[:18, :20]
    model = dict(
        vp=(1800 + 120 * np.sin(xx / 6) * np.cos(zz / 5)).astype(np.float32),
        rho=(1500 + 90 * np.cos(xx / 5) * np.sin(zz / 6)).astype(np.float32),
    )
    return engine, model


def relative_error(actual, expected):
    return np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1e-30)


@pytest.mark.parametrize("spacing, count", [(5.0, 13), (35.0, 2), (100.0, 1)])
def test_generated_receivers_remain_inside_acquisition_aperture(spacing, count):
    from pyfwi_acoustic.acquisition import crosswell, surface_seismic

    _, surface = surface_seismic(1, spacing, 100.0, 5.0, 4)
    _, well = crosswell(1, spacing, 100.0, 100.0, 5.0, 4)
    for coordinates in (surface[:, 0], well[:, 1]):
        assert coordinates.size == count
        assert coordinates[0] == 20.0
        assert np.all((coordinates >= 20.0) & (coordinates <= 80.0))
        np.testing.assert_allclose(np.diff(coordinates), spacing)
    if spacing == 5.0:
        assert surface[-1, 0] == well[-1, 1] == 80.0


@pytest.mark.parametrize("mismatch", ["dh", "dt"])
def test_source_sampling_mismatch_is_rejected_before_propagation(mismatch, monkeypatch):
    pytest.importorskip("torch")
    from pyfwi_acoustic.wave_propagation_torch import WavePropagator as TorchWave

    # A factor-of-two mismatch must be rejected even at nanosecond sampling.
    inpa = dict(dt=1e-9, t=3e-9, dh=5.0, sdo=4, npml=4)
    source = Source(np.array([[50.0, 50.0]]), inpa["dh"], inpa["dt"])
    setattr(source, mismatch, 2 * getattr(source, mismatch))
    if mismatch == "dh":
        source = Source(np.array([[50.0, 50.0]]), source.dh, source.dt)

    def no_opencl_setup(*args, **kwargs):
        pytest.fail("Inconsistent source sampling reached OpenCL setup.")

    monkeypatch.setattr(WavePropagator, "_setup_opencl", no_opencl_setup)
    for engine in (WavePropagator, TorchWave):
        with pytest.raises(ValueError, match=f"Source {mismatch} must equal"):
            engine(inpa, source, np.array([[50.0, 50.0]]), (31, 31))


def test_strong_sponge_remains_stable(experiment, opencl_config):
    """Check stability at fine spacing with strong allowed sponge attenuation."""
    pytest.importorskip("torch")
    from pyfwi_acoustic.wave_propagation_torch import WavePropagator as TorchWave

    template, _ = experiment
    source = Source(np.array([[5.0, 5.0]]), 1.0, 0.002)
    source.delta()
    source.w *= 1e-6
    inpa = dict(
        **opencl_config,
        dh=1.0,
        dt=0.002,
        t=0.04,
        max_velocity=2500.0,
        sdo=int(template.sdo) * 2,
        density_sampling=template.density_sampling,
        npml=6,
        pmlR=1e-50,
        pml_dir=2,
        cfl_safety=0.9,
    )
    receivers = np.array([[5.0, 5.0], [4.0, 4.0]])
    engine = WavePropagator(inpa, source, receivers, (10, 12), chpr=0)
    native = TorchWave(inpa, source, receivers, (10, 12))
    assert engine.dt_scale == native.dt_scale
    model = dict(
        vp=np.full((10, 12), 2500.0, np.float32),
        rho=np.full((10, 12), 1800.0, np.float32),
    )
    data = engine.forward_modeling(model)["p"]
    expected = native.forward_modeling(model)["p"]
    assert np.isfinite(data).all()
    assert np.max(np.abs(data)) <= 2 * np.max(np.abs(data[0]))
    np.testing.assert_allclose(data, expected, rtol=2e-4, atol=1e-5)


def test_complete_gradients_match_autograd(experiment, record_property):
    torch = pytest.importorskip("torch")
    engine, model = experiment
    vp = torch.tensor(model["vp"], dtype=torch.float64, requires_grad=True)
    rho = torch.tensor(model["rho"], dtype=torch.float64, requires_grad=True)
    expected_data = reference_data(engine, vp, rho)
    data = engine.forward_modeling(model)["p"]

    def check(name, actual, expected, tolerance):
        error = float(relative_error(actual, expected))
        record_property(name + "_relative_error", error)
        record_property(name + "_tolerance", tolerance)
        assert error < tolerance, f"{name}: {error} >= {tolerance}"

    check("forward", data, expected_data.detach().numpy(), 2e-5)
    assert np.linalg.norm(data[-1]) > 0, "Final recording sample must be populated."

    observed = np.zeros_like(data)
    residual = {"p": observed - data}
    objective = 0.5 * expected_data.square().sum()
    gv, gr = torch.autograd.grad(objective, (vp, rho), create_graph=True)
    actual = engine.gradient(residual)
    check("J_vp", actual["vp"], gv.detach().numpy(), 5e-4)
    check("J_rho", actual["rho"], gr.detach().numpy(), 5e-4)

    gm = gv / (-2 / (rho * vp**3))
    phi = 0.5 * gm.square().sum()
    pv, pr = torch.autograd.grad(phi, (vp, rho))
    second = engine.gradient_second_order(residual, actual["vp"])
    check("Phi_vp", second["vp"], pv.detach().numpy(), 2e-3)
    check("Phi_rho", second["rho"], pr.detach().numpy(), 2e-3)


def test_returned_data_is_independent(experiment):
    engine, model = experiment
    first = engine.forward_modeling(model)["p"]
    saved = first.copy()
    changed = {k: value.copy() for k, value in model.items()}
    changed["vp"] *= 1.02
    engine.forward_modeling(changed)
    np.testing.assert_array_equal(first, saved)


def test_joint_jacobian_and_gauss_newton(experiment, opencl_config):
    torch = pytest.importorskip("torch")
    from pyfwi_acoustic.optimization import FWI
    from pyfwi_acoustic import fwi_tools as tools

    engine, model = experiment
    inpa = dict(
        **opencl_config,
        dt=engine.dt_ext,
        t=engine.t,
        dh=float(engine.dh),
        sdo=int(engine.sdo) * 2,
        density_sampling=engine.density_sampling,
        npml=engine.npml,
        max_velocity=engine.max_velocity,
        sd=1.7,
    )
    fw = FWI(
        np.zeros((engine.nt_ext, engine.nr * engine.ns), np.float32),
        inpa,
        engine.src,
        engine.rec_loc,
        (engine.nz, engine.nx),
        chpr=15,
    )
    fw.forward_modeling(model)
    rng = np.random.default_rng(4)
    directions = {
        name: rng.standard_normal(value.shape) for name, value in model.items()
    }
    parameters = tuple(
        torch.tensor(model[k], dtype=torch.float64, requires_grad=True)
        for k in ("vp", "rho")
    )
    vectors = tuple(
        torch.tensor(directions[k], dtype=torch.float64) for k in ("vp", "rho")
    )
    _, tangent = torch.autograd.functional.jvp(
        lambda v, r: reference_data(fw, v, r), parameters, vectors
    )
    computed = fw.born_modeling(directions)["p"]
    assert relative_error(computed, tangent.detach().numpy()) < 5e-4
    values = reference_data(fw, *parameters)
    weights = fw.data_hessian(tangent.detach().numpy(), 40.0)
    exact = torch.autograd.grad(values, parameters, grad_outputs=torch.tensor(weights))
    expected = np.concatenate([v.detach().numpy().ravel() for v in exact])
    vector = tools.vel_dict2vec(directions)
    product = fw.hessian_vector_product(tools.vel_dict2vec(model), vector, freq=40.0)
    assert relative_error(product, expected) < 5e-4
    assert np.dot(vector, product) >= 0
    # Changing the source invalidates a cached Jacobian, even at the same model.
    fw.src.w *= 2
    doubled = fw.hessian_vector_product(tools.vel_dict2vec(model), vector, freq=40.0)
    np.testing.assert_allclose(doubled, 4 * product, atol=0, rtol=5e-5)


@pytest.mark.parametrize("objective", ["conventional", "second_order"])
def test_filtered_scaled_objectives(experiment, objective, opencl_config):
    torch = pytest.importorskip("torch")
    from pyfwi_acoustic.fwi import FWI
    from pyfwi_acoustic import fwi_tools as tools

    engine, model = experiment
    inpa = dict(
        **opencl_config,
        dt=engine.dt_ext,
        t=engine.t,
        dh=float(engine.dh),
        sdo=int(engine.sdo) * 2,
        density_sampling=engine.density_sampling,
        npml=engine.npml,
        max_velocity=engine.max_velocity,
        sd=1.7,
    )
    fw = FWI(
        np.zeros((engine.nt_ext, engine.nr * engine.ns), np.float32),
        inpa,
        engine.src,
        engine.rec_loc,
        (engine.nz, engine.nx),
        chpr=15,
        objective_type=objective,
    )
    vp = torch.tensor(model["vp"], dtype=torch.float64, requires_grad=True)
    rho = torch.tensor(model["rho"], dtype=torch.float64, requires_grad=True)
    data = reference_data(fw, vp, rho)
    filtering = tools.lowpass(np.eye(fw.nt_ext), 40.0, fw.fn, order=3, axis=0)
    expected_cost = 0.5 * (1.7 * (torch.tensor(filtering) @ data)).square().sum()
    if objective == "second_order":
        conventional = torch.autograd.grad(expected_cost, vp, create_graph=True)[0]
        expected_cost = 0.5 * (conventional / (-2 / (rho * vp**3))).square().sum()
    gradients = torch.autograd.grad(expected_cost, (vp, rho))
    cost, gradient = fw.fprime(tools.vel_dict2vec(model), freq=40.0)
    expected_gradient = np.concatenate([v.detach().numpy().ravel() for v in gradients])
    assert abs(cost / expected_cost.item() - 1) < 5e-4
    assert relative_error(gradient, expected_gradient) < 2e-3


def test_torch_engine_and_reused_autograd_bridge(experiment):
    torch = pytest.importorskip("torch")
    from pyfwi_acoustic.wave_propagation_torch import WavePropagator as TensorPropagator
    from pyfwi_acoustic.torchfwi import Fwi

    engine, model = experiment
    inpa = dict(
        dt=engine.dt_ext,
        t=engine.t,
        dh=float(engine.dh),
        sdo=int(engine.sdo) * 2,
        density_sampling=engine.density_sampling,
        npml=engine.npml,
        max_velocity=engine.max_velocity,
    )
    native = TensorPropagator(inpa, engine.src, engine.rec_loc, (engine.nz, engine.nx))
    vp = torch.tensor(model["vp"], requires_grad=True)
    rho = torch.tensor(model["rho"], requires_grad=True)
    data = native.forward_modeling({"vp": vp, "rho": rho})["p"]
    native_gradient = torch.autograd.grad(0.5 * data.square().sum(), (vp, rho))
    first = Fwi.apply(engine, vp, rho)
    second = Fwi.apply(engine, vp * 1.01, rho)
    first_gradient = torch.autograd.grad(
        0.5 * first.square().sum(), (vp, rho), retain_graph=True
    )
    for computed, expected in zip(first_gradient, native_gradient):
        assert computed.dtype == vp.dtype and computed.device == vp.device
        assert (
            relative_error(computed.detach().numpy(), expected.detach().numpy()) < 5e-4
        )
    # Backward on a second model sharing the engine must restore its checkpoints.
    other_gradient = torch.autograd.grad(0.5 * second.square().sum(), vp)[0]
    assert torch.isfinite(other_gradient).all()
    # Search-direction modifiers are not derivatives of the recorded data.
    for name in ("g_smooth", "energy_balancing"):
        original = getattr(engine, name)
        setattr(engine, name, 1)
        try:
            with pytest.raises(ValueError, match="Autograd requires raw gradients"):
                Fwi.apply(engine, vp, rho)
        finally:
            setattr(engine, name, original)


def test_simultaneous_objective_and_gradient(experiment, opencl_config):
    from pyfwi_acoustic.tlfwi import TimeLapse
    from pyfwi_acoustic import fwi_tools as tools

    engine, model = experiment
    inpa = dict(
        **opencl_config,
        dt=engine.dt_ext,
        t=engine.t,
        dh=float(engine.dh),
        sdo=int(engine.sdo) * 2,
        density_sampling=engine.density_sampling,
        npml=engine.npml,
        max_velocity=engine.max_velocity,
        sd=1.3,
        tl_gamma=[0.1, 0.2],
    )
    data = {"p": np.zeros((engine.nt_ext, engine.nr * engine.ns), np.float32)}
    tl = TimeLapse(
        data, data, inpa, engine.src, engine.rec_loc, (engine.nz, engine.nx), 0, 15
    )
    vector = tools.vel_dict2vec(model)
    tl.xrest = np.concatenate((vector, vector * 1.01))
    x = tl.xrest.copy()
    _, gradient = tl.tl_fprime(x, 40.0, 0, 2)
    rng = np.random.default_rng(13)
    direction = rng.standard_normal(x.shape)
    step = 0.25
    plus = tl.tl_fprime(x + step * direction, 40.0, 0, 2)[0]
    minus = tl.tl_fprime(x - step * direction, 40.0, 0, 2)[0]
    np.testing.assert_allclose(
        (plus - minus) / (2 * step), np.dot(gradient, direction), rtol=1e-2, atol=1e-4
    )


def test_checkpoint_density_and_unpadded_model(experiment, opencl_config):
    engine, model = experiment
    inpa = dict(
        **opencl_config,
        dt=engine.dt_ext,
        t=engine.t,
        dh=float(engine.dh),
        sdo=int(engine.sdo) * 2,
        density_sampling=engine.density_sampling,
        npml=0,
        max_velocity=engine.max_velocity,
    )
    locations = np.array([[50.0, 50.0]], dtype=np.float32)
    source = Source(locations, inpa["dh"], inpa["dt"])
    source.Ricker(35.0, scale_factor=1e6)
    results = []
    for density in (10, 70):
        wave = WavePropagator(
            inpa, source, np.array([[70.0, 60.0]]), (engine.nz, engine.nx), chpr=density
        )
        data = wave.forward_modeling(model)["p"]
        results.append(wave.gradient({"p": -data}))
    for name in ("vp", "rho"):
        np.testing.assert_allclose(
            results[0][name], results[1][name], rtol=3e-5, atol=1e-10
        )


def test_optimizers_decrease_their_objective(experiment, opencl_config):
    from pyfwi_acoustic.fwi import FWI
    from pyfwi_acoustic.optimization import FWI as Newton
    from pyfwi_acoustic import fwi_tools as tools

    engine, model = experiment
    inpa = dict(
        **opencl_config,
        dt=engine.dt_ext,
        t=engine.t,
        dh=float(engine.dh),
        sdo=int(engine.sdo) * 2,
        density_sampling=engine.density_sampling,
        npml=engine.npml,
        max_velocity=engine.max_velocity,
        cg_maxiter=3,
        grad_coeff=[2.0, 0.5],
    )
    observed = {"p": np.zeros((engine.nt_ext, engine.nr * engine.ns), np.float32)}
    for method in ("lbfgs", "cg", "sd", "gn"):
        cls = Newton if method == "gn" else FWI
        fw = cls(
            observed, inpa, engine.src, engine.rec_loc, (engine.nz, engine.nx), chpr=15
        )
        initial, _ = fw.fprime(tools.vel_dict2vec(model), None)
        recovered, history = fw(
            model, method=method, iter=[1], freqs=[None], n_params=2, k_0=1, k_end=3
        )
        cost, _ = fw.fprime(tools.vel_dict2vec(recovered), None)
        assert cost < initial
        assert history.shape == (1, 1)
        status = fw.optimizer_status[-1]
        assert status["iterations"] == 1 and status["evaluations"] >= 1


def test_derivatives_retain_the_source_of_their_forward_run(experiment):
    engine, model = experiment
    data = engine.forward_modeling(model)["p"]
    residual = {"p": -np.ones_like(data)}
    direction = {"vp": np.ones_like(model["vp"]), "rho": np.zeros_like(model["rho"])}
    gradient = engine.gradient(residual)
    tangent = engine.born_modeling(direction)["p"]
    second = engine.gradient_second_order(residual, g_conventional_vp=gradient["vp"])
    engine.src.w *= -0.5
    repeated = engine.gradient(residual)
    repeated_second = engine.gradient_second_order(
        residual, g_conventional_vp=gradient["vp"]
    )
    for name in ("vp", "rho"):
        np.testing.assert_array_equal(repeated[name], gradient[name])
        np.testing.assert_array_equal(repeated_second[name], second[name])
    np.testing.assert_array_equal(engine.born_modeling(direction)["p"], tangent)
    np.testing.assert_allclose(
        engine.forward_modeling(model)["p"], -0.5 * data, rtol=2e-6
    )


@pytest.mark.parametrize("stage", ["propagation", "formatting"])
def test_failed_forward_invalidates_all_derivatives(experiment, monkeypatch, stage):
    from pyfwi_acoustic import wave_propagation as wave

    engine, model = experiment
    data = engine.forward_modeling(model)["p"]

    def fail(*args, **kwargs):
        raise RuntimeError("Forward attempt failed")

    if stage == "propagation":
        monkeypatch.setattr(engine, "forward_propagator", fail)
    else:
        monkeypatch.setattr(wave.acq, "seismic_section", fail)
    with pytest.raises(RuntimeError, match="Forward attempt"):
        engine.forward_modeling(model)
    with pytest.raises(ValueError, match="forward_modeling"):
        engine.gradient({"p": np.ones_like(data)})
    with pytest.raises(ValueError, match="forward_modeling"):
        engine.gradient_second_order(
            {"p": np.ones_like(data)}, g_conventional_vp=np.ones_like(model["vp"])
        )
    with pytest.raises(ValueError, match="forward_modeling"):
        engine.born_modeling(
            {name: np.ones_like(value) for name, value in model.items()}
        )


def test_reused_autograd_bridge_retains_each_forward_source(experiment):
    torch = pytest.importorskip("torch")
    from pyfwi_acoustic.torchfwi import Fwi

    engine, model = experiment
    vp = torch.tensor(model["vp"], requires_grad=True)
    rho = torch.tensor(model["rho"], requires_grad=True)
    first = Fwi.apply(engine, vp, rho)
    expected_first = engine.gradient({"p": -first.detach().numpy()})
    engine.src.w *= -0.5
    current_wavelet = engine.src.w.copy()
    second = Fwi.apply(engine, vp * 1.01, rho)
    expected_second = engine.gradient({"p": -second.detach().numpy()})
    for data, expected, vp_scale in (
        (first, expected_first, 1.0),
        (second, expected_second, 1.01),
    ):
        actual = torch.autograd.grad(0.5 * data.square().sum(), (vp, rho))
        np.testing.assert_allclose(
            actual[0].numpy(), vp_scale * expected["vp"], rtol=3e-6
        )
        np.testing.assert_allclose(actual[1].numpy(), expected["rho"], rtol=3e-6)
        np.testing.assert_array_equal(engine.src.w, current_wavelet)


@pytest.fixture
def small_survey(opencl_config):
    config = dict(
        **opencl_config,
        t=0.02,
        dt=0.002,
        dh=10.0,
        sdo=4,
        npml=5,
        sd=1.5,
        max_velocity=2500.0,
    )
    source = Source(np.array([[30.0, 40.0], [50.0, 60.0]]), 10.0, 0.002)
    source.delta()
    source.w *= 1e-6
    receivers = np.array([[30.0, 40.0], [40.0, 40.0], [50.0, 60.0]])
    data = np.arange(11 * 3 * 2, dtype=np.float32).reshape(11, 3, 2)
    return data, config, source, receivers, (18, 20)


@pytest.mark.parametrize("vintage", ["baseline", "monitor"])
@pytest.mark.parametrize("axes", [(0, 1), (1, 2)])
def test_reject_misordered_gather_axes(small_survey, vintage, axes):
    from pyfwi_acoustic.tlfwi import TimeLapse

    data, config, source, receivers, shape = small_survey
    # Both permutations have the right element count but assign samples incorrectly.
    wrong = data.swapaxes(*axes)
    baseline, monitor = (wrong, data) if vintage == "baseline" else (data, wrong)
    with pytest.raises(ValueError, match="shape"):
        TimeLapse(baseline, monitor, config, source, receivers, shape, 0, 15)


def test_adjoint_residuals_follow_the_acquisition_axes(small_survey):
    data, config, source, receivers, shape = small_survey
    wave = WavePropagator(config, source, receivers, shape, chpr=15)
    wave.forward_modeling(dict(vp=np.full(shape, 1800.0), rho=np.full(shape, 1650.0)))
    traces = np.concatenate([data[:, :, 0], data[:, :, 1]], axis=1)
    weight = wave.gradient(traces)["vp"]
    for gradient, args in (
        (wave.gradient, ()),
        (wave.gradient_second_order, (weight,)),
    ):
        with pytest.raises(ValueError, match="shape"):
            gradient({"p": data.swapaxes(1, 2)}, *args)
        expected = gradient({"p": traces}, *args)
        actual = gradient({"p": data}, *args)
        for name in ("vp", "rho"):
            np.testing.assert_allclose(actual[name], expected[name], rtol=1e-6)


@pytest.mark.parametrize("layout", ["2d", "3d"])
def test_double_difference_preserves_shot_order_and_gain(small_survey, layout):
    from pyfwi_acoustic.tlfwi import TimeLapse

    data, config, source, receivers, shape = small_survey
    config["seismogram_shape"] = layout
    model = dict(vp=np.full(shape, 1800.0), rho=np.full(shape, 1650.0))
    traces = np.concatenate([data[:, :, 0], data[:, :, 1]], axis=1)
    tl = TimeLapse(data, {"p": 2 * traces}, config, source, receivers, shape, 0, 15)
    np.testing.assert_array_equal(tl.b_dobs["p"], traces)
    reference = tl.forward_modeling(model)["p"]
    if layout == "3d":
        reference = np.concatenate([reference[:, :, 0], reference[:, :, 1]], axis=1)
    # Zero iterations isolate the composite observation from model updates.
    tl(model, iter=0, freqs=[None], tl_method="dd", n_params=2, k_0=1, k_end=3)
    np.testing.assert_allclose(tl.inv_obj.d_obs["p"], traces + config["sd"] * reference)


def test_all_time_lapse_strategies_return_changes(experiment, opencl_config):
    from pyfwi_acoustic.tlfwi import TimeLapse

    engine, model = experiment
    inpa = dict(
        **opencl_config,
        dt=engine.dt_ext,
        t=engine.t,
        dh=float(engine.dh),
        sdo=int(engine.sdo) * 2,
        density_sampling=engine.density_sampling,
        npml=engine.npml,
        max_velocity=engine.max_velocity,
    )
    observed = {"p": np.zeros((engine.nt_ext, engine.nr * engine.ns), np.float32)}
    tl = TimeLapse(
        observed,
        observed,
        inpa,
        engine.src,
        engine.rec_loc,
        (engine.nz, engine.nx),
        0,
        15,
    )
    for method in ("pa", "cc", "dd", "sim", "wa", "cj", "cd", "cu"):
        result, _ = tl(
            model, iter=[0], freqs=[None], tl_method=method, n_params=2, k_0=1, k_end=3
        )
        for name in ("vp", "rho"):
            np.testing.assert_array_equal(
                result["dm"][name], np.zeros_like(model[name])
            )


def test_masked_norm_and_zero_residual_action(small_survey):
    torch = pytest.importorskip("torch")
    _, config, src, rec, shape = small_survey
    wave = WavePropagator(
        dict(config, density_sampling="face"), src, rec, shape, chpr=12
    )
    vp = torch.full(shape, 1800.0, dtype=torch.float64, requires_grad=True)
    rho = torch.full(shape, 1700.0, dtype=torch.float64, requires_grad=True)
    ref = reference_data(wave, vp, rho)
    data = wave.forward_modeling(
        dict(vp=vp.detach().numpy(), rho=rho.detach().numpy())
    )["p"]
    cost = 0.5 * ref.square().sum()
    grad = torch.autograd.grad(cost, vp, create_graph=True)[0]
    gm = -0.5 * rho * vp**3 * grad
    expected = torch.autograd.grad(0.5 * gm[5:].square().sum(), (vp, rho))
    weight = wave.gradient(-data)["vp"]
    weight[:5] = 0
    actual = wave.gradient_second_order(-data, weight)
    for key, value in zip(("vp", "rho"), expected):
        assert relative_error(actual[key], value.detach().numpy()) < 2e-3
    zeros = np.zeros_like(data)
    a = wave.gradient_second_order(zeros, weight, include_explicit=False)
    b = wave.gradient_second_order({"p": zeros}, weight, include_explicit=False)
    np.testing.assert_array_equal(a["vp"], b["vp"])
    assert np.any(a["vp"])
