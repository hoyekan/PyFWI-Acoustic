"""Independent regression cases for inversion, sampling, and restart integrity."""

import json
from pathlib import Path

import numpy as np
import pytest

from pyfwi_acoustic import fwi_tools as ft
from pyfwi_acoustic._numerics import face_density, face_transpose, recording_samples
from pyfwi_acoustic.optimization import linesearch
from pyfwi_acoustic.acquisition import Source


@pytest.fixture
def benchmark(monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "example"))
    import marmousi_benchmark

    return marmousi_benchmark


def test_face_interpolation_order_and_transpose():
    rng = np.random.default_rng(5)
    rho = rng.uniform(1.0, 2.0, (8, 11))
    w = rng.normal(size=(2, *rho.shape))
    np.testing.assert_allclose(
        np.vdot(face_density(rho), w), np.vdot(rho, face_transpose(w)), atol=1e-13
    )
    errors = []
    for n in (16, 32, 64):
        z, x = np.mgrid[:n, :n] / n
        bx, bz = face_density(1 + x * x + 2 * z * z)
        errors.append(
            np.max(abs(bx[:, 1:] - (1 + (x[:, 1:] - 0.5 / n) ** 2 + 2 * z[:, 1:] ** 2)))
        )
        np.testing.assert_allclose(
            bz[1:] - (1 + x[1:] ** 2 + 2 * (z[1:] - 0.5 / n) ** 2), 0.5 / n**2
        )
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4.0)
    # An oblique density discontinuity averages the two cells sharing a face.
    rho = np.where(x + z >= 1, 2400.0, 1800.0)
    bx, bz = face_density(rho)
    assert bx[32, 32] == bz[32, 32] == 2100.0
    assert bx[31, 32] == 1800.0 and bz[33, 32] == 2400.0


def test_sampling_endpoints_and_stability_helper():
    for dtype in (float, np.float32, np.float64):
        assert recording_samples(0.1, dtype(0.001)) == 101
        assert recording_samples(dtype(0.0998), dtype(0.001)) == 100
    a = ft.dispersion_stability(1500.0, 4, 100.0)
    assert a == ft.dispersion_stability(np.full((4, 5), 1500.0), 2, 100.0)
    assert ft.dispersion_stability(
        1500.0, 4, 100.0, half_order=True
    ) == ft.dispersion_stability(1500.0, 8, 100.0)
    assert 0 < a[1] < ft.Fdm(4).dt_computation(1500.0, a[0])
    for value in (0, -1, np.nan, np.inf, 1j):
        with pytest.raises(ValueError):
            ft.dispersion_stability(value, 4, 100.0)


def test_line_search_is_invariant_to_large_positive_scaling():
    x = np.array([2000.0])
    for scale in (1.0, 1e20, 1e40):

        def cost(v):
            return 0.5 * scale * (v[0] - 1999.0) ** 2

        def grad(v):
            return scale * (v - 1999.0)

        alpha, final, _ = linesearch(cost, grad, x, -grad(x))
        np.testing.assert_allclose(x - alpha * grad(x), 1998.75)
        np.testing.assert_allclose(final / cost(x), 0.0625)


@pytest.mark.parametrize(
    "name",
    ["l1", "l2", "l2_hilbert", "l2_envelope", "l2_intensity", "exponential_cost"],
)
def test_dictionary_losses_respect_time_first(name):
    a = np.arange(24.0).reshape(4, 3, 2) / 100
    b = np.zeros_like(a)
    fn = ft.CostFunction(name)
    expected, gradient = fn(a.reshape(4, 6), b.reshape(4, 6))
    actual, adj = fn({"p": a}, {"p": b})
    np.testing.assert_allclose(expected, actual)
    np.testing.assert_allclose(gradient.reshape(a.shape), adj["p"])
    with pytest.raises(ValueError):
        ft.cost_seismic({"p": a}, {"p": b.swapaxes(1, 2)}, fn)
    with pytest.raises(ValueError):
        fn({"p": a}, {"p": b.swapaxes(1, 2)})


def test_exponential_dynamic_range():
    x = np.array([100.0])
    with pytest.raises(FloatingPointError):
        ft.CostFunction("exponential_cost")(x, 0 * x)
    c, r = ft.CostFunction("exponential_cost", tau=1e4)(x, 0 * x)
    np.testing.assert_allclose([c, r[0]], [1e4 * np.e, -200 * np.e])


def test_tensor_input_contract():
    pytest.importorskip("torch")
    from pyfwi_acoustic.wave_propagation_torch import WavePropagator

    xs = np.array([[20.0, 20.0]])
    cfg = dict(dh=10.0, t=0.1, dt=np.float32(0.001), sdo=4)
    src = Source(xs, 10.0, cfg["dt"])
    src.delta()
    with pytest.raises(ValueError):
        WavePropagator(cfg, src, xs + 1j, (12, 14))
    wave = WavePropagator(cfg, src, xs, (12, 14))
    assert wave.nt_ext == 101
    model = dict(vp=np.full((12, 14), 1500.0), rho=np.full((12, 14), 1700.0))
    with pytest.raises(ValueError):
        wave.forward_modeling(dict(model, vp=model["vp"] + 2j))
    src.w[0] = np.nan
    with pytest.raises(ValueError):
        wave.forward_modeling(model)


class Toy:
    shape = (4, 3)

    def __init__(self, path, value=2000.0):
        self.start = {"vp": np.full(self.shape, value, dtype="f")}
        self.out = path
        self.calls = 0
        self.outer_calls = 0

    def initial(self):
        return self.evaluate(self.start["vp"], "initial")

    def evaluate(self, vp, label):
        self.calls += 1
        score = float(np.sum(vp.astype(float) ** 2) / 2)
        return dict(
            vp=vp.copy(),
            J=score,
            phi=score,
            g=vp.astype(float),
            residual=np.ones((2, 1)),
        )

    def outer(self, state, label):
        self.outer_calls += 1
        return dict(h=state["g"])


@pytest.mark.parametrize("method", ["conventional", "second_order"])
def test_resume_checks_gaps_lineage_and_content(benchmark, tmp_path, method):
    toy = Toy(tmp_path)

    def run():
        return benchmark.run_inversion(toy, method, iterations=3, freeze=0)

    first = run()
    assert first["status"] == "target_reached"
    before = toy.calls
    np.testing.assert_array_equal(run()["vp"], first["vp"])
    assert toy.calls == before + 1
    folder = tmp_path / method
    (folder / "step_002.npz").unlink()
    (folder / "step_003.npz").write_bytes(b"partial write")
    if method == "second_order":
        benchmark.save_npz(
            folder / "outer_001.npz", parent_key="unrelated", h=np.full(toy.shape, -1.0)
        )
    np.testing.assert_array_equal(run()["vp"], 1985.0)
    path = folder / "step_002.npz"
    values = benchmark.read_npz(path)
    benchmark.save_npz(
        path, **dict(values, parent_key="wrong parent", vp=np.full(toy.shape, 2020.0))
    )
    np.testing.assert_array_equal(run()["vp"], 1985.0)
    path.write_bytes(b"truncated")
    np.testing.assert_array_equal(run()["vp"], 1985.0)


def test_stop_reasons(benchmark, tmp_path):
    engine = Toy(tmp_path, 1000.0)
    result = benchmark.run_inversion(engine, "conventional", freeze=0)
    assert result["accepted"] == 0 and result["status"] == "projected_stationary"
    assert (
        json.loads((tmp_path / "conventional/status.json").read_text())["accepted"] == 0
    )
    stuck = Toy(tmp_path)
    stuck.outer = lambda state, label: dict(h=-state["g"])
    result = benchmark.run_inversion(stuck, "second_order", freeze=0)
    assert result["status"] == "line_search_exhausted" and len(result["rejected"]) == 9


def test_geometry_objective_and_bound(benchmark):
    shots = np.array([[1953.33, 20.0]])
    receivers = np.array([[1460.0, 40.0]])
    _, _, offsets = benchmark.grid_geometry(shots, receivers, 20.0)
    assert offsets[0] == 500.0
    x = np.ones((3, 2))
    assert benchmark.phi_value(x, x, x, 1) == 0.5
    assert benchmark.phi_value(x, x, x) == 0.75
    assert benchmark.reachable_rmse(x, x + 300, 50, 5, 0, (0, 1000)) == 50.0
    obs = np.zeros((101, 1))
    obs[30] = 1
    pred = np.roll(obs, 12, axis=0)
    lag, _ = benchmark.trace_delays(obs, obs - pred, 0.001, 10.0, offsets)
    np.testing.assert_allclose(lag, 0.012)


def test_pulse_reflections_against_large_domain():
    """Compare reflected energy at a fixed receiver before the distant return."""
    pytest.importorskip("torch")
    from pyfwi_acoustic.wave_propagation_torch import WavePropagator

    def pulse(n, sponge):
        origin = (n // 2) * 10.0
        src = Source(np.array([[origin, origin]]), 10.0, 0.001)
        src.Ricker(16.0, scale_factor=1e6)
        config = dict(
            t=0.46,
            dt=0.001,
            dh=10.0,
            npml=sponge,
            pml_dir=2,
            pmlR=1e-6,
            max_velocity=1600.0,
            sdo=4,
            density_sampling="face",
        )
        wave = WavePropagator(config, src, np.array([[origin + 40, origin]]), (n, n))
        model = dict(vp=np.full((n, n), 1500.0), rho=np.full((n, n), 1700.0))
        return wave.forward_modeling(model)["p"][:, 0].astype(float)

    reference = pulse(101, 0)
    bare = pulse(41, 0)
    damped = pulse(41, 12)
    # A 40 m direct path in a homogeneous medium should arrive before
    # a roundtrip to the edge. The first check also guards against muting.
    np.testing.assert_allclose(
        damped[:180], reference[:180], atol=1e-5 * np.max(abs(reference))
    )

    def err(a):
        return np.linalg.norm((a - reference)[200:])

    assert 0 < err(damped) < 0.5 * err(bare)


def test_manufactured_variable_density_operator():
    # p = sin(2 pi x), rho = 2 + x. Compare div((1/rho) grad p)
    # on a fixed interior interval so no boundary closure enters the order test.
    error = []
    for n in (32, 64, 128):
        h = 1 / n
        x = np.arange(n + 1, dtype=float) * h
        p = np.tile(np.sin(2 * np.pi * x), (12, 1))
        rho = np.tile(2 + x, (12, 1))
        stencil = ft.Fdm(4)
        bx = 1 / face_density(rho)[0]
        div = stencil.dxp(bx * stencil.dxm(p, h), h)
        exact = (
            -((2 * np.pi) ** 2) * p[0] / (2 + x)
            - 2 * np.pi * np.cos(2 * np.pi * x) / (2 + x) ** 2
        )
        interior = slice(n // 4, 3 * n // 4)
        error.append(np.max(abs(div[6, interior] - exact[interior])))
    assert error[0] > 3 * error[1] and error[1] > 3 * error[2]


def test_auto_rejects_stale_summary(benchmark, tmp_path):
    out = tmp_path
    benchmark.write_json(
        out / "optimizer.json",
        dict(step_cap=5.0, frozen_rows=3, algorithm="projected_sd"),
    )
    benchmark.write_json(
        out / "survey.json",
        dict(fast=False, state_links="sha256", config={"density_sampling": "face", "t": 2.5}),
    )
    for name in ["history.csv", "line_search.csv", "comparison.npz"]:
        (out / name).write_bytes(b"fixture")
    files = {f.name: benchmark.digest(f) for f in out.iterdir()}
    benchmark.write_json(
        out / "summary.json", dict(requested=5, include_stress=True, sha256=files)
    )
    assert benchmark.summary_ready(out, 5, 5.0, 3)
    assert not benchmark.summary_ready(out, 50, 5.0, 3)
    assert not benchmark.summary_ready(out, 5, 5.0, 3, duration=4.0)
    (out / "history.csv").write_bytes(b"partial")
    assert not benchmark.summary_ready(out, 5, 5.0, 3)
