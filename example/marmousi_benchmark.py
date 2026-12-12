"""Numerical helpers for the companion Marmousi inversion notebook."""

import hashlib
import json
import time
import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil
import pyopencl as cl
from scipy.ndimage import gaussian_filter

from pyfwi_acoustic import Source, WavePropagator
from pyfwi_acoustic.acquisition import surface_seismic
from pyfwi_acoustic.rock_physics import Density
from device_replay import DeviceReplay


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_models(directory):
    """Return the bundled models with the density convention of marmousi_test."""
    models = []
    for tag in ("True", "Init"):
        path = Path(directory) / f"v{tag}_176x851_float32.bin"
        vp = np.fromfile(path, np.float32).reshape((176, 851), order="F")
        if not np.isfinite(vp).all() or np.min(vp) <= 0:
            raise ValueError(f"Bad velocity in {path}")
        rho = Density().gardner(vp)
        models.append(
            dict(vp=vp if tag == "True" else gaussian_filter(vp, 1.0), rho=rho)
        )
    return models


def save_npz(path, **values):
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as stream:
        np.savez(stream, **values)
    tmp.replace(path)


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def device_bytes(wave):
    """Count unique explicit OpenCL buffers owned by this experiment."""
    buffers = [v for v in vars(wave).values() if isinstance(v, cl.Buffer)]
    for slots in getattr(wave, "_slots", {}).values():
        buffers.extend(slots)
    return sum({b.int_ptr: b.size for b in buffers}.values())


@contextmanager
def measure(wave):
    """Wall clock, sampled process working set and allocated OpenCL storage."""
    proc = psutil.Process()
    done = threading.Event()
    result = {"peak_rss": proc.memory_info().rss}

    def sample():
        while not done.wait(0.2):
            result["peak_rss"] = max(result["peak_rss"], proc.memory_info().rss)

    wave.queue.finish()
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    start = time.perf_counter()
    try:
        yield result
        wave.queue.finish()
    finally:
        done.set()
        sampler.join()
        result["seconds"] = time.perf_counter() - start
        result["peak_rss"] = max(result["peak_rss"], proc.memory_info().rss)
        result["buffer_bytes"] = device_bytes(wave)
        result["checkpoint_bytes"] = sum(x.nbytes for x in wave.W.values())


def phi_value(vp, rho, g_vp):
    """Unmasked compressibility norm of the summed multi-shot gradient."""
    g_m = -0.5 * rho.astype(np.float64) * vp.astype(np.float64) ** 3 * g_vp
    return float(0.5 * np.sum(g_m * g_m))


class Survey:
    def __init__(
        self,
        models,
        out,
        *,
        platform=0,
        device=0,
        fast=True,
        nshots=10,
        duration=2.5,
        chpr=0.5,
        fdom=3.0,
    ):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.truth, self.start = load_models(models)
        self.shape = self.truth["vp"].shape
        dh = 20.0
        self.config = dict(
            dt=0.001,
            t=duration,
            sdo=4,
            dh=dh,
            acq_type=1,
            npml=20,
            pmlR=1e-6,
            pml_dir=2,
            g_smooth=0,
            energy_balancing=False,
            max_velocity=6000.0,
            platform=platform,
            device=device,
        )
        self.fdom = fdom
        self.shots, self.receivers = surface_seismic(
            nshots, dh, dh * self.shape[1], dh, 4, src_depth=dh, rec_depth=2 * dh
        )
        src = Source(self.shots, dh, self.config["dt"])
        src.Ricker(fdom)
        engine = DeviceReplay if fast else WavePropagator
        self.wave = engine(self.config, src, self.receivers, self.shape, chpr=chpr)
        w = self.wave
        if w.nchp < 2:
            raise ValueError("Positive checkpoint density is required.")
        if fast:
            need = (1 + int(np.diff(w.chp).max())) * 6 * w.p_b.size
            if need > 0.75 * w.ctx.devices[0].global_mem_size:
                raise MemoryError(
                    "Replay too large for this device. Increase chpr or use fast=False."
                )
        package = Path(__import__("pyfwi_acoustic").__file__).parent
        inputs = [
            Path(models) / f"v{tag}_176x851_float32.bin" for tag in ("True", "Init")
        ]
        source = [
            package / f
            for f in (
                "wave_propagation.py",
                "acquisition.py",
                "_numerics.py",
                "processing.py",
                "fwi_tools.py",
                "rock_physics.py",
                "kernel/acoustic.cl",
            )
        ]
        self.meta = dict(
            config=self.config,
            fdom=fdom,
            chpr=chpr,
            ns=nshots,
            nr=w.nr,
            nt=int(w.nt),
            nt_ext=int(w.nt_ext),
            grid=list(self.shape),
            fast=fast,
            device=w.ctx.devices[0].name.strip(),
            driver=w.ctx.devices[0].driver_version,
            sha256={p.name: digest(p) for p in inputs + source},
        )
        manifest = self.out / "survey.json"
        if manifest.exists() and json.loads(manifest.read_text()) != self.meta:
            raise ValueError(
                "Survey, inputs, device or package changed. Choose a new run directory."
            )
        manifest.write_text(json.dumps(self.meta, indent=2))
        self.observed = None
        self.current = None

    def observe(self):
        path = self.out / "observed.npz"
        if not path.exists():
            print("Modeling observed data", flush=True)
            with measure(self.wave) as timing:
                p = self.wave.forward_modeling(self.truth)["p"]
                if not np.all(np.isfinite(p)):
                    raise FloatingPointError("Invalid observed data")
            save_npz(path, p=p, **timing)
            print(f"Observations ready in {timing['seconds']:.1f} s", flush=True)
        self.observed = read_npz(path)["p"]
        return self.observed

    def evaluate(self, vp, name):
        """One forward and one adjoint. Return both objectives and raw dJ/dvp."""
        vp = np.ascontiguousarray(vp, dtype=np.float32)
        model = dict(vp=vp, rho=self.start["rho"])
        print(f"{name} | modeling and adjoint", flush=True)
        self.current = None
        with measure(self.wave) as timing:
            predicted = self.wave.forward_modeling(model)["p"]
            residual = self.observed - predicted
            # Match CostFunction.l2's double precision subtraction without copying
            # the whole survey into multiple simultaneous float64 arrays.
            J = 0.0
            for s in range(0, residual.shape[1], 128):
                region = np.s_[:, s : s + 128]
                diff = self.observed[region].astype(float) - predicted[region]
                J += 0.5 * float(np.sum(diff * diff))
            del predicted
            g = self.wave.gradient({"p": residual})["vp"]
            phi = phi_value(vp, model["rho"], g)
            if not (np.isfinite(J) and np.isfinite(phi) and np.all(np.isfinite(g))):
                raise FloatingPointError("Non-finite objective or gradient")
        self.current = vp.copy()
        print(
            f"{name} | J={J:.8e}, Phi={phi:.8e}, {timing['seconds']:.1f} s", flush=True
        )
        return dict(vp=vp, J=J, phi=phi, g=g, residual=residual, **timing)

    def outer(self, state, name):
        """Use the complete raw multi-shot gradient, including the shallow rows."""
        print(f"{name} | second-order adjoint", flush=True)
        with measure(self.wave) as timing:
            if not np.array_equal(self.current, state["vp"]):
                self.wave.forward_modeling(dict(vp=state["vp"], rho=self.start["rho"]))
                self.current = state["vp"].copy()
            h = self.wave.gradient_second_order({"p": state["residual"]}, state["g"])[
                "vp"
            ]
            if not np.all(np.isfinite(h)):
                raise FloatingPointError("Non-finite outer gradient")
        print(f"{name} | outer gradient ready in {timing['seconds']:.1f} s", flush=True)
        return dict(h=h, **timing)

    def initial(self):
        if self.observed is None:
            self.observe()
        path = self.out / "initial.npz"
        if path.exists():
            return read_npz(path)
        initial = self.evaluate(self.start["vp"], "initial")
        save_npz(path, **initial)
        return initial


def run_inversion(
    survey,
    method,
    iterations=5,
    cap=5.0,
    freeze=3,
    bounds=(1000.0, 4900.0),
    armijo=1e-4,
    backtracks=8,
):
    """Resume projected steepest descent at the last accepted, complete state.

    Both branches recompute J and Phi at every trial so the timings include the
    conventional adjoint for monitoring Phi even on the last J update.
    """
    if method not in ("conventional", "second_order"):
        raise ValueError("Choose conventional or second_order")
    if not (
        cap > 0
        and 0 <= freeze < survey.shape[0]
        and 0 < armijo < 1
        and iterations >= 1
        and bounds[0] < bounds[1]
        and backtracks >= 0
    ):
        raise ValueError("Invalid inversion settings")
    if np.any((survey.start["vp"] < bounds[0]) | (survey.start["vp"] > bounds[1])):
        raise ValueError("Initial model lies outside the velocity bounds")
    settings = dict(
        step_cap=cap,
        frozen_rows=freeze,
        vp_bounds=list(bounds),
        armijo=armijo,
        max_backtracks=backtracks,
        algorithm="projected_sd_v1",
    )
    manifest = survey.out / "optimizer.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Optimizer settings differ. Select a new directory.")
    manifest.write_text(json.dumps(settings, indent=2))
    state = survey.initial()
    where = survey.out / method
    where.mkdir(exist_ok=True)
    target = "J" if method == "conventional" else "phi"
    for index in range(1, iterations + 1):
        path = where / f"step_{index:03d}.npz"
        if path.exists():
            state = read_npz(path)
            print(f"{method} | restored update {index}", flush=True)
            continue
        label = f"{method} {index}/{iterations}"
        if method == "second_order":
            outer_path = (
                survey.out / "initial_outer.npz"
                if index == 1
                else where / f"outer_{index - 1:03d}.npz"
            )
            if not outer_path.exists():
                outer = survey.outer(state, label)
                save_npz(outer_path, **outer)
            gradient = read_npz(outer_path)["h"]
        else:
            gradient = state["g"]
        direction = -gradient.copy()
        direction[:freeze] = 0
        magnitude = np.max(np.abs(direction))
        if not np.isfinite(magnitude) or magnitude == 0:
            raise RuntimeError(f"{label} | no finite nonzero gradient in active cells")
        direction /= magnitude
        parent = state["vp"].astype(np.float64)
        trial_log = []
        for attempt in range(backtracks + 1):
            step = cap / (2**attempt)
            candidate = np.clip(parent + step * direction, *bounds).astype(np.float32)
            displacement = candidate - parent
            slope = float(np.sum(gradient * displacement))
            if not np.isfinite(slope) or slope >= 0:
                raise RuntimeError(f"{label} | no feasible descent step")
            trial = survey.evaluate(candidate, f"{label} trial {attempt + 1}")
            accepted = bool(
                trial[target] < state[target]
                and trial[target] <= state[target] + armijo * slope
            )
            trial_log.append(
                dict(
                    step=step,
                    slope=slope,
                    accepted=accepted,
                    **{
                        k: float(v)
                        for k, v in trial.items()
                        if k not in ("vp", "g", "residual")
                    },
                )
            )
            if accepted:
                trial.update(
                    trials=json.dumps(trial_log),
                    step=float(np.max(abs(displacement))),
                    grad_max=magnitude,
                )
                save_npz(path, **trial)
                state = trial
                print(
                    f"{label} | accepted {target} = {state[target]:.8e} "
                    f"at {state['step']:.4f} m/s",
                    flush=True,
                )
                break
            del trial
        else:
            raise RuntimeError(f"{label} | line search exhausted")
    return state


def stress_starts(survey, freeze=3):
    """Perturb the starting velocity below the frozen strip, retaining density."""
    if survey.observed is None:
        survey.observe()
    for bias in (-10, 10):
        path = survey.out / f"bias_{bias:+d}.npz"
        if path.exists():
            continue
        vp = survey.start["vp"].copy()
        vp[freeze:] *= 1.0 + bias / 100.0
        state = survey.evaluate(vp, f"start {bias:+d}%")
        save_npz(path, **state)
        del state


def trace_delays(observed, residual, dt, fdom, offsets):
    """Signed full-record correlation peak in a fixed +/- one-period window.

    A positive lag means the synthetic trace is later. Only the observations
    determine the trace selection, which is held fixed across all models.
    """
    from scipy.fft import rfft, irfft, next_fast_len

    nt, ntr = observed.shape
    strength = np.einsum("ij,ij->j", observed, observed, dtype=np.float64)
    mask = (strength >= 1e-4 * strength.max()) & (strength > 0) & (offsets >= 500.0)
    if not mask.any():
        raise ValueError("No energetic offsets >= 500 m for the lag diagnostic")
    window = min(nt - 1, int(np.floor(1 / (fdom * dt))))
    nfft = next_fast_len(2 * nt - 1)
    delay = np.full(ntr, np.nan)
    similarity = np.full(ntr, np.nan)
    selected = np.flatnonzero(mask)
    for k in range(0, len(selected), 64):
        indices = selected[k : k + 64]
        a = observed[:, indices].astype(float).T
        b = a - residual[:, indices].T
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cross = irfft(rfft(b, nfft) * rfft(a, nfft).conj(), nfft)
        corr = np.concatenate((cross[:, -window:], cross[:, : window + 1]), axis=1)
        peak = np.argmax(corr, axis=1)
        ok = norm > 0
        delay[indices[ok]] = (peak[ok] - window) * dt
        similarity[indices[ok]] = corr[np.flatnonzero(ok), peak[ok]] / norm[ok]
    if not np.all(np.isfinite(delay[mask])):
        raise ValueError("Zero-energy prediction on a selected trace")
    return delay, similarity


def evaluate_history(out, models, iterations, include_stress=True):
    """Recompute common diagnostics from the accepted states without a GPU."""
    import csv

    out = Path(out)
    meta = json.loads((out / "survey.json").read_text())
    settings = json.loads((out / "optimizer.json").read_text())
    truth, start = load_models(models)
    obs = read_npz(out / "observed.npz")["p"]
    dh, dt = meta["config"]["dh"], meta["config"]["dt"]
    fdom = meta["fdom"]
    shots, receivers = surface_seismic(
        meta["ns"], dh, truth["vp"].shape[1] * dh, dh, 4, src_depth=dh, rec_depth=2 * dh
    )
    offsets = np.abs(shots[:, None, 0] - receivers[None, :, 0]).ravel()
    assert obs.shape == (meta["nt_ext"], offsets.size)
    obs_energy = np.einsum("ij,ij->", obs, obs, dtype=np.float64)
    true_vp = truth["vp"].astype(float)
    rows, trials = [], []
    arrays = dict(
        truth=truth["vp"],
        initial=start["vp"],
        rho_true=truth["rho"],
        rho_fixed=start["rho"],
        shots=shots,
        receivers=receivers,
        offsets=offsets,
        dt=dt,
        dh=dh,
        fdom=fdom,
    )
    center = (len(shots) - 1) // 2
    section = slice(center * len(receivers), (center + 1) * len(receivers))
    arrays.update(shot_index=center, observed=obs[:, section].copy())

    def metrics(state, name, index):
        residual, vp = state["residual"], state["vp"]
        if not np.isfinite(residual).all() or not np.isfinite(vp).all():
            raise FloatingPointError(f"Nonfinite field in {name}, update {index}")
        J = float(state["J"])
        phi = float(state["phi"])
        raw = np.einsum("ij,ij->", residual, residual, dtype=np.float64)
        np.testing.assert_allclose(raw, 2 * J, rtol=2e-6)
        np.testing.assert_allclose(
            phi, phi_value(vp, start["rho"], state["g"]), rtol=1e-10
        )
        np.testing.assert_array_equal(
            vp[: settings["frozen_rows"]], start["vp"][: settings["frozen_rows"]]
        )
        diff = vp - true_vp
        lag, corr = trace_delays(obs, residual, dt, fdom, offsets)
        eligible = np.isfinite(lag)
        cycles = np.abs(lag[eligible]) * fdom
        key = name + "_" + str(index)
        arrays[key + "_vp"] = vp
        arrays[key + "_lags"] = lag
        arrays[key + "_corr"] = corr
        arrays[key + "_residual"] = residual[:, section].copy()
        return dict(
            method=name,
            iteration=index,
            J=J,
            Phi=phi,
            data_rms=float(np.sqrt(raw / residual.size)),
            relative_data_l2_pct=float(100 * np.sqrt(raw / obs_energy)),
            vp_rmse_m_s=float(np.sqrt(np.mean(diff**2))),
            vp_relative_l2_pct=float(
                100 * np.linalg.norm(diff) / np.linalg.norm(true_vp)
            ),
            vp_mae_m_s=float(np.mean(np.abs(diff))),
            lag_trace_count=int(eligible.sum()),
            median_abs_lag_ms=float(1000 * np.median(np.abs(lag[eligible]))),
            median_correlation=float(np.median(corr[eligible])),
            lag_over_04_pct=float(100 * np.mean(cycles >= 0.4)),
            lag_over_05_pct=float(100 * np.mean(cycles >= 0.5)),
            lag_over_06_pct=float(100 * np.mean(cycles >= 0.6)),
            over_half_count=int(np.sum(cycles >= 0.5)),
        )

    fields = ("seconds", "peak_rss", "buffer_bytes", "checkpoint_bytes")

    def resource(state):
        return {key: float(state[key]) for key in fields}

    def annotate(row, items, elapsed, step=0.0, attempts=0):
        elapsed += sum(r["seconds"] for r in items)
        row.update(
            step_m_s=step,
            trials=attempts,
            cumulative_s=elapsed,
            step_s=sum(r["seconds"] for r in items),
            peak_rss_mib=max(r["peak_rss"] for r in items) / 2**20,
            buffers_mib=max(r["buffer_bytes"] for r in items) / 2**20,
            checkpoints_mib=max(r["checkpoint_bytes"] for r in items) / 2**20,
        )
        return elapsed

    initial = read_npz(out / "initial.npz")
    first = metrics(initial, "initial", 0)
    annotate(first, [resource(initial)], 0)
    rows.append(first)
    del initial
    for name in ("conventional", "second_order"):
        target = "J" if name == "conventional" else "Phi"
        elapsed = first["cumulative_s"]
        previous = first
        for i in range(1, iterations + 1):
            state = read_npz(out / name / f"step_{i:03d}.npz")
            row = metrics(state, name, i)
            items = []
            if name == "second_order":
                src = (
                    out / "initial_outer.npz"
                    if i == 1
                    else out / name / f"outer_{i - 1:03d}.npz"
                )
                items.append(resource(read_npz(src)))
            records = json.loads(str(state["trials"]))
            for number, rec in enumerate(records, 1):
                trials.append(dict(method=name, iteration=i, attempt=number, **rec))
                items.append(rec)
            assert records[-1]["accepted"] and sum(r["accepted"] for r in records) == 1
            assert row[target] < previous[target]
            assert (
                row[target]
                <= previous[target] + settings["armijo"] * records[-1]["slope"]
            )
            assert row["lag_trace_count"] == first["lag_trace_count"]
            elapsed = annotate(row, items, elapsed, float(state["step"]), len(records))
            rows.append(row)
            previous = row
            del state
    if include_stress:
        for bias in (-10, 10):
            state = read_npz(out / f"bias_{bias:+d}.npz")
            row = metrics(state, f"bias_{bias:+d}", 0)
            annotate(row, [resource(state)], 0)
            rows.append(row)
            del state
    for row in rows:
        row["J_ratio"] = row["J"] / first["J"]
        row["Phi_ratio"] = row["Phi"] / first["Phi"]
    for filename, data in (("history.csv", rows), ("line_search.csv", trials)):
        with (out / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    np.savez_compressed(out / "comparison.npz", **arrays)
    return rows, arrays
