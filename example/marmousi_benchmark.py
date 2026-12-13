"""Numerical helpers for the companion Marmousi inversion notebook."""

import hashlib
import json
import time
import threading
from zipfile import BadZipFile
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


ALGORITHM = "projected_sd"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_models(directory, density="initial", bias=0.0, freeze=3):
    """Return the bundled models with the density convention of marmousi_test."""
    models = []
    for tag in ("True", "Init"):
        path = Path(directory) / f"v{tag}_176x851_float32.bin"
        vp = np.fromfile(path, np.float32).reshape((176, 851), order="F")
        if not np.isfinite(vp).all() or np.min(vp) <= 0:
            raise ValueError(f"Bad velocity in {path}")
        # Match marmousi_test.ipynb by deriving density before smoothing vp.
        # Both inversions hold the chosen density fixed throughout the run.
        rho = Density().gardner(vp)
        models.append(
            dict(vp=vp if tag == "True" else gaussian_filter(vp, 1.0), rho=rho)
        )
    truth, start = models
    if density == "matched":
        start["rho"] = truth["rho"].copy()
    elif density != "initial":
        raise ValueError("density must be 'matched' or 'initial'")
    if not np.isfinite(bias) or abs(bias) > 10:
        raise ValueError("Use a starting bias between -10 and 10 percent.")
    if bias:
        start["vp"][freeze:] = np.clip(
            start["vp"][freeze:] * (1 + bias / 100), 1000, 4900
        )
    return models


def fingerprint(values):
    """Hash field boundaries, shapes and bytes, including the saved parent key."""
    h = hashlib.sha256()
    for key, value in sorted(values.items()):
        arr = np.asarray(value)
        if arr.dtype.hasobject:
            raise ValueError("Object arrays are not valid benchmark data.")
        h.update(json.dumps([key, arr.dtype.str, arr.shape]).encode())
        h.update(np.ascontiguousarray(arr).view(np.uint8))
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def linked_state(path, expected):
    """Only data written for this exact run, method and parent may be reused."""
    state = read_npz(path, verified=True)
    if str(state.get("parent_key", "")) != expected:
        raise ValueError(f"Parent mismatch in {path.name}")
    return state


def grid_geometry(shots, receivers, dh):
    sx, rx = (np.rint(x / dh) * dh for x in (shots, receivers))
    return sx, rx, np.abs(sx[:, None, 0] - rx[None, :, 0]).ravel()


def reachable_rmse(start, truth, steps, cap, freeze, bounds):
    """Ideal per-cell bound, including float32 rounding and frozen rows."""
    lo, hi = start.astype(float), start.astype(float)
    for _ in range(steps):
        lo[freeze:] = np.clip(lo[freeze:] - cap, *bounds).astype(np.float32)
        hi[freeze:] = np.clip(hi[freeze:] + cap, *bounds).astype(np.float32)
    return float(np.sqrt(np.mean((truth - np.clip(truth, lo, hi)) ** 2)))


def save_npz(path, **values):
    # Resume only sees the final .npz name once the archive is closed.
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as stream:
        np.savez(stream, checksum=fingerprint(values), **values)
    tmp.replace(path)


def read_npz(path, verified=False):
    with np.load(path, allow_pickle=False) as data:
        values = {key: data[key] for key in data.files}
    checksum = values.pop("checksum", None)
    if (verified or checksum is not None) and str(checksum) != fingerprint(values):
        raise ValueError(f"Missing or invalid checksum in {path.name}")
    return values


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

    # Drain earlier commands before timing. The second finish waits for
    # this evaluation's queued work before the timer stops.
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


def phi_value(vp, rho, g_vp, exclude=0):
    """Full compressibility norm by default, optionally restricted to free rows."""
    # At fixed density, m = 1/(rho * vp**2) gives dvp/dm = -rho * vp**3 / 2.
    # The solver has summed the shots already, so the norm includes cross terms.
    g_m = -0.5 * rho.astype(np.float64) * vp.astype(np.float64) ** 3 * g_vp
    return float(0.5 * np.sum(g_m[exclude:] ** 2))


def source_hashes(models):
    package = Path(__import__("pyfwi_acoustic").__file__).parent
    inputs = [Path(models) / f"v{tag}_176x851_float32.bin" for tag in ("True", "Init")]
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
    source += [Path(__file__), Path(__file__).with_name("device_replay.py")]
    return {p.name: digest(p) for p in inputs + source}


class Survey:
    """Configures acquisition geometry and wave propagation."""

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
        density="initial",
        density_sampling="node",
        bias=0.0,
        freeze=3,
        norm="full",
        observation_file=None,
    ):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        if (
            norm not in ("full", "active")
            or not isinstance(freeze, int)
            or not 0 <= freeze < 176
        ):
            raise ValueError("Choose norm 'full' or 'active' and a valid frozen strip.")
        self.freeze = freeze
        self.exclude = freeze if norm == "active" else 0
        self.observation_file = (
            Path(observation_file) if observation_file is not None else None
        )
        self.truth, self.start = load_models(models, density, bias, freeze)
        self.unbiased = (
            load_models(models, density)[1]["vp"] if bias else self.start["vp"]
        )
        self.shape = self.truth["vp"].shape
        dh = 20.0
        self.config = dict(
            dt=0.001,
            t=duration,
            sdo=4,
            density_sampling=density_sampling,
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
            # Second-order replay stores p, vx, vz and three mu fields per step.
            # This estimate covers the interval cache only, excluding other buffers.
            need = (1 + int(np.diff(w.chp).max())) * 6 * w.p_b.size
            if need > 0.75 * w.ctx.devices[0].global_mem_size:
                raise MemoryError(
                    "Replay too large for this device. Increase chpr or use fast=False."
                )
        self.meta = dict(
            state_links="sha256",
            density=density,
            norm=norm,
            bias=bias,
            freeze=freeze,
            observations=digest(self.observation_file)
            if self.observation_file is not None
            else "synthetic",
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
            sha256=source_hashes(models),
        )
        # Keep restarts tied to the same survey, inputs, solver and OpenCL device.
        manifest = self.out / "survey.json"
        if manifest.exists() and json.loads(manifest.read_text()) != self.meta:
            raise ValueError(
                "Survey, inputs, device or package changed. Choose a new run directory."
            )
        if not manifest.exists() and any(self.out.rglob("*.npz")):
            raise ValueError("Unidentified result files. Choose a new run directory.")
        write_json(manifest, self.meta)
        self.scope = fingerprint(dict(metadata=json.dumps(self.meta, sort_keys=True)))
        self.observed = None
        self.current = None

    def geometry(self):
        shots, receivers, _ = grid_geometry(
            self.shots, self.receivers, self.config["dh"]
        )
        return dict(shots=shots, receivers=receivers, dt=self.config["dt"])

    def observe(self):
        path = self.out / "observed.npz"
        if path.exists():
            self.observed = linked_state(path, self.scope)["p"]
        else:
            print("Preparing observed data", flush=True)
            with measure(self.wave) as timing:
                if self.observation_file is None:
                    p = self.wave.forward_modeling(self.truth)["p"]
                else:
                    with np.load(self.observation_file, allow_pickle=False) as obs:
                        # Require a survey on this same receiver/time grid.
                        for key, value in self.geometry().items():
                            if key not in obs or not np.array_equal(obs[key], value):
                                raise ValueError(
                                    f"External observation mismatch for {key}"
                                )
                        p = np.asarray(obs["p"])
                    if np.iscomplexobj(p):
                        raise ValueError("External pressure must be real.")
                    p = p.astype(np.float32)
                if (
                    p.shape != (self.meta["nt_ext"], self.meta["nr"] * self.meta["ns"])
                    or not np.isfinite(p).all()
                    or not np.any(p)
                ):
                    raise ValueError("Invalid observed data shape, values or energy")
                save_npz(path, p=p, parent_key=self.scope)
                self.observed = p
            print(f"Observations ready in {timing['seconds']:.1f} s", flush=True)
        self.initial_key = fingerprint(dict(scope=self.scope, observed=self.observed))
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
            phi = phi_value(vp, model["rho"], g, self.exclude)
            if not (np.isfinite(J) and np.isfinite(phi) and np.all(np.isfinite(g))):
                raise FloatingPointError("Non-finite objective or gradient")
        self.current = vp.copy()
        print(
            f"{name} | J={J:.8e}, Phi={phi:.8e}, {timing['seconds']:.1f} s", flush=True
        )
        return dict(vp=vp, J=J, phi=phi, g=g, residual=residual, **timing)

    # Computes the second-order gradient.
    def outer(self, state, name):
        """Apply the outer adjoint with the same binary mask used in phi_value."""
        print(f"{name} | second-order adjoint", flush=True)
        with measure(self.wave) as timing:
            # A restored step contains the residual and gradient. Rebuild the
            # forward wavefield checkpoints if the propagator lacks this model.
            if not np.array_equal(self.current, state["vp"]):
                self.wave.forward_modeling(dict(vp=state["vp"], rho=self.start["rho"]))
                self.current = state["vp"].copy()
            # For a binary mask W, (Wg)^2 = g*(Wg) pointwise, including
            # the explicit material term in the full second-order adjoint.
            weight = state["g"].copy()
            weight[: self.exclude] = 0
            h = self.wave.gradient_second_order({"p": state["residual"]}, weight)["vp"]
            if not np.all(np.isfinite(h)):
                raise FloatingPointError("Non-finite outer gradient")
        print(f"{name} | outer gradient ready in {timing['seconds']:.1f} s", flush=True)
        return dict(h=h, **timing)

    def initial(self):
        if self.observed is None:
            self.observe()
        path = self.out / "initial.npz"
        if path.exists():
            return linked_state(path, self.initial_key)
        initial = self.evaluate(self.start["vp"], "initial")
        initial["parent_key"] = self.initial_key
        save_npz(path, **initial)
        return initial


# Performs iterative inversion, line searches and checkpoint recovery.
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
        np.isfinite([cap, armijo, *bounds]).all()
        and all(
            isinstance(x, (int, np.integer)) and not isinstance(x, bool)
            for x in (freeze, iterations, backtracks)
        )
        and freeze == getattr(survey, "freeze", freeze)
        and cap > 0
        and 0 <= freeze < survey.shape[0]
        and 0 < armijo < 1
        and iterations >= 1
        and bounds[0] < bounds[1]
        and backtracks >= 0
    ):
        raise ValueError("Invalid inversion settings")
    if np.any((survey.start["vp"] < bounds[0]) | (survey.start["vp"] > bounds[1])):
        raise ValueError("Initial model lies outside the velocity bounds")
    # The iteration target can grow on resume. Keep the update rule fixed.
    freeze, iterations, backtracks = int(freeze), int(iterations), int(backtracks)
    settings = dict(
        step_cap=float(cap),
        frozen_rows=freeze,
        vp_bounds=list(bounds),
        armijo=armijo,
        max_backtracks=backtracks,
        algorithm=ALGORITHM,
    )
    manifest = survey.out / "optimizer.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Optimizer settings differ. Select a new directory.")
    write_json(manifest, settings)
    state = survey.initial()
    where = survey.out / method
    where.mkdir(exist_ok=True)
    target = "J" if method == "conventional" else "phi"

    def finish(count, status, **detail):
        summary = dict(
            method=method, requested=iterations, accepted=count, status=status, **detail
        )
        write_json(where / "status.json", summary)
        return dict(state, **summary)

    # Contents and ancestry are both checked. After a gap, rebuild every
    # descendant even if a newer file happens to have the requested name.
    prefix = True
    for index in range(1, iterations + 1):
        path = where / f"step_{index:03d}.npz"
        key = fingerprint(
            dict(
                method=method,
                index=index,
                settings=json.dumps(settings, sort_keys=True),
                previous=fingerprint(state),
            )
        )
        if prefix and path.exists():
            try:
                saved = linked_state(path, key)
            except (ValueError, OSError, EOFError, BadZipFile, KeyError):
                print(f"Rebuilding invalid state at update {index}", flush=True)
            else:
                state = saved
                print(f"{method} | restored update {index}", flush=True)
                continue
        reuse_outer = prefix
        prefix = False
        label = f"{method} {index}/{iterations}"
        if method == "second_order":
            # Update k uses the gradient of Phi at model k-1. Cache that expensive
            # adjoint separately so an interrupted line search can reuse it.
            outer_path = (
                survey.out / "initial_outer.npz"
                if index == 1
                else where / f"outer_{index - 1:03d}.npz"
            )
            outer = None
            if reuse_outer and outer_path.exists():
                try:
                    outer = linked_state(outer_path, key)
                except (ValueError, OSError, EOFError, BadZipFile, KeyError):
                    print("Rebuilding an invalid outer gradient", flush=True)
            if outer is None:
                outer = survey.outer(state, label)
                save_npz(outer_path, parent_key=key, **outer)
            gradient = outer["h"]
        else:
            gradient = state["g"]
        if not np.isfinite(gradient).all():
            raise FloatingPointError(f"{label} | nonfinite gradient")
        # Remove outward directions before normalization. An active bound
        # cannot be allowed to shrink every remaining free component.
        parent = state["vp"].astype(np.float64)
        direction = -gradient.astype(float)
        direction[:freeze] = 0
        direction[(parent <= bounds[0]) & (direction < 0)] = 0
        direction[(parent >= bounds[1]) & (direction > 0)] = 0
        magnitude = float(np.max(np.abs(direction)))
        if magnitude == 0:
            return finish(index - 1, "projected_stationary")
        direction /= magnitude
        trial_log = []
        for attempt in range(backtracks + 1):
            step = cap / (2**attempt)
            candidate = np.clip(parent + step * direction, *bounds).astype(np.float32)
            # Use the actual displacement after clipping and float32 rounding
            # in the Armijo test for the objective selected by this method.
            displacement = candidate - parent
            slope = float(np.sum(gradient * displacement))
            if not np.any(displacement):
                return finish(index - 1, "rounding_limit", rejected=trial_log)
            if not np.isfinite(slope) or slope >= 0:
                raise FloatingPointError(f"{label} | invalid descent slope")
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
                    parent_key=key,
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
            return finish(index - 1, "line_search_exhausted", rejected=trial_log)
    return finish(iterations, "target_reached")


def stress_starts(survey, freeze=3):
    """Perturb the starting velocity below the frozen strip, retaining density."""
    if freeze != survey.freeze:
        raise ValueError("Stress and inversion freeze settings differ")
    if survey.observed is None:
        survey.observe()
    # Each biased start is a single evaluation. Neither inversion resumes
    # from these models, so the lag test measures sensitivity at startup.
    for bias in (-10, 10):
        path = survey.out / f"bias_{bias:+d}.npz"
        key = f"{survey.initial_key}-stress-{bias}-{freeze}"
        if path.exists():
            linked_state(path, key)
            continue
        # Stress controls always refer to the original smoothed velocity,
        # even when this experiment already starts at a nonzero bias.
        vp = survey.unbiased.copy()
        vp[freeze:] = np.clip(vp[freeze:] * (1.0 + bias / 100.0), 1000, 4900)
        state = survey.evaluate(vp, f"start {bias:+d}%")
        save_npz(path, parent_key=key, **state)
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
        # A short record may have no arrivals at these offsets. Keep the
        # inversion history and mark the timing diagnostic as unavailable.
        return np.full(ntr, np.nan), np.full(ntr, np.nan)
    window = min(nt - 1, int(np.floor(1 / (fdom * dt))))
    # Zero padding prevents a late arrival from wrapping to the trace start.
    nfft = next_fast_len(2 * nt - 1)
    delay = np.full(ntr, np.nan)
    similarity = np.full(ntr, np.nan)
    selected = np.flatnonzero(mask)
    for k in range(0, len(selected), 64):
        indices = selected[k : k + 64]
        a = observed[:, indices].astype(float).T
        b = a - residual[:, indices].T
        norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        # Correlate predicted b against observed a. Negative lags wrap to
        # the end of the FFT output, so put them first before locating the peak.
        cross = irfft(rfft(b, nfft) * rfft(a, nfft).conj(), nfft)
        corr = np.concatenate((cross[:, -window:], cross[:, : window + 1]), axis=1)
        peak = np.argmax(corr, axis=1)
        ok = norm > 0
        delay[indices[ok]] = (peak[ok] - window) * dt
        similarity[indices[ok]] = corr[np.flatnonzero(ok), peak[ok]] / norm[ok]
    # An unobservable lag is missing, never treated as a zero delay.
    return delay, similarity


def summary_ready(out, iterations, cap, freeze, *, models=None, **requested):
    """A complete matching summary is the only automatic review shortcut."""
    out = Path(out)
    try:
        summary = json.loads((out / "summary.json").read_text())
        settings = json.loads((out / "optimizer.json").read_text())
        meta = json.loads((out / "survey.json").read_text())
        # A data export may qualify its optimizer name with the survey format.
        # Only read-only review accepts an externally qualified name.
        algorithm = ALGORITHM
        if "version" in meta:
            if models is not None or type(meta["version"]) is not int:
                return False
            algorithm = f"{ALGORITHM}_v{meta['version']}"
        if (
            summary["requested"] != iterations
            or settings["step_cap"] != cap
            or settings["frozen_rows"] != freeze
            or not summary["include_stress"]
            or settings["algorithm"] != algorithm
        ):
            return False
        if models is not None and meta["sha256"] != source_hashes(models):
            return False
        values = dict(
            meta,
            duration=meta["config"]["t"],
            density_sampling=meta["config"]["density_sampling"],
        )
        if any(values.get(key) != value for key, value in requested.items()):
            return False
        files = summary["sha256"]
        required = {
            "survey.json",
            "optimizer.json",
            "comparison.npz",
            "history.csv",
            "line_search.csv",
        }
        if meta["fast"]:
            required.add("replay.json")
        return required.issubset(files) and all(
            digest(out / name) == files[name] for name in required
        )
    except (ValueError, KeyError, TypeError, OSError):
        return False


def window_flags(obs, residual, dt, fdom, offsets, start, end):
    """A separate energy selection in each time gate avoids domination by early arrivals."""
    start, end = round(start / dt), round(end / dt)
    if end - start < 2:
        return 0, 0
    lags, _ = trace_delays(obs[start:end], residual[start:end], dt, fdom, offsets)
    valid = np.isfinite(lags)
    return int(valid.sum()), int(np.count_nonzero(np.abs(lags[valid]) * fdom >= 0.5))


def evaluate_history(out, models, iterations, include_stress=True):
    """Recompute common diagnostics from the accepted states without a GPU."""
    # Calculates reconstruction errors, convergence metrics and exports results.
    import csv

    out = Path(out)
    meta = json.loads((out / "survey.json").read_text())
    settings = json.loads((out / "optimizer.json").read_text())
    linked = "state_links" in meta or "norm" in meta
    freeze = settings["frozen_rows"]
    exclude = freeze if meta.get("norm") == "active" else 0
    truth, start = load_models(
        models, meta.get("density", "initial"), meta.get("bias", 0), freeze
    )
    for tag in ("True", "Init"):
        name = f"v{tag}_176x851_float32.bin"
        if digest(Path(models) / name) != meta["sha256"][name]:
            raise ValueError(f"Model file changed: {name}")
    scope = fingerprint(dict(metadata=json.dumps(meta, sort_keys=True)))
    obs = (
        linked_state(out / "observed.npz", scope)
        if linked
        else read_npz(out / "observed.npz")
    )["p"]
    initial_key = fingerprint(dict(scope=scope, observed=obs))
    dh, dt = meta["config"]["dh"], meta["config"]["dt"]
    fdom = meta["fdom"]
    shots, receivers = surface_seismic(
        meta["ns"], dh, truth["vp"].shape[1] * dh, dh, 4, src_depth=dh, rec_depth=2 * dh
    )
    requested_shots, requested_receivers = shots, receivers
    shots, receivers, offsets = grid_geometry(shots, receivers, dh)
    if (
        obs.shape != (meta["nt_ext"], offsets.size)
        or not np.isfinite(obs).all()
        or not np.any(obs)
    ):
        raise ValueError("Recorded pressure does not match the survey")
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
        requested_shots=requested_shots,
        requested_receivers=requested_receivers,
        offsets=offsets,
        dt=dt,
        dh=dh,
        fdom=fdom,
    )
    # The compact archive keeps one shot for plotting. The metrics below
    # use the full survey, with the same trace mask for all lag comparisons.
    center = (len(shots) - 1) // 2
    section = slice(center * len(receivers), (center + 1) * len(receivers))
    arrays.update(shot_index=center, observed=obs[:, section].copy())

    def metrics(state, name, index):
        residual, vp = state["residual"], state["vp"]
        if (
            residual.shape != obs.shape
            or vp.shape != true_vp.shape
            or state["g"].shape != vp.shape
        ):
            raise ValueError("Invalid checkpoint shape")
        if (
            not np.isfinite(state["g"]).all()
            or not np.isfinite([state["J"], state["phi"]]).all()
        ):
            raise FloatingPointError("Non-finite saved objective or gradient")
        if not np.isfinite(residual).all() or not np.isfinite(vp).all():
            raise FloatingPointError(f"Nonfinite field in {name}, update {index}")
        J = float(state["J"])
        phi = float(state["phi"])
        raw = np.einsum("ij,ij->", residual, residual, dtype=np.float64)
        np.testing.assert_allclose(raw, 2 * J, rtol=2e-6)
        np.testing.assert_allclose(
            phi, phi_value(vp, start["rho"], state["g"], exclude), rtol=1e-10, atol=0
        )
        np.testing.assert_array_equal(
            vp[: settings["frozen_rows"]], start["vp"][: settings["frozen_rows"]]
        )
        diff = vp - true_vp
        lag, corr = trace_delays(obs, residual, dt, fdom, offsets)
        eligible = np.isfinite(lag)
        cycles = np.abs(lag[eligible]) * fdom
        middle = (len(obs) // 2) * dt
        early, early_flags = window_flags(obs, residual, dt, fdom, offsets, 0, middle)
        late, late_flags = window_flags(
            obs, residual, dt, fdom, offsets, middle, len(obs) * dt
        )
        deep = round(1500 / dh)
        full = phi_value(vp, start["rho"], state["g"])
        active = phi_value(vp, start["rho"], state["g"], freeze)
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
            full_Phi=full,
            active_Phi=active,
            early_count=early,
            early_flags=early_flags,
            late_count=late,
            late_flags=late_flags,
            deep_rmse_m_s=float(np.sqrt(np.mean(diff[deep:] ** 2))),
            deep_rms_change_m_s=float(
                np.sqrt(np.mean((vp[deep:].astype(float) - start["vp"][deep:]) ** 2))
            ),
            data_rms=float(np.sqrt(raw / residual.size)),
            relative_data_l2_pct=float(100 * np.sqrt(raw / obs_energy)),
            vp_rmse_m_s=float(np.sqrt(np.mean(diff**2))),
            vp_relative_l2_pct=float(
                100 * np.linalg.norm(diff) / np.linalg.norm(true_vp)
            ),
            vp_mae_m_s=float(np.mean(np.abs(diff))),
            lag_trace_count=int(eligible.sum()),
            median_abs_lag_ms=float(1000 * np.median(np.abs(lag[eligible])))
            if eligible.any()
            else np.nan,
            median_correlation=float(np.median(corr[eligible]))
            if eligible.any()
            else np.nan,
            lag_over_04_pct=float(100 * np.mean(cycles >= 0.4))
            if eligible.any()
            else np.nan,
            lag_over_05_pct=float(100 * np.mean(cycles >= 0.5))
            if eligible.any()
            else np.nan,
            lag_over_06_pct=float(100 * np.mean(cycles >= 0.6))
            if eligible.any()
            else np.nan,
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

    initial = (
        linked_state(out / "initial.npz", initial_key)
        if linked
        else read_npz(out / "initial.npz")
    )
    np.testing.assert_array_equal(initial["vp"], start["vp"])
    initial_id = fingerprint(initial)
    statuses = {}
    first = metrics(initial, "initial", 0)
    annotate(first, [resource(initial)], 0)
    rows.append(first)
    del initial
    for name in ("conventional", "second_order"):
        target = "J" if name == "conventional" else "Phi"
        # Charge each path for the shared initial evaluation once. Each step
        # also includes rejected trials and any second-order adjoint.
        elapsed = first["cumulative_s"]
        previous = first
        parent_id = initial_id
        count = iterations
        if linked:
            status = json.loads((out / name / "status.json").read_text())
            count = status["accepted"]
            if (
                status["requested"] != iterations
                or not 0 <= count <= iterations
                or status["method"] != name
            ):
                raise ValueError("Requested steps do not match the recorded run status")
            statuses[name] = status
        for i in range(1, count + 1):
            key = fingerprint(
                dict(
                    method=name,
                    index=i,
                    settings=json.dumps(settings, sort_keys=True),
                    previous=parent_id,
                )
            )
            path = out / name / f"step_{i:03d}.npz"
            state = linked_state(path, key) if linked else read_npz(path)
            parent_id = fingerprint(state)
            row = metrics(state, name, i)
            items = []
            if name == "second_order":
                src = (
                    out / "initial_outer.npz"
                    if i == 1
                    else out / name / f"outer_{i - 1:03d}.npz"
                )
                items.append(resource(linked_state(src, key) if linked else read_npz(src)))
            records = json.loads(str(state["trials"]))
            for number, rec in enumerate(records, 1):
                trials.append(dict(method=name, iteration=i, attempt=number, **rec))
                items.append(rec)
            if (
                not records
                or not records[-1]["accepted"]
                or sum(r["accepted"] for r in records) != 1
            ):
                raise ValueError(f"Invalid trial sequence for {name} {i}")
            for attempt, rec in enumerate(records):
                value = rec["J" if target == "J" else "phi"]
                slope = rec["slope"]
                expected = (
                    value < previous[target]
                    and value <= previous[target] + settings["armijo"] * slope
                )
                if (
                    not np.isfinite([value, slope]).all()
                    or slope >= 0
                    or expected != rec["accepted"]
                    or rec["step"] != settings["step_cap"] / (2**attempt)
                ):
                    raise ValueError(f"Invalid Armijo trial for {name} {i}")
            if row["J"] != records[-1]["J"] or row["Phi"] != records[-1]["phi"]:
                raise ValueError(f"Inconsistent objectives at {name} {i}")
            parent = arrays["initial" if i == 1 else f"{name}_{i - 1}_vp"]
            actual = float(np.max(abs(state["vp"].astype(float) - parent)))
            lo, hi = settings["vp_bounds"]
            if (
                actual != float(state["step"])
                or actual > records[-1]["step"] + 5e-4
                or np.any((state["vp"] < lo) | (state["vp"] > hi))
            ):
                raise ValueError(f"Invalid velocity step at {name} {i}")
            elapsed = annotate(row, items, elapsed, float(state["step"]), len(records))
            rows.append(row)
            previous = row
            del state
    if include_stress:
        for bias in (-10, 10):
            path = out / f"bias_{bias:+d}.npz"
            state = (
                linked_state(path, f"{initial_key}-stress-{bias}-{freeze}")
                if linked
                else read_npz(path)
            )
            row = metrics(state, f"bias_{bias:+d}", 0)
            annotate(row, [resource(state)], 0)
            rows.append(row)
            del state
    for row in rows:
        for metric in ("J", "Phi"):
            row[metric + "_ratio"] = (
                row[metric] / first[metric]
                if first[metric]
                else (1.0 if not row[metric] else np.inf)
            )
    names = [
        "history.csv",
        "line_search.csv",
        "comparison.npz",
        "survey.json",
        "optimizer.json",
    ]
    if meta["fast"] and (out / "replay.json").exists():
        names.append("replay.json")
    for filename, data in (("history.csv", rows), ("line_search.csv", trials)):
        path = out / filename
        tmp = path.with_suffix(".pending")
        with tmp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(data[0])
                if data
                else [
                    "method",
                    "iteration",
                    "attempt",
                    "step",
                    "slope",
                    "accepted",
                    "J",
                    "phi",
                ],
            )
            writer.writeheader()
            writer.writerows(data)
        tmp.replace(path)
    tmp = out / "comparison.pending"
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(out / "comparison.npz")
    bound = reachable_rmse(
        start["vp"],
        true_vp,
        iterations,
        settings["step_cap"],
        freeze,
        settings["vp_bounds"],
    )
    write_json(
        out / "summary.json",
        dict(
            requested=iterations,
            include_stress=include_stress,
            paths=statuses,
            rmse_bound=bound,
            sha256={name: digest(out / name) for name in names},
        ),
    )
    return rows, arrays
