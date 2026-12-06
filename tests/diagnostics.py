"""Small reproducible experiments shared by command-line derivative diagnostics."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pyfwi_acoustic.acquisition import Source, acq_parameters
from pyfwi_acoustic.wave_propagation import WavePropagator
from pyfwi_acoustic.fwi import FWI
from pyfwi_acoustic import fwi_tools as tools
from pyfwi_acoustic.processing import prepare_residual


def build_experiment(order=4, geometry="surface", platform=0, device=0):
    shape = (32, 40)
    inpa = dict(
        dt=0.002,
        t=0.16,
        dh=5.0,
        sdo=order,
        npml=8,
        max_velocity=3200.0,
        platform=platform,
        device=device,
        acq_type={"surface": 1, "crosswell": 0, "combined": 2}[geometry],
    )
    locations, receivers, _, wells = acq_parameters(
        2, 10.0, shape[1] * 5.0, shape[0] * 5.0, 5.0, order, inpa["acq_type"]
    )
    source = Source(locations, 5.0, inpa["dt"])
    source.Ricker(35.0, scale_factor=1e6)
    zz, xx = np.mgrid[: shape[0], : shape[1]]
    initial = dict(
        vp=(1900 + 20 * np.sin(xx / 7) * np.cos(zz / 5)).astype(np.float32),
        rho=(1650 + 30 * np.cos(xx / 5)).astype(np.float32),
    )
    truth = {key: value.copy() for key, value in initial.items()}
    target = (zz - 18) ** 2 + (xx - 22) ** 2 < 6**2
    truth["vp"][target] = 2300.0
    truth["rho"][target] = 1800.0
    wave = WavePropagator(inpa, source, receivers, shape, n_well_rec=wells, chpr=0)
    observed = wave.forward_modeling(truth)
    engines = {
        objective: FWI(
            observed,
            inpa,
            source,
            receivers,
            shape,
            n_well_rec=wells,
            chpr=15,
            objective_type=objective,
        )
        for objective in ("conventional", "second_order")
    }
    return initial, engines


def cost_only(engine, vector, frequency=None):
    model = engine.vec2dict(vector, engine.nz, engine.nx)
    predicted = prepare_residual(engine.forward_modeling(model), engine.sd_scale)
    cost, residual = tools.cost_seismic(
        predicted,
        engine.d_obs,
        engine.CF,
        fn=engine.fn,
        freq=frequency,
        order=3,
        axis=1,
    )
    if engine.objective_type == "conventional":
        return float(cost)
    gv = engine.gradient(prepare_residual(residual, engine.sd_scale))["vp"]
    vp, rho = (np.asarray(model[key], dtype=float) for key in ("vp", "rho"))
    return 0.5 * float(np.sum((gv / (-2 / (rho * vp**3))) ** 2))
