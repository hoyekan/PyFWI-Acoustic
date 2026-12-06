"""
adjoint_dot_test.py
===================
Machine-precision dot-product test of the GPU update kernels:

    < y , A x >  ==  < A^T y , x >

where A = one forward time step (__update_fwd: velx, velz, pressure) and
A^T = one call of __update_adj (Adjoint_from_pressure_step +
Adjoint_from_velocity_step). Fields are random, supported in the interior
(away from the sdo ring) so stencil-boundary truncation does not enter.

If this passes at float32 precision, the transpose machinery is exact and any
remaining gradient-test error lives in the source/receiver terms or the
correlation kernels (Grad_M / Grad_Rho).
Expected: relative difference ~1e-7 (float32 exact).
"""

import os
import sys
import warnings
import numpy as np
import pyopencl as cl

# Allow running from tests/ by importing the framework from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyfwi_acoustic import acquisition as acq
from pyfwi_acoustic.wave_propagation import WavePropagator

try:
    from pyopencl import CompilerWarning

    warnings.filterwarnings("ignore", category=CompilerWarning)
except ImportError:
    pass


def main():
    dh, fdom, dt, t = 5.0, 25.0, 0.002, 0.35
    nz = nx = 100
    npml = 10
    inpa = {
        "ns": 1,
        "fdom": fdom,
        "dh": dh,
        "dt": dt,
        "acq_type": 1,
        "t": t,
        "npml": npml,
        "pmlR": 1e-5,
        "pml_dir": 2,
        "seisout": 0,
        "seismogram_shape": "2d",
        "energy_balancing": False,
        "g_smooth": 0,
        "sdo": 4,
        "rec_dis": 2 * dh,
    }

    rec_x = np.arange(20, 81, 2, dtype=np.float32) * dh
    rec_loc = np.column_stack([rec_x, np.full_like(rec_x, 10 * dh)]).astype(np.float32)
    src_loc = np.array([[15 * dh, 10 * dh]], dtype=np.float32)
    src = acq.Source(src_loc, dh, dt)
    src.Ricker(fdom)

    model = {
        "vp": np.full((nz, nx), 2000.0, np.float32),
        "rho": np.full((nz, nx), 1800.0, np.float32),
    }
    # mild heterogeneity so kappa/rho weighting errors cannot hide
    yy, xx = np.ogrid[:nz, :nx]
    model["vp"] += 200.0 * np.exp(-((yy - 50) ** 2 + (xx - 50) ** 2) / 400.0).astype(
        np.float32
    )

    W = WavePropagator(inpa, src, rec_loc, (nz, nx), components=0, chpr=15)
    _ = W.forward_modeling(model, show=False)  # initializes kappa/invrho/PML buffers
    W.adjoint_buffer_preparing()

    tnz, tnx = W.tnz, W.tnx
    rng = np.random.default_rng(7)

    def interior_random():
        a = np.zeros((tnz, tnx), dtype=np.float32)
        a[12:-12, 12:-12] = rng.standard_normal((tnz - 24, tnx - 24)).astype(np.float32)
        return a

    def put(buf, arr):
        cl.enqueue_copy(W.queue, buf, np.ascontiguousarray(arr, np.float32))

    def get(buf):
        out = np.empty((tnz, tnx), dtype=np.float32)
        cl.enqueue_copy(W.queue, out, buf)
        return out

    # random input state x = (p, vx, vz) and output covector y
    x = {k: interior_random() for k in ("p", "vx", "vz")}
    y = {k: interior_random() for k in ("p", "vx", "vz")}

    # ---- forward: A x ----
    put(W.p_b, x["p"])
    put(W.vx_b, x["vx"])
    put(W.vz_b, x["vz"])
    W._WavePropagator__update_fwd(np.int32(1))
    Ax = {"p": get(W.p_b), "vx": get(W.vx_b), "vz": get(W.vz_b)}

    # ---- adjoint: A^T y ----
    put(W.ap_b, y["p"])
    put(W.avx_b, y["vx"])
    put(W.avz_b, y["vz"])
    W._WavePropagator__update_adj(W.ap_b, W.avx_b, W.avz_b)
    ATy = {"p": get(W.ap_b), "vx": get(W.avx_b), "vz": get(W.avz_b)}

    lhs = sum(
        np.sum(y[k].astype(np.float64) * Ax[k].astype(np.float64))
        for k in ("p", "vx", "vz")
    )
    rhs = sum(
        np.sum(ATy[k].astype(np.float64) * x[k].astype(np.float64))
        for k in ("p", "vx", "vz")
    )

    print(f"<y, Ax>    = {lhs:+.10e}")
    print(f"<A^T y, x> = {rhs:+.10e}")
    print(f"relative difference = {abs(lhs - rhs) / max(abs(lhs), abs(rhs)):.3e}")
    print("PASS" if abs(lhs - rhs) / max(abs(lhs), abs(rhs)) < 1e-5 else "FAIL")
    return int(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30) >= 1e-5)


if __name__ == "__main__":
    raise SystemExit(main())
