"""Probe an extracted wheel without importing numerical code from the checkout."""

import argparse
import json
from pathlib import Path

import numpy as np

from opencl_support import select_opencl_device


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--device-identity", help="Run propagation on this exact OpenCL identity."
    )
    args = parser.parse_args(argv)

    import pyfwi_acoustic

    assert Path.cwd() in Path(pyfwi_acoustic.__file__).resolve().parents
    kernel = Path(pyfwi_acoustic.__file__).parent / "kernel/acoustic.cl"
    assert "tangent_velocity" in kernel.read_text(encoding="utf-8")
    if args.device_identity is None:
        return 0

    import pyopencl as cl
    from pyfwi_acoustic import Source, WavePropagator

    platform, device, _, _ = select_opencl_device(
        cl, identity=json.loads(args.device_identity)
    )
    source = Source(np.array([[50.0, 50.0]]), 10.0, 0.002)
    source.Ricker(30.0, scale_factor=1e6)
    parameters = dict(
        dt=0.002,
        t=0.02,
        dh=10.0,
        sdo=4,
        max_velocity=3000.0,
        npml=4,
        platform=platform,
        device=device,
    )
    wave = WavePropagator(
        parameters, source, np.array([[70.0, 50.0]]), (14, 14), chpr=0
    )
    model = dict(
        vp=np.full((14, 14), 2000.0, np.float32),
        rho=np.full((14, 14), 1800.0, np.float32),
    )
    pressure = wave.forward_modeling(model)["p"]
    assert pressure.shape == (11, 1)
    assert np.isfinite(pressure).all() and np.any(pressure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
