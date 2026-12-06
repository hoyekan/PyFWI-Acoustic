"""Directional finite differences of both complete objectives and physical blocks."""

import argparse
import numpy as np
from diagnostics import build_experiment, cost_only


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--order", type=int, choices=(4, 8), default=4)
    parser.add_argument(
        "--geometry", choices=("surface", "crosswell", "combined"), default="surface"
    )
    parser.add_argument("--platform", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    initial, engines = build_experiment(
        args.order, args.geometry, args.platform, args.device
    )
    failed = False
    for objective, engine in engines.items():
        vector = engine.dict2vec(initial)
        _, gradient = engine.fprime(vector, freq=None)
        for block, name in enumerate(("vp", "rho")):
            region = slice(block * engine.n_elements, (block + 1) * engine.n_elements)
            direction = np.zeros_like(vector)
            weight = gradient[region]
            direction[region] = weight / max(np.max(np.abs(weight)), 1e-30)
            analytic = float(np.dot(gradient, direction))
            errors = []
            print(f"{objective}: {name}, analytic={analytic:.8e}")
            for h in (8.0, 4.0, 2.0, 1.0, 0.5):
                difference = (
                    cost_only(engine, vector + h * direction)
                    - cost_only(engine, vector - h * direction)
                ) / (2 * h)
                error = abs(difference - analytic) / max(
                    abs(difference), abs(analytic), 1e-30
                )
                errors.append(error)
                print(f"  h={h:5.2f} FD={difference:.8e} relative_error={error:.3e}")
            passed = min(errors) < 1e-2
            failed |= not passed
            print(f"  best={min(errors):.3e}: {'PASS' if passed else 'FAIL'}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
