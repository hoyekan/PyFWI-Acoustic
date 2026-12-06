"""Probe complete conventional gradients at source, edge, and interior pixels."""

import numpy as np
from diagnostics import build_experiment, cost_only


def main():
    initial, engines = build_experiment()
    engine = engines["conventional"]
    vector = engine.dict2vec(initial)
    _, gradient = engine.fprime(vector, None)
    locations = [(int(engine.src.j[0]), int(engine.src.i[0])), (0, 0), (18, 22)]
    for block, name in enumerate(("vp", "rho")):
        for z, x in locations:
            index = block * engine.n_elements + z * engine.nx + x
            direction = np.zeros_like(vector)
            direction[index] = 1
            h = 4.0
            numerical = (
                cost_only(engine, vector + h * direction)
                - cost_only(engine, vector - h * direction)
            ) / (2 * h)
            print(
                f"{name} ({z}, {x}): analytic={gradient[index]:+.8e} FD={numerical:+.8e}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
