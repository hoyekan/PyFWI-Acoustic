"""Select the package and example helpers in this checkout for a Jupyter kernel."""

import sys
from importlib.util import find_spec
from pathlib import Path


def use_project():
    examples = Path(__file__).resolve().parent
    root = examples.parent
    package = root / "pyfwi_acoustic"
    restart = "Restart the kernel and run all cells from this project."

    # Python reuses cached modules even when the search path changes. Never
    # replace live solver classes or mix them with helpers from another folder.
    for name, module in tuple(sys.modules.items()):
        if name == "pyfwi_acoustic" or name.startswith("pyfwi_acoustic."):
            directory = package
        elif name in {"device_replay", "marmousi_benchmark"}:
            directory = examples
        else:
            continue
        origin = getattr(module, "__file__", None)
        if not origin or directory not in Path(origin).resolve().parents:
            raise RuntimeError(f"{name} is already loaded outside this project. {restart}")

    # Re-running the cell must not accumulate duplicate search paths.
    paths = [str(root), str(examples)]
    sys.path[:] = paths + [entry for entry in sys.path if entry not in paths]
    spec = find_spec("pyfwi_acoustic")
    if not spec or not spec.origin or Path(spec.origin).resolve() != package / "__init__.py":
        raise ImportError(f"Cannot resolve the project's pyfwi_acoustic package. {restart}")


use_project()
