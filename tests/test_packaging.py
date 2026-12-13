"""Exercise a wheel extracted away from the source tree."""

import os
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import zipfile

import pytest

from opencl_support import device_identity


ROOT = Path(__file__).resolve().parents[1]


def test_sdist_contains_shared_theory_and_excludes_generated_docs():
    root = Path(__file__).resolve().parents[1]
    selected = os.environ.get("PYFWI_TEST_SDIST")
    archives = [Path(selected)] if selected else list((root / "dist").glob("*.tar.gz"))
    if not archives:
        pytest.skip("Build the source distribution before checking its contents.")
    archive = max(archives, key=lambda path: path.stat().st_mtime)
    with tarfile.open(archive) as bundle:
        names = {name.partition("/")[2] for name in bundle.getnames()}
    assert "theory/discrete_implementation.tex" in names
    assert "tools/check_sources.py" in names
    assert "pyproject.toml" in names
    assert "pyfwi_acoustic/kernel/acoustic.cl" in names
    assert "pyfwi_acoustic/data/Dupuy2011_Moduli_data.mat" in names
    assert not any(name.startswith(("docs/_build", "docs/build/")) for name in names)


@pytest.fixture
def extracted_wheel(tmp_path):
    root = Path(__file__).resolve().parents[1]
    selected = os.environ.get("PYFWI_TEST_WHEEL")
    wheels = [Path(selected)] if selected else list((root / "dist").glob("*.whl"))
    if not wheels:
        pytest.skip("Build the wheel before running the installed-package smoke test.")
    wheel = max(wheels, key=lambda path: path.stat().st_mtime)
    with zipfile.ZipFile(wheel) as bundle:
        # Compare every numerical source/asset, including optional modules,
        # without relying on a separately maintained list of package files.
        package = root / "pyfwi_acoustic"
        assert not any(
            ".ipynb_checkpoints" in Path(name).parts for name in bundle.namelist()
        )
        for source in package.rglob("*"):
            if ".ipynb_checkpoints" in source.relative_to(package).parts:
                continue
            if source.is_file() and source.suffix in {
                ".py",
                ".cl",
                ".bin",
                ".mat",
                ".npy",
            }:
                name = source.relative_to(root).as_posix()
                assert bundle.read(name) == source.read_bytes(), name
        bundle.extractall(tmp_path)
    return tmp_path


def run_wheel_probe(directory, *arguments):
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(directory)
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "tests/wheel_smoke.py"), *arguments],
        cwd=directory,
        env=environment,
        check=True,
    )


def test_wheel_contains_and_loads_numerical_assets(extracted_wheel):
    """Always check package import and asset bytes, even without an OpenCL device."""
    run_wheel_probe(extracted_wheel)


def test_wheel_propagates_on_selected_device(opencl_selection, extracted_wheel):
    """Resolve parent-selected hardware by identity in the isolated subprocess."""
    _, _, runtime, hardware = opencl_selection
    run_wheel_probe(
        extracted_wheel,
        "--device-identity",
        json.dumps(device_identity(runtime, hardware)),
    )
