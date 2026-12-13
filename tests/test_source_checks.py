"""Check automatic source discovery, references and validation-tool behavior."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "source_checks", ROOT / "tools/check_sources.py"
)
checks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checks)
GPU_SPEC = importlib.util.spec_from_file_location("gpu_checks", ROOT / "tools/check_gpus.py")
gpu_checks = importlib.util.module_from_spec(GPU_SPEC)
GPU_SPEC.loader.exec_module(gpu_checks)


def test_discovery_finds_ignored_and_nested_sources(tmp_path):
    hidden = tmp_path / "data/private/nested.py"
    hidden.parent.mkdir(parents=True)
    hidden.write_text("value = 1\n")
    notebook = tmp_path / "example/nested/experiment.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text('{"cells": []}')
    generated = tmp_path / "build/generated.py"
    generated.parent.mkdir()
    generated.write_text("cached = True\n")
    files, excluded = checks.project_files(tmp_path)
    assert files == sorted([hidden, notebook])
    assert "build" in excluded


def test_latex_graph_follows_includes_and_checks_labels(tmp_path):
    main = tmp_path / "paper.tex"
    include = tmp_path / "discrete_implementation.tex"
    main.write_text(
        r"\documentclass{article}\input{discrete_implementation}\ref{eq:step}"
    )
    include.write_text(r"\label{eq:step}")
    assert checks.latex_graph([main, include], tmp_path) == {
        "paper.tex": ["discrete_implementation.tex"]
    }
    include.write_text(r"\label{eq:wrong}")
    with pytest.raises(ValueError, match="eq:step"):
        checks.latex_graph([main, include], tmp_path)


@pytest.mark.parametrize(
    "source, pattern",
    [
        (r"\documentclass{article}\input{missing}", "Missing LaTeX dependency"),
        (r"\documentclass{article}\input{\fragment}", "Dynamic LaTeX reference"),
    ],
)
def test_latex_graph_rejects_unresolved_inputs(tmp_path, source, pattern):
    main = tmp_path / "paper.tex"
    main.write_text(source)
    with pytest.raises(ValueError, match=pattern):
        checks.latex_graph([main], tmp_path)


def test_latex_graph_reports_unattached_fragment(tmp_path):
    main = tmp_path / "paper.tex"
    fragment = tmp_path / "forgotten.tex"
    main.write_text(r"\documentclass{article}")
    fragment.write_text("An unattached research derivation.")
    with pytest.raises(ValueError, match="outside the document graph"):
        checks.latex_graph([main, fragment], tmp_path)


def test_notebook_input_paths_and_embedded_examples(tmp_path):
    with pytest.raises(ValueError, match="missing.npy"):
        checks.notebook_inputs('np.load("missing.npy")', tmp_path)
    with pytest.raises(ValueError, match="missing.npy"):
        checks.notebook_inputs('np.load(HERE / "missing.npy")', tmp_path)
    (tmp_path / "known.bin").write_bytes(b"data")
    assert checks.notebook_inputs('np.fromfile("known.bin")', tmp_path) == {
        tmp_path / "known.bin"
    }
    assert checks.notebook_inputs('np.fromfile(HERE / "known.bin")', tmp_path) == {
        tmp_path / "known.bin"
    }
    rst = ".. code-block:: python\n   :linenos:\n\n   value = 3\n"
    assert (
        list(checks.python_examples(Path("notes.rst"), rst))[0].strip() == "value = 3"
    )
    tex = "\\begin{lstlisting}[language=Python]\nvalue = 4\n\\end{lstlisting}"
    assert list(checks.python_examples(Path("notes.tex"), tex)) == ["value = 4\n"]


def test_example_notebooks_select_local_package(tmp_path):
    examples = ROOT / "example"
    setups = set()
    for path in examples.glob("*.ipynb"):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        first = next(c for c in cells if c["cell_type"] == "code")
        setups.add("".join(first["source"]))
    assert len(setups) == 1
    setup = setups.pop()

    # Simulate a second installation earlier on the kernel's search path.
    other = tmp_path / "pyfwi_acoustic"
    other.mkdir()
    (other / "__init__.py").write_text("raise AssertionError('unexpected import')\n")
    probe = f"""
import sys
from pathlib import Path
start = Path.cwd()
sys.path.insert(0, {str(tmp_path)!r})
setup = {setup!r}
exec(setup)
paths = sys.path.copy()
exec(setup)
assert sys.path == paths and Path.cwd() == start
assert HERE == Path({str(examples)!r})
assert Path(pyfwi_acoustic.__file__).resolve() == HERE.parent / 'pyfwi_acoustic' / '__init__.py'
"""
    for directory in (ROOT, examples):
        subprocess.run([sys.executable, "-B", "-c", probe], cwd=directory, check=True)


@pytest.mark.parametrize(
    "name", ["pyfwi_acoustic", "pyfwi_acoustic.fwi", "device_replay", "marmousi_benchmark"]
)
def test_notebook_setup_rejects_foreign_cached_module(name, tmp_path, monkeypatch):
    foreign = SimpleNamespace(__file__=str(tmp_path / "unrelated.py"))
    monkeypatch.setitem(sys.modules, name, foreign)
    helper = ROOT / "example" / "_notebook_setup.py"
    spec = importlib.util.spec_from_file_location("notebook_setup", helper)
    with pytest.raises(RuntimeError, match="Restart the kernel"):
        spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert sys.modules[name] is foreign


@pytest.mark.skipif(sys.platform != "win32", reason="Windows documentation entry point")
@pytest.mark.parametrize("status", [0, 7])
def test_windows_docs_script_preserves_sphinx_exit_status(tmp_path, status):
    probe = tmp_path / "sphinx probe.py"
    probe.write_text(
        f'import sys\nraise SystemExit({status} if "-M" in sys.argv else 0)\n'
    )
    environment = os.environ.copy()
    environment["SPHINXBUILD"] = f'"{sys.executable}" "{probe}"'
    result = subprocess.run(
        ["cmd", "/d", "/c", str(ROOT / "docs/make.bat"), "html"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
    )
    assert result.returncode == status, result.stderr.decode(errors="replace")


def test_gpu_enumeration_keeps_device_index_after_cpu():
    cpu = SimpleNamespace(type=2)
    gpu = SimpleNamespace(
        type=4, name=" GPU ", vendor="Vendor", driver_version="1.0",
        version="OpenCL 1.2", global_mem_size=1024,
    )
    runtime = SimpleNamespace(
        name="Platform", version="OpenCL 1.2", get_devices=lambda: [cpu, gpu],
    )
    cl = SimpleNamespace(get_platforms=lambda: [runtime], device_type=SimpleNamespace(GPU=4))
    devices = gpu_checks.discover_devices(cl)
    assert len(devices) == 1
    assert devices[0]["platform_index"] == 0
    assert devices[0]["device_index"] == 1
    assert devices[0]["name"] == "GPU"


def test_gpu_report_preserves_errors_and_rejects_skips(tmp_path):
    report = tmp_path / "pytest.xml"
    report.write_text(
        '<testsuites><testsuite tests="3" failures="1" errors="0" skipped="1">'
        '<testcase classname="physics" name="forward"><properties>'
        '<property name="forward_relative_error" value="1e-6"/>'
        '</properties></testcase><testcase name="gradient"><failure/></testcase>'
        '<testcase name="optional"><skipped/></testcase></testsuite></testsuites>'
    )
    results = gpu_checks.read_results(report)
    assert results["failures"] == 1 and results["skipped"] == 1
    assert results["properties"]["physics.forward"]["forward_relative_error"] == "1e-6"
    assert not gpu_checks.passed(0, results)
    assert not gpu_checks.passed(0, dict(tests=3, errors=0, failures=0, skipped=1))
    assert not gpu_checks.passed(0, dict(tests=0, errors=0, failures=0, skipped=0))
    assert not gpu_checks.passed(1, dict(tests=3, errors=0, failures=0, skipped=0))
    assert gpu_checks.passed(0, dict(tests=3, errors=0, failures=0, skipped=0))


def test_gpu_runner_handles_unavailable_runtime(monkeypatch, capsys):
    class RuntimeUnavailable(Exception):
        pass

    def unavailable():
        raise RuntimeUnavailable("No OpenCL platforms")

    cl = SimpleNamespace(Error=RuntimeUnavailable, get_platforms=unavailable)
    monkeypatch.setattr(gpu_checks.importlib, "import_module", lambda name: cl)
    with pytest.raises(SystemExit) as result:
        gpu_checks.main(["--list"])
    assert result.value.code == 1
    assert "Cannot enumerate OpenCL GPUs" in capsys.readouterr().err



def _load_gpu_identity_helpers():
    import importlib.util
    from pathlib import Path

    project = Path(__file__).resolve().parents[1]
    modules = []
    for name, relative in (("identity_fixtures", "tests/conftest.py"), ("identity_runner", "tools/check_gpus.py")):
        spec = importlib.util.spec_from_file_location(name, project / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules.append(module)
    return modules


@pytest.mark.parametrize("reverse", [False, True])
def test_gpu_identity_survives_platform_reordering(reverse):
    from types import SimpleNamespace

    fixtures, _ = _load_gpu_identity_helpers()
    target = SimpleNamespace(name="Wanted GPU", vendor="Vendor", driver_version="1")
    other = SimpleNamespace(name="Other GPU", vendor="Other", driver_version="2")
    platforms = [
        SimpleNamespace(name="Wanted platform", version="OpenCL 3", get_devices=lambda: [target]),
        SimpleNamespace(name="Other platform", version="OpenCL 2", get_devices=lambda: [other]),
    ]
    if reverse:
        platforms.reverse()
    identity = dict(platform="Wanted platform", platform_version="OpenCL 3", name="Wanted GPU", vendor="Vendor", driver="1")
    platform, device = fixtures.resolve_opencl_device(platforms, identity)
    assert platforms[platform].get_devices()[device] is target


@pytest.mark.parametrize("count", [0, 2])
def test_gpu_identity_rejects_missing_or_ambiguous_devices(count):
    from types import SimpleNamespace

    fixtures, _ = _load_gpu_identity_helpers()
    device = SimpleNamespace(name="GPU", vendor="Vendor", driver_version="1")
    platform = SimpleNamespace(name="Platform", version="OpenCL", get_devices=lambda: [device] * count)
    identity = dict(platform="Platform", platform_version="OpenCL", name="GPU", vendor="Vendor", driver="1")
    with pytest.raises(ValueError, match="unavailable or ambiguous"):
        fixtures.resolve_opencl_device([platform], identity)


@pytest.mark.parametrize("actual", [None, "Other GPU", "Wanted GPU"])
def test_gpu_report_checks_the_device_actually_used(actual):
    _, runner = _load_gpu_identity_helpers()
    properties = {} if actual is None else {"case": {"opencl_device": actual}}
    assert runner.recorded_device_matches({"properties": properties}, {"name": "Wanted GPU"}) == (actual == "Wanted GPU")
