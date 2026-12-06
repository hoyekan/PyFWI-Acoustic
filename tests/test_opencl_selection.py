"""Availability regressions, including a platform whose device query fails."""

import json
import sys
from types import SimpleNamespace

import pytest

import conftest as fixtures
from opencl_support import OpenCLUnavailableError, device_identity, select_opencl_device
import wheel_smoke


class OpenCLError(Exception):
    pass


def hardware(name="Device"):
    return SimpleNamespace(name=name, vendor="Vendor", driver_version="1")


def runtime(devices=(), broken=False, name="Platform"):
    def get_devices():
        if broken:
            raise OpenCLError("clGetDeviceIDs failed: INVALID_VALUE")
        return list(devices)

    return SimpleNamespace(name=name, version="OpenCL 1.2", get_devices=get_devices)


def unavailable_runtime(mode):
    def get_platforms():
        if mode == "platform_error":
            raise OpenCLError("PLATFORM_NOT_FOUND_KHR")
        if mode == "no_platforms":
            return []
        return [runtime(broken=mode == "device_error")]

    return SimpleNamespace(Error=OpenCLError, get_platforms=get_platforms)


def request_for(**changes):
    options = {
        "--opencl-platform": None,
        "--opencl-device": None,
        "--require-opencl": False,
    }
    options.update(changes)
    return SimpleNamespace(config=SimpleNamespace(getoption=lambda name: options[name]))


@pytest.mark.parametrize(
    "mode", ["no_platforms", "platform_error", "no_devices", "device_error"]
)
def test_unavailable_automatic_device_selection_skips(mode, monkeypatch):
    monkeypatch.delenv("PYFWI_TEST_OPENCL_DEVICE", raising=False)
    monkeypatch.setitem(sys.modules, "pyopencl", unavailable_runtime(mode))
    with pytest.raises(pytest.skip.Exception):
        fixtures.opencl_selection.__wrapped__(request_for())


@pytest.mark.parametrize(
    "mode", ["no_platforms", "platform_error", "no_devices", "device_error"]
)
@pytest.mark.parametrize("selection", ["platform", "device", "identity", "required"])
def test_requested_unavailable_hardware_fails_instead_of_skipping(
    mode, selection, monkeypatch
):
    monkeypatch.delenv("PYFWI_TEST_OPENCL_DEVICE", raising=False)
    monkeypatch.setitem(sys.modules, "pyopencl", unavailable_runtime(mode))
    options = {}
    if selection == "identity":
        monkeypatch.setenv(
            "PYFWI_TEST_OPENCL_DEVICE",
            json.dumps(device_identity(runtime(), hardware())),
        )
    else:
        key = {
            "platform": "--opencl-platform",
            "device": "--opencl-device",
            "required": "--require-opencl",
        }[selection]
        options[key] = True if selection == "required" else 0
    with pytest.raises(pytest.fail.Exception):
        fixtures.opencl_selection.__wrapped__(request_for(**options))


@pytest.mark.parametrize("broken", [False, True])
def test_automatic_selection_finds_a_device_after_an_unusable_platform(broken):
    wanted = hardware()
    platforms = [runtime(broken=broken), runtime([wanted], name="Working")]
    cl = SimpleNamespace(Error=OpenCLError, get_platforms=lambda: platforms)
    platform, device, _, selected = select_opencl_device(cl)
    assert (platform, device) == (1, 0)
    assert selected is wanted


def test_explicit_platform_never_falls_back_to_a_different_one():
    cl = SimpleNamespace(
        Error=OpenCLError,
        get_platforms=lambda: [runtime(broken=True), runtime([hardware()])],
    )
    with pytest.raises(OpenCLUnavailableError, match="INVALID_VALUE"):
        select_opencl_device(cl, platform=0)


@pytest.mark.parametrize("platform,device", [(-1, None), (2, None), (0, -1), (0, 1)])
def test_invalid_requested_indices_are_rejected(platform, device):
    cl = SimpleNamespace(
        Error=OpenCLError, get_platforms=lambda: [runtime([hardware()])]
    )
    with pytest.raises(ValueError, match="unavailable"):
        select_opencl_device(cl, platform=platform, device=device)


def test_identity_resolution_ignores_a_broken_duplicate_platform():
    wanted = hardware()
    working = runtime([wanted])
    cl = SimpleNamespace(
        Error=OpenCLError, get_platforms=lambda: [runtime(broken=True), working]
    )
    selected = select_opencl_device(cl, identity=device_identity(working, wanted))
    assert selected[:2] == (1, 0)
    assert selected[3] is wanted


@pytest.mark.parametrize("required", [False, True])
def test_missing_pyopencl_skips_only_when_optional(monkeypatch, required):
    monkeypatch.delenv("PYFWI_TEST_OPENCL_DEVICE", raising=False)
    monkeypatch.setitem(sys.modules, "pyopencl", None)
    expected = pytest.fail.Exception if required else pytest.skip.Exception
    with pytest.raises(expected):
        fixtures.opencl_selection.__wrapped__(
            request_for(**{"--require-opencl": required})
        )


@pytest.mark.parametrize("identity", ["not JSON", "{}", "null", "[]", '"device"'])
def test_malformed_requested_identity_fails(identity, monkeypatch):
    monkeypatch.setenv("PYFWI_TEST_OPENCL_DEVICE", identity)
    cl = SimpleNamespace(
        Error=OpenCLError, get_platforms=lambda: [runtime([hardware()])]
    )
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    with pytest.raises(pytest.fail.Exception):
        fixtures.opencl_selection.__wrapped__(request_for())


def fake_wheel(tmp_path, monkeypatch):
    package = tmp_path / "pyfwi_acoustic"
    kernel = package / "kernel/acoustic.cl"
    kernel.parent.mkdir(parents=True)
    kernel.write_text("tangent_velocity", encoding="utf-8")
    module = SimpleNamespace(__file__=str(package / "__init__.py"))
    monkeypatch.setitem(sys.modules, "pyfwi_acoustic", module)
    monkeypatch.chdir(tmp_path)
    return module


def test_asset_probe_does_not_enumerate_opencl_devices(tmp_path, monkeypatch):
    fake_wheel(tmp_path, monkeypatch)

    def unexpected():
        pytest.fail("The asset-only probe must not query OpenCL devices.")

    cl = SimpleNamespace(Error=OpenCLError, get_platforms=unexpected)
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    assert wheel_smoke.main([]) == 0


def test_numerical_probe_does_not_hide_context_or_kernel_errors(tmp_path, monkeypatch):
    module = fake_wheel(tmp_path, monkeypatch)
    module.Source = lambda *args: SimpleNamespace(Ricker=lambda *args, **kwargs: None)

    def compilation_failure(*args, **kwargs):
        raise RuntimeError("controlled OpenCL kernel failure")

    module.WavePropagator = compilation_failure
    target = hardware()
    platform = runtime([target])
    cl = SimpleNamespace(Error=OpenCLError, get_platforms=lambda: [platform])
    monkeypatch.setitem(sys.modules, "pyopencl", cl)
    with pytest.raises(RuntimeError, match="controlled OpenCL kernel failure"):
        wheel_smoke.main(
            ["--device-identity", json.dumps(device_identity(platform, target))]
        )
