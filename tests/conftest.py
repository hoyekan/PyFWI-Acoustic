"""Explicit OpenCL selection for the numerical regression suite."""

import json
import os

import pytest

from opencl_support import OpenCLUnavailableError, select_opencl_device


def resolve_opencl_device(platforms, identity):
    """Resolve a uniquely identified device even if native indices are reordered."""
    import pyopencl as cl
    from opencl_support import resolve_opencl_device as resolve

    return resolve(platforms, identity, cl)


def pytest_addoption(parser):
    group = parser.getgroup("OpenCL")
    group.addoption("--opencl-platform", type=int, help="OpenCL platform index")
    group.addoption(
        "--opencl-device", type=int, help="Device index within the platform"
    )
    group.addoption(
        "--require-opencl",
        action="store_true",
        help="Fail hardware tests instead of skipping when no OpenCL device is available.",
    )


@pytest.fixture(scope="session")
def opencl_selection(request):
    """Unavailable explicitly selected hardware is a failure, never a skip."""
    platform = request.config.getoption("--opencl-platform")
    device = request.config.getoption("--opencl-device")
    identity_json = os.environ.get("PYFWI_TEST_OPENCL_DEVICE")
    required = (
        platform is not None
        or device is not None
        or identity_json is not None
        or request.config.getoption("--require-opencl")
    )
    try:
        import pyopencl as cl
    except (ImportError, OSError) as error:
        if required:
            pytest.fail(f"Requested OpenCL hardware requires PyOpenCL: {error}")
        pytest.skip(f"PyOpenCL is unavailable: {error}")
    try:
        identity = json.loads(identity_json) if identity_json is not None else None
        if identity_json is not None and not isinstance(identity, dict):
            raise ValueError("The requested OpenCL identity must be a JSON object.")
        return select_opencl_device(
            cl, platform=platform, device=device, identity=identity
        )
    except OpenCLUnavailableError as error:
        if required:
            pytest.fail(f"Requested OpenCL hardware is unavailable: {error}")
        pytest.skip(str(error))
    except (ValueError, KeyError, TypeError) as error:
        pytest.fail(f"Cannot select the requested OpenCL hardware: {error}")


@pytest.fixture(scope="session")
def opencl_config(opencl_selection):
    """Indices resolved in this process; identity is also available to wheel tests."""
    return dict(platform=opencl_selection[0], device=opencl_selection[1])
