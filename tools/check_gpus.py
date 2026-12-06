"""Run the same independent physics regressions on each available OpenCL GPU."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]


def discover_devices(cl):
    """Keep indices from all devices, even when a platform also exposes CPUs."""
    devices = []
    for platform_index, runtime in enumerate(cl.get_platforms()):
        for device_index, device in enumerate(runtime.get_devices()):
            if not device.type & cl.device_type.GPU:
                continue
            devices.append(
                dict(
                    platform_index=platform_index,
                    device_index=device_index,
                    platform=runtime.name.strip(),
                    platform_version=runtime.version.strip(),
                    name=device.name.strip(),
                    vendor=device.vendor.strip(),
                    driver=device.driver_version.strip(),
                    opencl_version=device.version.strip(),
                    memory_bytes=int(device.global_mem_size),
                )
            )
    return devices


def read_results(path):
    """Read pytest's counts and reference errors; skipped tests cannot certify a GPU."""
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall(".//testsuite")
    if not suites:
        raise ValueError("JUnit report has no test suites.")
    summary = {
        name: sum(int(suite.attrib[name]) for suite in suites)
        for name in ("tests", "failures", "errors", "skipped")
    }
    summary["properties"] = {
        case.attrib.get("classname", "") + "." + case.attrib["name"]: {
            prop.attrib["name"]: prop.attrib["value"]
            for prop in case.findall("./properties/property")
        }
        for case in root.iter("testcase")
        if case.find("properties") is not None
    }
    return summary


def passed(returncode, results):
    return (
        returncode == 0
        and results.get("tests", 0) > 0
        and all(results.get(key) == 0 for key in ("failures", "errors", "skipped"))
    )


def recorded_device_matches(results, device):
    """A report must identify the hardware actually used, not just requested indices."""
    names = {
        values["opencl_device"]
        for values in results.get("properties", {}).values()
        if "opencl_device" in values
    }
    return names == {device["name"]}


def source_hashes():
    paths = [
        ROOT / "tests/conftest.py",
        ROOT / "tests/opencl_support.py",
        ROOT / "tests/test_physics.py",
        Path(__file__),
    ]
    paths.extend(
        path
        for path in (ROOT / "pyfwi_acoustic").rglob("*")
        if path.suffix in {".py", ".cl"}
    )
    return {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List OpenCL GPUs and exit")
    parser.add_argument("--platform", type=int, help="Test only this platform index")
    parser.add_argument(
        "--device", type=int, help="Test only this device (requires --platform)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "build/gpu-validation",
        help="Report directory (default: build/gpu-validation; replaces prior reports)",
    )
    args = parser.parse_args(argv)
    if args.device is not None and args.platform is None:
        parser.error("--device requires --platform")
    try:
        cl = importlib.import_module("pyopencl")
    except (ImportError, OSError) as error:
        parser.exit(1, f"Cannot load PyOpenCL: {error}\n")
    try:
        devices = discover_devices(cl)
    except cl.Error as error:
        parser.exit(1, f"Cannot enumerate OpenCL GPUs: {error}\n")
    devices = [
        device
        for device in devices
        if (args.platform is None or device["platform_index"] == args.platform)
        and (args.device is None or device["device_index"] == args.device)
    ]
    if not devices:
        parser.exit(1, "No matching OpenCL GPU. Check the installed driver/runtime.\n")
    for device in devices:
        print(
            f"Platform {device['platform_index']}, device {device['device_index']}: "
            f"{device['name']} ({device['vendor']}; driver {device['driver']})",
            flush=True,
        )
    if args.list:
        return 0
    try:
        for name in ("pytest", "torch"):
            importlib.import_module(name)
    except ImportError as error:
        parser.exit(1, f"GPU validation requires pytest and PyTorch: {error}\n")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = dict(
        started_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.version,
        operating_system=platform.platform(),
        packages={
            name: version(name) for name in ("numpy", "pyopencl", "pytest", "torch")
        },
        source_sha256=source_hashes(),
        selected_device_count=len(devices),
        passed=False,
        status="running",
        devices=[],
    )
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    environment = os.environ.copy()
    # An external '-k' or '-m' must not silently reduce the validation suite.
    environment.pop("PYTEST_ADDOPTS", None)
    # Execute sequentially so two runtimes do not compete for reference CPU/RAM.
    for device in devices:
        index, ordinal = device["platform_index"], device["device_index"]
        stem = f"platform-{index}-device-{ordinal}"
        xml = output / (stem + ".xml")
        log = output / (stem + ".log")
        command = [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "tests/test_physics.py",
            "-q",
            "-p",
            "no:cacheprovider",
            "--opencl-platform",
            str(index),
            "--opencl-device",
            str(ordinal),
            "--junitxml",
            str(xml),
            "-o",
            "junit_family=xunit1",
            "-o",
            "addopts=",
            "-c",
            str(ROOT / "pyproject.toml"),
        ]
        entry = dict(device, command=command, log=str(log), junit=str(xml))
        report["devices"].append(entry)
        # An earlier successful report must not be reused after a failed launch.
        xml.unlink(missing_ok=True)
        log.unlink(missing_ok=True)
        selected_environment = environment.copy()
        selected_environment["PYFWI_TEST_OPENCL_DEVICE"] = json.dumps(
            {
                key: device[key]
                for key in ("platform", "platform_version", "name", "vendor", "driver")
            }
        )
        started = time.monotonic()
        print(f"Testing {device['name']} ...", flush=True)
        try:
            process = subprocess.run(
                command,
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1800,
                env=selected_environment,
            )
            entry["returncode"] = process.returncode
            log.write_text(process.stdout + process.stderr, encoding="utf-8")
            entry["results"] = read_results(xml)
            identity_matches = recorded_device_matches(entry["results"], device)
            entry["passed"] = (
                passed(process.returncode, entry["results"]) and identity_matches
            )
            if not identity_matches:
                entry["error"] = (
                    "Test-reported device does not match the requested GPU."
                )
        except (
            OSError,
            ValueError,
            KeyError,
            ET.ParseError,
            subprocess.TimeoutExpired,
        ) as error:
            entry["passed"] = False
            entry["error"] = str(error)
            if isinstance(error, subprocess.TimeoutExpired):
                captured = (error.stdout or b"") + (error.stderr or b"")
                log.write_bytes(captured)
        entry["seconds"] = round(time.monotonic() - started, 3)
        counts = entry.get("results", {})
        status = "PASS" if entry["passed"] else "FAIL"
        summary = {
            key: counts[key]
            for key in ("tests", "failures", "errors", "skipped")
            if key in counts
        }
        print(
            f"{status}: {device['name']}: {summary or entry.get('error')}", flush=True
        )
        report["passed"] = len(report["devices"]) == len(devices) and all(
            item["passed"] for item in report["devices"]
        )
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        if len(report["devices"]) == len(devices):
            report["status"] = "passed" if report["passed"] else "failed"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Report: {report_path}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
