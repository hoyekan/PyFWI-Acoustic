"""Shared hardware selection for pytest and the isolated installed-wheel probe."""


class OpenCLUnavailableError(RuntimeError):
    """The runtime cannot enumerate a usable device for this selection."""


def device_identity(runtime, hardware):
    """Use stable identity fields rather than process-local device indices."""
    return dict(
        platform=runtime.name.strip(),
        platform_version=runtime.version.strip(),
        name=hardware.name.strip(),
        vendor=hardware.vendor.strip(),
        driver=hardware.driver_version.strip(),
    )


def _identity_matches(platforms, identity, cl):
    expected = {
        key: identity[key]
        for key in ("platform", "platform_version", "name", "vendor", "driver")
    }
    matches = []
    for platform_index, runtime in enumerate(platforms):
        if (runtime.name.strip(), runtime.version.strip()) != (
            expected["platform"],
            expected["platform_version"],
        ):
            continue
        try:
            devices = runtime.get_devices()
        except cl.Error:
            continue
        for device_index, hardware in enumerate(devices):
            if device_identity(runtime, hardware) == expected:
                matches.append((platform_index, device_index, runtime, hardware))
    if len(matches) != 1:
        raise ValueError(
            "Expected one matching OpenCL device; identity is unavailable or ambiguous."
        )
    return matches[0]


def resolve_opencl_device(platforms, identity, cl):
    """Resolve one requested identity, tolerating unrelated unusable platforms."""
    return _identity_matches(platforms, identity, cl)[:2]


def select_opencl_device(cl, platform=None, device=None, identity=None):
    """Return (platform index, device index, platform, device).

    Automatic selection finds the first platform that can enumerate a device.
    Requested indices or identities never fall back to different hardware.
    Device enumeration is the only operation treated as optional availability;
    context creation, compilation and numerical failures remain test failures.
    """
    try:
        platforms = cl.get_platforms()
    except cl.Error as error:
        raise OpenCLUnavailableError(
            f"Cannot enumerate OpenCL platforms: {error}"
        ) from error
    if identity is not None:
        return _identity_matches(platforms, identity, cl)
    if platform is not None or device is not None:
        platform = 0 if platform is None else platform
        device = 0 if device is None else device
        if not 0 <= platform < len(platforms):
            raise ValueError(f"OpenCL platform index {platform} is unavailable.")
        runtime = platforms[platform]
        try:
            devices = runtime.get_devices()
        except cl.Error as error:
            raise OpenCLUnavailableError(
                f"Cannot enumerate devices on OpenCL platform {platform}: {error}"
            ) from error
        if not 0 <= device < len(devices):
            raise ValueError(
                f"OpenCL device index {device} is unavailable on platform {platform}."
            )
        return platform, device, runtime, devices[device]

    failures = []
    for platform_index, runtime in enumerate(platforms):
        try:
            devices = runtime.get_devices()
        except cl.Error as error:
            failures.append(f"platform {platform_index}: {error}")
            continue
        if devices:
            return platform_index, 0, runtime, devices[0]
    detail = "; ".join(failures) if failures else "no devices were returned"
    raise OpenCLUnavailableError(f"No usable OpenCL device: {detail}.")
