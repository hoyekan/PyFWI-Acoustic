# -----------------------------------------------
# acquisition module with explicit depth control
# -----------------------------------------------

import numpy as np

from ._numerics import positive_scalar


def acq_parameters(
    ns,
    rec_dis,
    offsetx,
    depth,
    dh,
    sdo,
    acq_type,
    src_depth=None,
    rec_depth=None,
    well_pad=None,
):
    """
    Defines the acquisition geometry based on user demand.

    Parameters
    ----------
    ns : int
        Number of sources
    rec_dis : float
        Distance between receivers
    offsetx : float
        Length of acquisition in x-direction
    depth : float
        Depth of acquisition (for crosswell)
    dh : float
        Spatial sampling rate
    sdo : int
        Spatial differentiation order
    acq_type : int
        0: crosswell, 1: surface, 2: both
    src_depth : float, optional
        Explicit depth for sources in surface seismic (meters).
    rec_depth : float, optional
        Explicit depth for receivers in surface seismic (meters).
    well_pad : float, optional
        Explicit distance from boundaries for crosswell surveys (meters).
    """
    if rec_dis < dh:
        raise ValueError(
            "Receiver distance should be larger than or equal to spatial sampling."
        )

    if acq_type == 0:
        # Crosswell seismic
        src_loc, rec_loc = crosswell(ns, rec_dis, offsetx, depth, dh, sdo, well_pad)
        n_surface_rec = 0
        n_well_rec = rec_loc.shape[0]

    elif acq_type == 1:
        # Surface seismic
        src_loc, rec_loc = surface_seismic(
            ns, rec_dis, offsetx, dh, sdo, src_depth, rec_depth
        )
        n_surface_rec = rec_loc.shape[0]
        n_well_rec = 0

    elif acq_type == 2:
        # Combined (Surface + Crosswell)
        src_loc, rec_loc_surf = surface_seismic(
            ns, rec_dis, offsetx, dh, sdo, src_depth, rec_depth
        )
        n_surface_rec = rec_loc_surf.shape[0]

        _, rec_loc2 = crosswell(ns, rec_dis, offsetx, depth, dh, sdo, well_pad)

        # Left well coordinates
        pad = well_pad if well_pad is not None else (sdo / 2 + 2) * dh

        rec_loc1_x = np.ones((rec_loc2.shape[0], 1), dtype=np.float32) * pad
        rec_loc1_z = rec_loc2[:, 1].reshape(-1, 1).astype(np.float32)

        rec_loc1 = np.hstack((rec_loc1_x, rec_loc1_z)).astype(np.float32)
        rec_loc = np.vstack((rec_loc1, rec_loc_surf, rec_loc2)).astype(np.float32)
        n_well_rec = rec_loc2.shape[0]  # receivers per well side

    else:
        raise ValueError(f"Invalid acquisition type: {acq_type}")

    # return src_loc, rec_loc, n_surface_rec, n_well_rec
    return (
        src_loc.astype(np.float32),
        rec_loc.astype(np.float32),
        int(n_surface_rec),
        int(n_well_rec),
    )


def crosswell(ns, rec_dis, offsetx, depth, dh, sdo, well_pad=None):
    """
    Design crosswell acquisition.
    Sources on left, receivers on right.
    Coordinates are in physical units (meters), without PML shift.
    """
    if ns < 1:
        raise ValueError("ns must be >= 1.")
    if rec_dis <= 0 or dh <= 0:
        raise ValueError("rec_dis and dh must be positive.")
    if offsetx <= 0 or depth <= 0:
        raise ValueError("offsetx and depth must be positive.")

    pad = float(well_pad) if well_pad is not None else float((sdo / 2.0 + 2.0) * dh)

    if pad <= 0:
        raise ValueError("well_pad must be positive.")
    if offsetx <= 2.0 * pad:
        raise ValueError("offsetx is too small relative to padding.")
    if depth <= 2.0 * pad:
        raise ValueError("depth is too small relative to padding.")

    z_min = pad
    z_max = depth - pad

    rec_locZ = np.arange(
        z_min, np.nextafter(z_max, np.inf), rec_dis, dtype=np.float64
    ).astype(np.float32).reshape(-1, 1)
    nr = rec_locZ.shape[0]
    if nr == 0:
        raise ValueError(
            "No crosswell receivers generated. Check rec_dis, depth, and well_pad."
        )

    src_loc = np.empty((ns, 2), dtype=np.float32)
    src_loc[:, 0] = np.float32(pad)
    if ns == 1:
        src_loc[:, 1] = np.float32(0.5 * (z_min + z_max))
    else:
        src_loc[:, 1] = np.linspace(z_min, z_max, ns, dtype=np.float32)

    rec_locX = np.full((nr, 1), np.float32(offsetx - pad), dtype=np.float32)
    rec_loc = np.hstack((rec_locX, rec_locZ)).astype(np.float32)

    return src_loc, rec_loc


def surface_seismic(ns, rec_dis, offsetx, dh, sdo, src_depth=None, rec_depth=None):
    """
    Design surface seismic acquisition.
    Coordinates are in physical units (meters), without PML shift.
    """
    if ns < 1:
        raise ValueError("ns must be >= 1.")
    if rec_dis <= 0 or dh <= 0:
        raise ValueError("rec_dis and dh must be positive.")
    if offsetx <= 0:
        raise ValueError("offsetx must be positive.")

    pad = float((sdo / 2.0 + 2.0) * dh)
    x_min = pad
    x_max = offsetx - pad

    if x_max <= x_min:
        raise ValueError("offsetx is too small relative to the FD/PML padding.")

    s_depth = float(src_depth) if src_depth is not None else pad
    r_depth = float(rec_depth) if rec_depth is not None else pad

    if s_depth < 0 or r_depth < 0:
        raise ValueError("Source/receiver depths must be non-negative.")

    rec_locX = np.arange(
        x_min, np.nextafter(x_max, np.inf), rec_dis, dtype=np.float64
    ).astype(np.float32).reshape(-1, 1)
    nr = rec_locX.shape[0]
    if nr == 0:
        raise ValueError("No surface receivers generated. Check rec_dis and offsetx.")

    src_loc = np.empty((ns, 2), dtype=np.float32)
    src_loc[:, 1] = np.float32(s_depth)
    if ns == 1:
        src_loc[:, 0] = np.float32(0.5 * (x_min + x_max))
    else:
        src_loc[:, 0] = np.linspace(x_min, x_max, ns, dtype=np.float32)

    rec_locZ = np.full((nr, 1), np.float32(r_depth), dtype=np.float32)
    rec_loc = np.hstack((rec_locX, rec_locZ)).astype(np.float32)

    return src_loc, rec_loc


class Source:
    """
    Acoustic Source Wavelet Generator.

    Parameters
    ----------
    src_loc : ndarray
        Physical location of sources [ns, 2].
    dh : float
        Spatial sampling rate.
    dt : float
        Temporal sampling rate.
    src_type : int
        Only 0 (explosive monopole) is supported by the acoustic engine.
    """

    def __init__(self, src_loc, dh, dt, src_type=0):
        # def __init__(self, src_loc, dx, dz, dt, src_type=0):
        self.dh = positive_scalar(dh, "Source dh")
        self.dt = positive_scalar(dt, "Source dt")
        if np.iscomplexobj(src_loc):
            raise ValueError("Source coordinates must be real-valued.")
        src_loc = np.asarray(src_loc, dtype=float)
        if src_loc.ndim != 2 or src_loc.shape[1] != 2 or len(src_loc) == 0:
            raise ValueError("src_loc must be a nonempty (ns, 2) coordinate array.")
        if not np.isfinite(src_loc).all() or np.any(src_loc < 0):
            raise ValueError("Source coordinates must be finite and non-negative.")
        # Grid indices
        # self.i = np.int32(src_loc[:, 0] / self.dh) # X-index (col)
        # self.j = np.int32(src_loc[:, 1] / self.dh) # Z-index (row)

        # Grid indices: round to nearest grid node, do not truncate
        self.i = np.int32(np.rint(src_loc[:, 0] / self.dh))  # X-index (col)
        self.j = np.int32(np.rint(src_loc[:, 1] / self.dh))  # Z-index (row)

        # Grid indices: round to nearest grid node, do not truncate
        # self.i = np.int32(np.rint(src_loc[:, 0] / self.dx))  # X-index (col)
        # self.j = np.int32(np.rint(src_loc[:, 1] / self.dz))  # Z-index (row)

        self.component = np.zeros(5, dtype=np.float32)
        # if src_type == 0:
        #     self.component[2:4] = 1.0
        # elif src_type == 1:
        #     self.component[0] = 1.0
        # elif src_type == 2:
        #     self.component[1] = 1.0
        # else:
        #     raise ValueError('Invalid source type. Use 0 (explosive).')

        if src_type == 0:
            # self.component[2:4] = 1.0  # Or however you map the pressure source
            # self.component[2] = 1.0  # Strictly map to pressure (p) only

            self.component[:] = 0.0
            self.component[2] = 1.0
        else:
            raise ValueError(
                "Pure acoustic modeling only supports explosive (monopole) sources (src_type=0)."
            )

        self.w = np.array([], dtype=np.float32)

    def __call__(self, ind=None):
        """Return source amplitude at time index `ind`."""
        # if ind is not None and ind < self.w.size:
        if ind is not None and 0 <= int(ind) < self.w.size:
            return self.w[int(ind)]
        else:
            return 0.0

    def Ricker(self, fdom, scale_factor=None):
        """Generate Ricker wavelet with optional physical scaling."""
        fdom = positive_scalar(fdom, "fdom")
        if fdom >= 0.5 / self.dt:
            raise ValueError(
                "fdom must be positive and below the source Nyquist frequency."
            )
        if scale_factor is not None:
            scale_factor = positive_scalar(scale_factor, "scale_factor")
        t_max = 1.0 / fdom
        self.t = np.arange(-t_max, t_max + self.dt / 3.0, self.dt, dtype=np.float64)
        arg = (np.pi * fdom * self.t) ** 2

        # self.t = np.arange(0, 2 * t_max + self.dt/3.0, self.dt)
        # arg    = (np.pi * fdom * (self.t - t_max)) ** 2

        self.w = (1.0 - 2.0 * arg) * np.exp(-arg)

        # Scale the wavelet down to prevent float32 overflow in OpenCL.
        # If scale_factor is provided, divide by it. Otherwise, use 1.0 (no scaling).
        if scale_factor is not None:
            self.w = (self.w / scale_factor).astype(np.float32)
        else:
            self.w = self.w.astype(np.float32)

    def delta(self):
        """Generate unit spike (Delta) source."""
        self.w = np.array([1.0], dtype=np.float32)
        self.t = np.array([0.0])


def acquisition_plan(ns, nr, src_loc, rec_loc, acq_type, n_well_rec, dh):
    """
    Generates a guide matrix for data mapping.
    Keeps receiver ordering exactly identical to rec_loc.
    """
    data_guide = np.zeros((6, nr * ns), dtype=np.float32)

    data_guide[0, :] = np.kron(
        np.arange(ns, dtype=np.float32), np.ones(nr, dtype=np.float32)
    )
    data_guide[1, :] = np.kron(src_loc[:, 0], np.ones(nr, dtype=np.float32))
    data_guide[2, :] = np.kron(src_loc[:, 1], np.ones(nr, dtype=np.float32))
    data_guide[3, :] = np.kron(np.ones(ns, dtype=np.float32), rec_loc[:, 0])
    data_guide[4, :] = np.kron(np.ones(ns, dtype=np.float32), rec_loc[:, 1])
    data_guide[5, :] = np.abs(data_guide[1, :] - data_guide[3, :])

    return data_guide


def discretized_acquisition_plan(data_guide, dh, npml=0):
    """
    Convert physical acquisition plan to grid indices, including PML shift.
    """
    data_guide_sampling = np.copy(data_guide)
    data_guide_sampling[1:5, :] = np.rint(data_guide_sampling[1:5, :] / dh)
    data_guide_sampling[1:5, :] += int(npml)
    return data_guide_sampling.astype(np.int32)


def seismic_section(seismo, components=0, shape="2d"):
    """Format the raw seismogram dictionary into 2D/3D arrays."""
    seis_plan = {"0": ["p"], "1": ["p"], "2": ["vx", "vz"], "3": ["p", "vx", "vz"]}

    key = str(components) if str(components) in seis_plan else "0"
    target_keys = seis_plan[key]

    data = {}

    for param in target_keys:
        if param in seismo:
            data[param] = seismo[param]
        # elif 'taux' in seismo and param == 'p':
        #     data['p'] = (seismo['taux'] + seismo['tauz']) / 2.0

    if shape == "2d" and len(data) > 0:
        first_key = list(data.keys())[0]
        if data[first_key].ndim == 3:
            nt, nr, ns = data[first_key].shape
            for par in data:
                data[par] = np.reshape(data[par], (nt, nr * ns), order="F")

    return data
