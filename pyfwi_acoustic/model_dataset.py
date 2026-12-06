import os
import copy
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from matplotlib.path import Path as PolygonPath

# Select the bivariate interpolation backend.
try:
    from scipy.interpolate import RectBivariateSpline

    HAS_RBS = True
except ImportError:
    from scipy import interpolate as intp

    HAS_RBS = False

# Optional dependencies for Marmousi downloading (pip install pyfwi-acoustic[marmousi]).
# NOTE: segyio must be part of this check -- read_segy needs it, and the flag
# gates marmousi(); requests/shutil alone do not guarantee segyio is present.
try:
    import requests
    import shutil
    import segyio  # noqa: F401 -- availability check; used via seismic_io

    HAS_SEGY = True
except ImportError:
    HAS_SEGY = False

from . import rock_physics as rp
from . import seismic_io as io


def _extract_tar(archive, destination):
    """Extract only ordinary files/directories contained inside the cache."""
    import tarfile
    from pathlib import Path

    root = Path(destination).resolve()
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            target = (root / member.name).resolve()
            if (target != root and root not in target.parents) or not (
                member.isfile() or member.isdir()
            ):
                raise ValueError(f"Unsafe archive member: {member.name}")
        # Links/devices were rejected above; this also works on Python 3.8.
        bundle.extractall(root)


# ------------------------------------------------------------
# Circular anomaly models
# ------------------------------------------------------------


class Circular:
    """Circular anomaly benchmarks.

    In these three benchmarks, nonzero ``smoothing`` selects the homogeneous
    starting model. Use ``model_smoother`` explicitly for Gaussian smoothing.
    """

    def __init__(self, name):
        self.name = name

    def louboutin(self, vintage=1, smoothing=0):
        """louboutin Generate perturbation model based on only vp."""
        nx, nz = 100, 100

        vp_back = 2500.0
        rho_back = rp.Density().gardner(vp_back)

        vp_circle = 3000.0
        rho_circle = rp.Density().gardner(vp_circle)

        model = background((nz, nx), {"vp": vp_back, "rho": rho_back})

        if not smoothing:
            model["vp"] = add_circle(model["vp"], vp_circle, r=10, cx=50, cz=50)
            model["rho"] = add_circle(model["rho"], rho_circle, r=10, cx=50, cz=50)

            if vintage == 2:  # Monitor model
                model["vp"][25:30, 30:41] -= 0.2 * model["vp"][25:30, 30:41]

        return model

    def yang(self, vintage=1, smoothing=0):
        """Yang et al., 2018 for Truncated Newton method."""
        nx, nz = 100, 100

        vp_back = 1500.0
        rho_back = 1000.0

        vp_circle = 1600.0
        rho_circle = 1080

        model = background((nz, nx), {"vp": vp_back, "rho": rho_back})
        if not smoothing:
            model["vp"] = add_circle(model["vp"], vp_circle, r=6, cx=32, cz=32)
            model["rho"] = add_circle(model["rho"], rho_circle, r=6, cx=68, cz=68)

            if vintage == 2:
                model["vp"][25:30, 30:41] -= 0.2 * model["vp"][25:30, 30:41]

        return model

    def perturbation_dv(self, vintage=1, smoothing=0):
        """perturbation_dv creates perturbation model in different locations"""
        nx, nz = 100, 100

        vp_back = 2500.0
        rho_back = rp.Density().gardner(vp_back)

        vp_circle = 3000.0
        rho_circle = rp.Density().gardner(vp_circle)

        model = background((nz, nx), {"vp": vp_back, "rho": rho_back})
        if not smoothing:
            model["vp"] = add_circle(model["vp"], vp_circle, r=6, cx=25, cz=25)
            model["rho"] = add_circle(model["rho"], rho_circle, r=6, cx=75, cz=75)

            if vintage == 2:
                raise Exception("Monitor line for this model is not defined yet.")

        return model


# ------------------------------------------------------------
# Layered models (2-layer & 3-layer)
# ------------------------------------------------------------


class Laminar:
    """Class for generating layered geological models"""

    def __init__(self, name):
        self.name = name

    def homogeneous(self, vp=2000.0, nx=100, nz=100, smoothing=0):
        """Creates a single-layer velocity model with uniform properties."""
        properties = {"vp": vp, "rho": rp.Density().gardner(vp)}
        model = background((nz, nx), properties)

        if smoothing:
            model = model_smoother(model, smoothing)

        return model

    def two_layers(
        self,
        vintage=1,
        smoothing=0,
        nx=100,
        nz=100,
        interface_depth=40,
        dip_angle=0,
        properties=None,
    ):
        """Generate a two-layer geological model"""
        if properties is None:
            properties = {
                "layer1": {"vp": 2000.0, "rho": rp.Density().gardner(2000.0)},
                "layer2": {"vp": 3000.0, "rho": rp.Density().gardner(3000.0)},
            }

        # Create background with layer1 properties
        model = background((nz, nx), properties["layer1"])

        # Calculate interface with dip
        x = np.arange(nx)
        dip_rad = np.deg2rad(dip_angle)
        interface = interface_depth + (x - nx // 2) * np.tan(dip_rad)

        # Apply layer2 properties below interface (Vectorized)
        z_grid, x_grid = np.ogrid[:nz, :nx]
        mask_layer2 = z_grid > interface

        for param in ["vp", "rho"]:
            if param in properties["layer2"]:
                model[param][mask_layer2] = properties["layer2"][param]

        # Add time-lapse changes for vintage 2
        if vintage == 2:
            layer2_start = np.floor(interface).astype(int) + 5
            mask = (z_grid >= layer2_start) & (z_grid < layer2_start + 15)

            if "vp" in model:
                model["vp"][mask] *= 0.9

        if smoothing:
            model = model_smoother(model, smoothing)

        return model

    def three_layers(
        self,
        vintage=1,
        smoothing=0,
        nx=100,
        nz=100,
        interface1_depth=30,
        interface2_depth=60,
        dip_angle1=0,
        dip_angle2=0,
        properties=None,
    ):
        """Generate a three-layer geological model."""
        if properties is None:
            properties = {
                "layer1": {"vp": 1500.0, "rho": rp.Density().gardner(1500.0)},
                "layer2": {"vp": 2500.0, "rho": rp.Density().gardner(2500.0)},
                "layer3": {"vp": 3500.0, "rho": rp.Density().gardner(3500.0)},
            }

        # 1. Create Background (Layer 1)
        model = background((nz, nx), properties["layer1"])

        # 2. Calculate Interfaces with dip
        x = np.arange(nx)
        dip1_rad = np.deg2rad(dip_angle1)
        dip2_rad = np.deg2rad(dip_angle2)

        interface1 = interface1_depth + (x - nx // 2) * np.tan(dip1_rad)
        interface2 = interface2_depth + (x - nx // 2) * np.tan(dip2_rad)

        # 3. Apply Layer Properties (Vectorized)
        z_grid, x_grid = np.ogrid[:nz, :nx]
        mask_layer2 = (z_grid > interface1) & (z_grid <= interface2)
        mask_layer3 = z_grid > interface2

        for param in ["vp", "rho"]:
            if param in properties["layer2"]:
                model[param][mask_layer2] = properties["layer2"][param]
            if param in properties["layer3"]:
                model[param][mask_layer3] = properties["layer3"][param]

        # Add time-lapse changes for vintage 2 (Vectorized Gas Chimney)
        if vintage == 2:
            chimney_center_x = nx // 2
            chimney_radius = 8

            mask_chimney = (x_grid - chimney_center_x) ** 2 < chimney_radius**2
            mask_anomaly = mask_layer2 & mask_chimney

            if "vp" in model:
                model["vp"][mask_anomaly] *= 0.7  # 30% reduction
            if "rho" in model:
                model["rho"][mask_anomaly] *= 0.8  # 20% reduction

        # 5. Smoothing
        if smoothing:
            model = model_smoother(model, smoothing)

        return model

    def wedge_model(
        self,
        vintage=1,
        smoothing=0,
        nx=100,
        nz=100,
        wedge_thickness=20,
        properties=None,
    ):
        """Generate a wedge model (pinching layer)"""
        if properties is None:
            properties = {
                "background": {"vp": 2000.0, "rho": rp.Density().gardner(2000.0)},
                "wedge": {"vp": 3000.0, "rho": rp.Density().gardner(3000.0)},
            }

        model = background((nz, nx), properties["background"])
        wedge_top = 30

        for j in range(nx):
            current_thickness = int(wedge_thickness * (j / nx))
            if current_thickness > 0:
                wedge_bottom = wedge_top + current_thickness
                for param in properties["wedge"]:
                    model[param][wedge_top : min(wedge_bottom, nz), j] = properties[
                        "wedge"
                    ][param]

        if vintage == 2:
            fluid_start = nx // 3
            fluid_end = 2 * nx // 3
            for j in range(fluid_start, fluid_end):
                current_thickness = int(wedge_thickness * (j / nx))
                if current_thickness > 5:
                    fluid_depth = wedge_top + current_thickness // 2
                    if fluid_depth < nz:
                        model["vp"][fluid_depth, j] *= 0.75
                        model["rho"][fluid_depth, j] *= 0.85

        if smoothing:
            model = model_smoother(model, smoothing)

        return model


# ------------------------------------------------------------
# Main Model Generator Class
# ------------------------------------------------------------


class ModelGenerator(Circular, Laminar):
    """
    ModelGenerator provides synthetic models for your research.
    """

    def __init__(self, name):
        Circular.__init__(self, name)
        Laminar.__init__(self, name)
        self.name = name
        self.model = None

    def __call__(self, **kwargs):
        if hasattr(self, "model"):
            self.model = None

        if hasattr(self, self.name):
            model = getattr(self, self.name)(**kwargs)
        else:
            raise ValueError(f"Model type '{self.name}' not found.")

        # Enforce Acoustic Physics and float32
        model = acoustic_only(model)
        self.model = copy.deepcopy(model)
        return model

    def show(self, property=["vp", "rho"]):
        """Display model properties"""
        assert isinstance(property, list), "`property` has to be in form of a list."
        n = len(property)

        fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
        if n == 1:
            axes = [axes]

        for idx, prop in enumerate(property):
            if prop in self.model:
                im = axes[idx].imshow(self.model[prop], aspect="auto", cmap="viridis")
                axes[idx].set_title(f"{prop.lower()}")
                axes[idx].set_xlabel("x")
                axes[idx].set_ylabel("z")
                plt.colorbar(im, ax=axes[idx])
            else:
                axes[idx].text(
                    0.5,
                    0.5,
                    f"{prop} not found",
                    ha="center",
                    va="center",
                    transform=axes[idx].transAxes,
                )

        plt.tight_layout()
        plt.show()

    def marmousi(self, vintage=1, smoothing=0, data_dir=None):
        """Download and load the Marmousi-2 model."""
        if not HAS_SEGY:
            raise ImportError("segyio and requests modules are required for Marmousi.")

        path = (
            os.fspath(data_dir)
            if data_dir is not None
            else os.path.join(
                os.path.expanduser("~"), ".cache", "pyfwi_acoustic", "marmousi"
            )
        )
        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)

        files = {"vp": "Marmousi_P.segy", "rho": "Marmousi_rho.segy"}

        # --- 1. Download Logic ---
        if not all(os.path.isfile(os.path.join(path, name)) for name in files.values()):
            print("Downloading Marmousi model (approx 500MB)...")
            models_url = "https://s3.amazonaws.com/open.source.geoscience/open_data/elastic-marmousi/elastic-marmousi-model.tar.gz"
            target_tar = os.path.join(path, "elastic-marmousi-model.tar.gz")

            try:
                with requests.get(models_url, stream=True, timeout=(15, 120)) as r:
                    r.raise_for_status()
                    with open(target_tar, "wb") as f:
                        shutil.copyfileobj(r.raw, f)

                _extract_tar(target_tar, path)
                extract_base = os.path.join(path, "elastic-marmousi-model", "model")

                src_map = {
                    "MODEL_P-WAVE_VELOCITY_1.25m.segy.tar.gz": files["vp"],
                    "MODEL_DENSITY_1.25m.segy.tar.gz": files["rho"],
                }

                for src_gz, dst_name in src_map.items():
                    src_path = os.path.join(extract_base, src_gz)
                    if os.path.exists(src_path):
                        _extract_tar(src_path, path)
                        internal_segy = src_gz.replace(".tar.gz", "")
                        if os.path.exists(os.path.join(path, internal_segy)):
                            os.replace(
                                os.path.join(path, internal_segy),
                                os.path.join(path, dst_name),
                            )

                if os.path.exists(os.path.join(path, "elastic-marmousi-model")):
                    shutil.rmtree(os.path.join(path, "elastic-marmousi-model"))
                if os.path.exists(target_tar):
                    os.remove(target_tar)

            except Exception as e:
                raise RuntimeError(
                    "Marmousi download/extraction failed; no substitute model was generated."
                ) from e

        # --- 2. Load Raw Models ---
        # segyio is guaranteed importable here: HAS_SEGY (module-level guarded
        # import) is checked at the top of this method and raises otherwise.
        model = {}
        for param, filename in files.items():
            filepath = os.path.join(path, filename)
            try:
                # Basic SEGY load
                with segyio.open(filepath, "r", ignore_geometry=True) as f:
                    model[param] = f.trace.raw[:].T.astype(np.float32)
            except Exception as e:
                raise RuntimeError(f"Could not read Marmousi file {filepath}.") from e

        # --- 3. Baseline & Perturbation Logic ---
        baseline_path = os.path.join(path, "baseline_Marmousi.mat")

        if vintage == 1:
            if not os.path.isfile(baseline_path):
                nz, nx = model["vp"].shape
                if nz >= 1100 and nx >= 8500:
                    vp = model["vp"]
                    vp_mod = vp.copy()

                    # Perturbation 1
                    mask = np.zeros(vp.shape, bool)
                    mask[800:1100, 8000:8500] = True
                    vp_mod[mask & (vp == vp[910, 8300])] = vp[870, 8300]

                    # Perturbation 2
                    mask[:] = False
                    mask[800:1000, 2000:2750] = True
                    vp_mod[mask & (vp == vp[860, 2380])] = vp[890, 2352]

                    # Perturbation 3
                    mask[:] = False
                    mask[970:1100, 6820:6990] = True
                    vp_mod[mask & (vp == vp[1020, 6900])] = vp[1085, 6830]

                    model["vp"] = vp_mod
                    io.save_mat(baseline_path, **model)
                else:
                    print(
                        "Model smaller than expected standard Marmousi; skipping perturbations."
                    )
            else:
                loaded_data = io.load_mat(baseline_path)
                if "vp" in loaded_data:
                    model = loaded_data
                elif "baseline_Marmousi" in loaded_data:
                    model = loaded_data["baseline_Marmousi"]

        if smoothing:
            model = model_smoother(model, smoothing)

        model = acoustic_only(model)
        return model


# ------------------------------------------------------------
# Utility Functions
# ------------------------------------------------------------


def acoustic_only(model):
    """Convert model dict to acoustic (vp, rho only)"""
    acoustic = {}
    for key in ["vp", "rho"]:
        if key in model:
            acoustic[key] = model[key].astype(np.float32)
    return acoustic


def add_anomaly(model, anomaly, x, z, dx, dz, height, anomaly_type="circle"):
    """Add an anomaly specified in physical coordinates, clipped to the model.

    ``height`` is the circle diameter or square side length. The ellipse
    has horizontal and vertical semiaxes ``height/2`` and ``height/3``.
    Separate ``dx`` and ``dz`` spacings preserve these physical dimensions.
    """
    x, z, dx, dz, height = map(float, (x, z, dx, dz, height))
    if not np.isfinite([x, z, dx, dz, height]).all() or min(dx, dz, height) <= 0:
        raise ValueError("Coordinates must be finite; spacings and height must be positive.")
    kind = anomaly_type.lower()
    if kind not in {"circle", "rectangle", "ellipse"}:
        raise ValueError("anomaly_type must be circle, rectangle, or ellipse.")
    model_copy = copy.deepcopy(model)
    for param, values in model_copy.items():
        if param not in anomaly:
            continue
        nz, nx = values.shape
        z_grid, x_grid = np.ogrid[:nz, :nx]
        horizontal = x_grid * dx - x
        vertical = z_grid * dz - z
        if kind == "circle":
            mask = horizontal**2 + vertical**2 < (height / 2) ** 2
        elif kind == "rectangle":
            mask = (
                (horizontal >= -height / 2)
                & (horizontal < height / 2)
                & (vertical >= -height / 2)
                & (vertical < height / 2)
            )
        else:
            mask = (horizontal / (height / 2)) ** 2 + (vertical / (height / 3)) ** 2 < 1
        values[mask] = anomaly[param]
    return model_copy


def background(size, params):
    """Generate a homogeneous background model."""
    nz, nx = size
    model = {}
    for param in params:
        model[param] = np.full((nz, nx), params[param], dtype=np.float32)
    return model


def add_layer(model, property_dict, lt, lb, rt=None, rb=None):
    """Adds a layer to the model"""
    first_param = list(model.keys())[0]
    nz, nx = model[first_param].shape

    if rt is None:
        rt = (nx, lt[1])
    if rb is None:
        rb = (nx, lb[1])

    corners = np.asarray([lt, rt, rb, lb], dtype=float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Layer corners must contain finite (x, z) pairs.")
    z, x = np.mgrid[:nz, :nx]
    mask = (
        PolygonPath(corners)
        .contains_points(np.column_stack((x.ravel() + 0.5, z.ravel() + 0.5)))
        .reshape(nz, nx)
    )

    for param in property_dict:
        if param in model:
            model[param][mask] = property_dict[param]

    return model


def add_circle(model, circle_prop, r, cx, cz):
    """Add a circular anomaly to a 2D array."""
    nz, nx = model.shape
    y, x = np.ogrid[:nz, :nx]
    mask = (y - cz) ** 2 + (x - cx) ** 2 < r**2
    model[mask] = circle_prop
    return model


def model_smoother(model, smoothing_value, constant_surface=0, constant_left=0):
    """Apply Gaussian smoothing to the model while protecting boundaries."""
    model0 = {}
    for param in model:
        if isinstance(model[param], np.ndarray):
            smoothed = gaussian_filter(model[param], smoothing_value)

            # Preserve boundary values from the unsmoothed input model.
            if constant_surface > 0:
                smoothed[:constant_surface, :] = model[param][:constant_surface, :]
            if constant_left > 0:
                smoothed[:, :constant_left] = model[param][:, :constant_left]

            model0[param] = smoothed.astype(np.float32)
        else:
            model0[param] = model[param]
    return model0


def model_resizing(model0, bx=None, ex=None, bz=None, ez=None, ssr=(1, 1)):
    """Resizes model dictionary by cutting and interpolation."""
    model = copy.deepcopy(model0)
    first_key = list(model.keys())[0]
    orig_nz, orig_nx = model[first_key].shape

    if bx is None:
        bx = 0
    if ex is None:
        ex = orig_nx
    if bz is None:
        bz = 0
    if ez is None:
        ez = orig_nz

    if not (0 <= bx < ex <= orig_nx and 0 <= bz < ez <= orig_nz):
        raise ValueError(
            "Crop bounds must define a nonempty region inside the original model."
        )
    if len(ssr) != 2 or not np.isfinite(ssr).all() or min(ssr) <= 0:
        raise ValueError("ssr must contain positive finite sampling steps.")
    x = np.arange(ex - bx)
    z = np.arange(ez - bz)

    # Sampling coordinates are nodes, not pixel edges. Upsampling must stay
    # inside their original extent instead of silently clamping extrapolation.
    new_x = np.arange(0, np.nextafter(x[-1], np.inf), ssr[1])
    new_z = np.arange(0, np.nextafter(z[-1], np.inf), ssr[0])

    for param in model:
        data = model[param][bz:ez, bx:ex]

        if HAS_RBS:
            if min(data.shape) < 2:
                raise ValueError(
                    "Interpolation requires at least two points in each direction."
                )
            interpolator = RectBivariateSpline(
                z, x, data, kx=min(3, len(z) - 1), ky=min(3, len(x) - 1)
            )
            data_interp = interpolator(new_z, new_x)
        else:
            interpolator = intp.interp2d(x, z, data, kind="linear")
            data_interp = interpolator(new_x, new_z)

        model[param] = data_interp.astype(np.float32, order="C")

    return model


# ------------------------------------------------------------
# Execution Block
# ------------------------------------------------------------
if __name__ == "__main__":
    # 1. Test Two-Layer Model
    print("Generating Two-Layer Model...")
    gen = ModelGenerator("two_layers")
    model = gen(nx=100, nz=100, interface_depth=50, dip_angle=5)
    gen.show()

    # 2. Test Circular Model
    print("Generating Circular Model...")
    gen.name = "louboutin"
    model_circ = gen()
    gen.show()

    print(f"Model Keys: {model_circ.keys()}")
