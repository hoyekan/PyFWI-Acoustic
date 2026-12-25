import os
import numpy as np
import pyopencl as cl
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import gaussian_filter

# Custom modules
from . import fwi_tools as tools
from .fwi_tools import expand_model
from . import acquisition as acq
from .processing import prepare_residual
from ._numerics import (
    recording_samples,
    density_sampling,
    face_density,
    face_transpose,
    source_samples,
    STAGGERED_COEFFICIENTS,
    fold_padding,
    internal_time_step,
    positive_scalar,
    validate_model,
    validate_source_sampling,
)


class WavePreparation:
    """
    This class prepares variables, memory buffers, and OpenCl utilities required for
    acoustic wave propagation and adjoint-state modeling using OpenCL.

    This class handles:
    1.  Memory Management: Allocates Host (CPU) and Device (GPU) buffers.
    2.  Geometry Setup: Defines Source and Receiver locations (Surface/Cross-well).
    3.  Physics Setup: Defines Time/Space discretization and PML boundaries.
    4.  OpenCL Context: Compiles kernels and manages the command queue.

    It is designed to support surface, cross-well, and combined acquisition
    geometries and is typically used as the computational backend for
    seismic modeling and inversion workflows.
    """

    def __init__(
        self, inpa, src, rec_loc, model_shape, components=0, n_well_rec=0, chpr=10
    ):
        # --------------------------------------------------
        # 1. Parameter Initialization
        # --------------------------------------------------
        keys = list(inpa.keys())
        if np.iscomplexobj(rec_loc):
            raise ValueError("Receiver coordinates must be real-valued.")
        rec_loc = np.asarray(rec_loc, dtype=np.float64)
        if rec_loc.ndim != 2 or rec_loc.shape[1] != 2 or len(rec_loc) == 0:
            raise ValueError("rec_loc must be a nonempty (nr, 2) coordinate array.")
        self.dh = np.float32(positive_scalar(inpa["dh"], "dh"))
        dt_ext = positive_scalar(inpa["dt"], "dt")
        validate_source_sampling(src, float(self.dh), dt_ext)
        duration = positive_scalar(inpa["t"], "t")
        order = inpa.get("sdo", 8)
        if order not in STAGGERED_COEFFICIENTS:
            raise ValueError("sdo must be 4 or 8.")
        self.max_velocity = positive_scalar(
            inpa.get("max_velocity", 6000.0), "max_velocity"
        )
        safety = positive_scalar(inpa.get("cfl_safety", 0.9), "cfl_safety")
        if safety > 1:
            raise ValueError("cfl_safety must not exceed 1.")
        self.t = duration
        self.dt_ext = dt_ext

        # Number of time steps (internal and external)
        # Number of stored time samples including t=0
        self.nt_ext = recording_samples(inpa["t"], inpa["dt"])
        self.density_sampling = density_sampling(inpa)
        if self.nt_ext < 2:
            raise ValueError("t must be at least one recording interval dt.")

        # Grid Dimensions (Physical) - Without PML
        if len(model_shape) != 2 or any(
            int(n) != n or n < order + 1 for n in model_shape
        ):
            raise ValueError(
                "model_shape must contain two integer dimensions larger than sdo."
            )
        self.nz = np.int32(model_shape[0])
        self.nx = np.int32(model_shape[1])

        # Seismogram configuration and gradient smoothing - Options
        self.seismo_shape = inpa.get("seismogram_shape", "2d")
        if self.seismo_shape not in ("2d", "3d"):
            raise ValueError("seismogram_shape must be 2d or 3d.")
        self.g_smooth = inpa.get("g_smooth", 0)

        # --------------------------------------------------
        # 2. Perfectly Matched Layer (PML) Setup
        # --------------------------------------------------
        self.npml = inpa.get("npml", 0)
        if int(self.npml) != self.npml or self.npml < 0:
            raise ValueError("npml must be a non-negative integer.")
        self.npml = int(self.npml)
        pmlR = inpa.get("pmlR", 1e-5)  # reflection coefficient
        pml_dir = inpa.get("pml_dir", 2)  # PML direction control

        # ---------------------------------------------------------------------
        # Finite Difference Order
        # if input sdo=4 -> self.sdo=2. Kernel uses #if sdo==2. Safe.
        # if input sdo=8 -> self.sdo=4. Kernel uses #else. Safe.
        # ---------------------------------------------------------------------
        self.sdo = np.int32(inpa.get("sdo", 8) // 2)

        # Extended Grid Dimensions (Physical + PML)
        self.tnx = np.int32(self.nx + 2 * self.npml)
        self.tnz = np.int32(self.nz + 2 * self.npml)
        self.dh = np.float32(inpa["dh"])  # Grid spacing

        # --------------------------------------------------
        # 3. Acquisition Geometry
        # --------------------------------------------------
        self.acq_type = int(inpa.get("acq_type", 1))
        self.energy_balancing = bool(inpa.get("energy_balancing", False))

        # Receiver configuration (validate before deriving receiver spacing)
        if np.iscomplexobj(rec_loc):
            raise ValueError("Receiver coordinates must be real-valued.")
        self.rec_loc = np.asarray(rec_loc, dtype=np.float64)
        if (
            self.rec_loc.ndim != 2
            or self.rec_loc.shape[1] != 2
            or len(self.rec_loc) == 0
        ):
            raise ValueError("rec_loc must be a nonempty (nr, 2) coordinate array.")
        if not np.isfinite(self.rec_loc).all():
            raise ValueError("Receiver coordinates must be finite.")
        self.nr = int(self.rec_loc.shape[0])

        # Receiver spacing (physical distance)
        rec_dis = inpa.get("rec_dis", None)
        if rec_dis is None:
            if self.nr > 1:
                rec_dis = float(np.linalg.norm(self.rec_loc[1] - self.rec_loc[0]))
            else:
                rec_dis = float(inpa["dh"])
        rec_dis = float(rec_dis)
        if not np.isfinite(rec_dis) or rec_dis < 0:
            raise ValueError("rec_dis must be finite and non-negative.")

        # Receiver spacing in grid samples
        self.dxr = np.int32(round(rec_dis / float(self.dh)))
        if self.dxr < 1:
            self.dxr = np.int32(1)

        # Source locations shifted by PML for kernels
        self.srcx = np.int32(src.i + self.npml)
        self.srcz = np.int32(src.j + self.npml)
        # src_loc   = np.vstack((self.srcx, self.srcz)).T

        # Physical source coordinates in meters for acquisition bookkeeping
        src_loc_phys = np.vstack((src.i * self.dh, src.j * self.dh)).T.astype(
            np.float32
        )

        self.src = src
        self.ns = np.int32(src.i.size)
        self.n_well_rec = int(n_well_rec)
        self.n_surface_rec = (
            self.nr - 2 * n_well_rec
            if self.acq_type == 2
            else (self.nr if self.acq_type == 1 else 0)
        )

        if int(n_well_rec) != n_well_rec or n_well_rec < 0:
            raise ValueError("n_well_rec must be a non-negative integer.")

        # Setup Receiver Constants for OpenCL (Geometry Specific)
        self._setup_receiver_constants(rec_loc, src)
        rec_grid = np.rint(self.rec_loc / self.dh).astype(np.int32)
        for label, x, z in [
            ("receiver", rec_grid[:, 0], rec_grid[:, 1]),
            ("source", np.asarray(src.i), np.asarray(src.j)),
        ]:
            if (
                np.any(x < 0)
                or np.any(x >= self.nx)
                or np.any(z < 0)
                or np.any(z >= self.nz)
                or np.any(x + self.npml < self.sdo)
                or np.any(z + self.npml < self.sdo)
                or np.any(x + self.npml >= self.tnx - self.sdo)
                or np.any(z + self.npml >= self.tnz - self.sdo)
            ):
                raise ValueError(
                    f"{label.capitalize()} lies outside the active physical grid."
                )
        indices = (rec_grid[:, 1] + self.npml) * self.tnx + rec_grid[:, 0] + self.npml
        self.receiver_indices = np.ascontiguousarray(indices, dtype=np.int32)
        self.unique_receiver_indices, self.receiver_inverse = np.unique(
            indices, return_inverse=True
        )
        self.n_unique_rec = len(self.unique_receiver_indices)

        # Generate PML Damping Profiles
        self.dx_pml, self.dz_pml = tools.pml_construction(
            self.tnz, self.tnx, self.dh, self.dh, self.npml, pmlR, pml_dir
        )
        self.dt, self.dt_scale = internal_time_step(
            self.dt_ext,
            float(self.dh),
            order,
            self.max_velocity,
            safety,
            self.dx_pml,
            self.dz_pml,
        )
        self.nt = (self.nt_ext - 1) * self.dt_scale + 1

        # Acquisition geometry planning
        # data_guide = acq.acquisition_plan(self.ns, self.nr, src_loc, self.rec_loc, self.acq_type, n_well_rec, self.dh)
        data_guide = acq.acquisition_plan(
            self.ns,
            self.nr,
            src_loc_phys,
            self.rec_loc,
            self.acq_type,
            n_well_rec,
            self.dh,
        )

        self.data_guide_sampling = acq.discretized_acquisition_plan(
            data_guide, self.dh, self.npml
        )

        # --------------------------------------------------
        # 4. Checkpointing (For Adjoint Reconstruction)
        # --------------------------------------------------
        if not np.isfinite(chpr) or not 0 <= chpr <= 100:
            raise ValueError("chpr must be between 0 and 100 percent.")
        chp = int(chpr * self.nt / 100) if chpr > 0 else 0
        # if chp < 2:
        #     self.chp = np.array([max(1, self.nt // 2), self.nt - 1], dtype=np.int32)
        # else:
        #     self.chp = np.linspace(0, self.nt - 1, chp, dtype=np.int32)
        # self.nchp = len(self.chp)

        if chpr == 0:
            self.chp = np.array([], dtype=np.int32)
        elif chp < 2:
            self.chp = np.array([0, self.nt - 1], dtype=np.int32)
        else:
            chp_raw = np.linspace(0, self.nt - 1, chp, dtype=np.int32)
            self.chp = np.unique(np.concatenate(([0], chp_raw, [self.nt - 1]))).astype(
                np.int32
            )
        self.nchp = len(self.chp)

        # Host-side Wavefield Storage (Checkpoints
        self.W = {
            "p": np.zeros((self.tnz, self.tnx, self.ns, self.nchp), dtype=np.float32),
            "vx": np.zeros((self.tnz, self.tnx, self.ns, self.nchp), dtype=np.float32),
            "vz": np.zeros((self.tnz, self.tnx, self.ns, self.nchp), dtype=np.float32),
        }

        # Finite-difference operator
        self.D = tools.Fdm(order=self.sdo * 2)

        # Requested output components
        self.components = components
        if components not in (None, 0, 1):
            raise ValueError(
                "The acoustic engine records pressure only (components=0 or 1)."
            )
        # --------------------------------------------------
        # 5. OpenCL Context & Kernels
        # --------------------------------------------------
        self.vp = None
        self.rho = None
        self.kappa = None
        self.invrho = None

        # OpenCL initialization
        self._setup_opencl(keys, inpa)
        self._initialize_opencl_buffers()

    # --------------------------------------------------
    # Small helpers
    # --------------------------------------------------
    def _core_slice(self):
        """Return slice of the physical domain (without PML). Safe when npml == 0."""
        end = None if self.npml == 0 else -self.npml
        return (slice(self.npml, end), slice(self.npml, end))

    def _is_coarse_step(self, t):
        """True when internal step t coincides with an external/data sample."""
        return (t % self.dt_scale) == 0

    def _coarse_index_from_internal(self, t):
        """Map internal step index to external sample index."""
        return t // self.dt_scale

    def _pressure_traces(self, values):
        """Check acquisition axes before grouping each shot's receiver traces."""
        flat_shape = (self.nt_ext, self.nr * int(self.ns))
        if values.shape == flat_shape:
            return values
        gather_shape = (self.nt_ext, self.nr, int(self.ns))
        if values.shape != gather_shape:
            raise ValueError(
                f"Pressure data must have shape {flat_shape} (time, traces) or "
                f"{gather_shape} (time, receivers, shots), got {values.shape}."
            )
        return values.reshape(flat_shape, order="F")

    def _prepare_gather(self, data, scale=1.0):
        """Return scaled pressure data in the internal 2D trace layout."""
        gather = prepare_residual(data, scale)
        gather["p"] = self._pressure_traces(gather["p"])
        return gather

    # -----------------
    # Geometry helpers
    # -----------------

    def _setup_receiver_constants(self, rec_loc, src):
        """Prepare macro metadata; acquisition uses explicit receiver indices."""
        if self.acq_type not in (0, 1, 2):
            raise ValueError("acq_type must be 0, 1, or 2.")
        for name in (
            "rec_top_left_const",
            "rec_top_left_var",
            "rec_top_right_const",
            "rec_top_right_var",
            "rec_surface_const",
            "rec_surface_var",
        ):
            setattr(self, name, np.int32(0))
        self.src_cts = np.int32(src.i[0] if self.acq_type == 0 else src.j[0])

    def _setup_opencl(self, keys, inpa):
        """Compiles OpenCL programs and sets up the command queue."""
        platforms = cl.get_platforms()
        platform = int(inpa.get("platform", 0))
        if not 0 <= platform < len(platforms):
            raise ValueError(f"platform must be in [0, {len(platforms)}).")
        devices = platforms[platform].get_devices()
        device = int(inpa.get("device", 0))
        if not 0 <= device < len(devices):
            raise ValueError(f"device must be in [0, {len(devices)}).")
        self.ctx = cl.Context([devices[device]])
        self.queue = cl.CommandQueue(self.ctx)

        kernel, _, _ = self.kernel_caller()

        print("Compiling OpenCL kernels...")
        try:
            self.prg = cl.Program(self.ctx, kernel).build()
            self.geom_prg = self.prg

        except cl.RuntimeError as e:
            raise RuntimeError(f"OpenCL kernel compilation failed: {e}")

        self.mf = cl.mem_flags

    def _create_kernel_objects(self):
        """Binds Python objects to compiled OpenCL C functions."""
        # --------------------------------------------------
        # Create OpenCL kernel objects from compiled program
        # --------------------------------------------------

        # Initialization kernels
        self.kernel_MakeAllZero = cl.Kernel(self.prg, "MakeAllZero")
        self.kernel_MakeGradZero = cl.Kernel(self.prg, "MakeGradZero")
        self.kernel_MakeGradZero_SO = cl.Kernel(self.prg, "MakeGradZero_SO")

        # Source injection kernel
        self.kernel_injSrc = cl.Kernel(self.geom_prg, "injSrc")
        self.kernel_record = cl.Kernel(self.prg, "record_pressure")
        self.kernel_scatter = cl.Kernel(self.prg, "scatter_pressure")
        self.kernel_grad_source = cl.Kernel(self.prg, "Grad_Source")
        self.kernel_mu_source = cl.Kernel(self.prg, "Inject_Mu_Source")
        self.kernel_tangent_velocity = cl.Kernel(self.prg, "tangent_velocity")
        self.kernel_tangent_pressure = cl.Kernel(self.prg, "tangent_pressure")

        # Forward wavefield update kernels
        self.kernel_update_velx = cl.Kernel(self.prg, "update_velx")
        self.kernel_update_velz = cl.Kernel(self.prg, "update_velz")
        self.kernel_update_pressure = cl.Kernel(self.prg, "update_pressure")

        # Correlation kernels for the exact discrete gradient.
        self.kernel_Grad_M = cl.Kernel(self.prg, "Grad_M")
        self.kernel_Grad_Rho = cl.Kernel(self.prg, "Grad_Rho")

        # --------------------------------------------------
        # Second-order (meta-adjoint / Hessian) kernels
        # --------------------------------------------------
        self.kernel_Inject_Meta_Sources_Mu = cl.Kernel(
            self.prg, "Inject_Meta_Sources_Mu"
        )
        self.kernel_Inject_Eta_Velocity = cl.Kernel(self.prg, "Inject_Eta_Velocity")

        self.kernel_Grad_SecondOrder_A = cl.Kernel(self.prg, "Grad_SecondOrder_A")
        # forward-chain terms of grad Phi re-use Grad_M / Grad_Rho with eta fields

        self.kernel_Adjoint_from_pressure_step = cl.Kernel(
            self.prg, "Adjoint_from_pressure_step"
        )
        self.kernel_Adjoint_from_velocity_step = cl.Kernel(
            self.prg, "Adjoint_from_velocity_step"
        )

        count = sum(isinstance(value, cl.Kernel) for value in vars(self).values())
        print(f"Created {count} kernel objects")

    def _initialize_opencl_buffers(self):
        """Allocates memory on the GPU."""

        # --------------------------------------------------
        # Initialize OpenCL buffers for forward modeling
        # --------------------------------------------------

        # Residual buffer (pressure residuals at receivers)
        # res = np.zeros((np.int32(self.nr)), dtype=np.float32)
        res = np.zeros((self.nr,), dtype=np.float32)
        self.res_p_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=res
        )
        self.rec_indices_b = cl.Buffer(
            self.ctx,
            self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
            hostbuf=self.receiver_indices,
        )
        self.unique_rec_indices_b = cl.Buffer(
            self.ctx,
            self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
            hostbuf=np.asarray(self.unique_receiver_indices, dtype=np.int32),
        )

        # Primary wavefields: pressure and velocities
        v = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        self.p_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.vx_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.vz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )

        # Device-side seismogram buffer
        seismogram_id = np.zeros((self.nt_ext, self.nr), dtype=np.float32)
        self.seismogramid_p_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=seismogram_id
        )

        # Cache buffer size for fast clearing
        self._seis_bytes = seismogram_id.nbytes

        # Host-side seismogram storage (per source)
        self.seismogram = {
            "p": np.zeros((self.nt_ext, self.nr, self.ns), dtype=np.float32)
        }

    def _clear_seismogram_device(self):
        # --------------------------------------------------
        # Reset seismogram buffer on the GPU to zero
        # --------------------------------------------------
        cl.enqueue_fill_buffer(
            self.queue, self.seismogramid_p_b, np.float32(0.0), 0, self._seis_bytes
        )

    def adjoint_buffer_preparing(self):
        """Allocates buffers for First-Order Gradient calculation."""
        if hasattr(self, "Gm_b"):
            return

        # --------------------------------------------------
        # Allocate and initialize buffers for adjoint-state
        # gradient computation (first-order)
        # --------------------------------------------------

        # Gradient with respect to compressibility m = 1/kappa
        g_m = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        self.Gm_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_m
        )

        # Gradient with respect to density (rho)
        g_rho = np.zeros_like(self.invrho)
        self.Grho_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_rho
        )

        # Preconditioning buffers for energy balancing
        g_precond = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        self.g_m_precond_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_precond
        )
        self.g_rho_precond_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=g_rho
        )

        # Adjoint wavefields (pressure and particle velocities) -  Lambda
        v = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        self.ap_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.avx_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.avz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )

        # Temporary buffers for the exact discrete adjoint step
        self.ap_tmp_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.qvx_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.qvz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )

    def second_order_buffer_preparing(self):
        """
        Prepare buffers for second-order (Newton/Hessian) calculation.
        These are used to compute Hessian-related quantities (mu and eta fields).
        """

        if hasattr(self, "G_SO_b"):
            return
        # Zero-initialized wavefield buffer
        v = np.zeros((self.tnz, self.tnx), dtype=np.float32)

        # --------------------------------------------------
        # Meta-adjoint lambda field (Mu) - (Forward-like)
        # --------------------------------------------------
        self.mup_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.muvx_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.muvz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )

        # --------------------------------------------------
        # Meta-adjoint state u (Eta) - (Adjoint-like)
        # --------------------------------------------------
        self.etap_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.etavx_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.etavz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )

        # --------------------------------------------------
        # Second-order gradient buffer  - Gradient w.r.t compressibility (m)
        # --------------------------------------------------
        self.G_SO_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )

        # Gradient w.r.t density (momentum contribution only). Continuous
        # meaning: integral( eta_v . dv/dt + mu_v . dlambda_v/dt ); discretely
        # accumulated as Grad_Rho(eta) + dt*rho^-2*(qv . grad mu_p) -- see
        # __backward_second_order / Grad_SecondOrder_A.
        self.Grho_SO_b = cl.Buffer(
            self.ctx,
            self.mf.READ_WRITE | self.mf.COPY_HOST_PTR,
            hostbuf=np.zeros_like(self.invrho),
        )

        self.ap_next_b = cl.Buffer(self.ctx, self.mf.READ_WRITE, size=self.ap_b.size)

        # Scratch for w^t = Sv*mu_v^t - dt*R*G*mu_p^t (lambda-chain m-term of grad Phi)
        self.w_vx_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )
        self.w_vz_b = cl.Buffer(
            self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=v
        )

    def gradient_reading(self, second_order=False):
        """Read gradient accumulators from GPU to CPU, applying preconditioning if necessary."""
        if second_order:
            # Read Compressibility Gradient (m)
            g_so = np.zeros((self.tnz, self.tnx), dtype=np.float32)
            cl.enqueue_copy(self.queue, g_so, self.G_SO_b)

            # Read Density Momentum Gradient
            g_rho_mom = np.zeros_like(self.invrho)
            cl.enqueue_copy(self.queue, g_rho_mom, self.Grho_SO_b)
            if self.density_sampling == "face":
                g_rho_mom = face_transpose(g_rho_mom)

            # Slice PML region
            # s_slice = (slice(self.npml, self.tnz - self.npml), slice(self.npml, self.tnx - self.npml))
            # core = self._core_slice()
            return fold_padding(g_so, self.npml), fold_padding(g_rho_mom, self.npml)

        # --------------------------------------------------
        # First-order gradients (kappa and rho)
        # --------------------------------------------------
        g_m = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        g_rho = np.zeros_like(self.invrho)
        cl.enqueue_copy(self.queue, g_m, self.Gm_b)
        cl.enqueue_copy(self.queue, g_rho, self.Grho_b)
        if self.density_sampling == "face":
            g_rho = face_transpose(g_rho)

        # --------------------------------------------------
        # Read preconditioning buffers (energy balancing)
        # --------------------------------------------------
        if self.energy_balancing:
            g_m_precond = np.zeros((self.tnz, self.tnx), dtype=np.float32)
            g_rho_precond = np.zeros_like(self.invrho)
            cl.enqueue_copy(self.queue, g_m_precond, self.g_m_precond_b)
            cl.enqueue_copy(self.queue, g_rho_precond, self.g_rho_precond_b)
            if self.density_sampling == "face":
                g_rho_precond = face_transpose(g_rho_precond)
        else:
            g_m_precond = np.ones((self.tnz, self.tnx), dtype=np.float32)
            g_rho_precond = np.ones((self.tnz, self.tnx), dtype=np.float32)

        # --------------------------------------------------
        # Convert denominator field into scaling factor
        # --------------------------------------------------
        def denom2factor(precond0):
            # Bypass the preconditioning AND the artificial mute if balancing is off
            if not self.energy_balancing or self.nchp == 0:
                return np.ones((self.nz, self.nx), dtype=np.float32)

            precond = np.copy(precond0)
            factor = np.zeros((self.nz, self.nx), dtype=np.float32)
            denom = np.sqrt(precond) + 1e-12
            sdo = self.sdo

            if self.acq_type == 0:  # Cross-well acquisition
                start_z, end_z = self.npml + sdo, self.tnz - self.npml - sdo
                start_x, end_x = (
                    self.npml + sdo + self.src_cts + 2,
                    self.tnx - self.npml - sdo,
                )
                if end_z > start_z and end_x > start_x:
                    factor[sdo:-sdo, sdo + self.src_cts + 2 : -sdo] = (
                        1.0 / denom[start_z:end_z, start_x:end_x]
                    )
            else:  # Surface acquisition
                start_z, end_z = (
                    self.npml + sdo + self.src_cts + 2,
                    self.tnz - self.npml - sdo,
                )
                start_x, end_x = self.npml + sdo, self.tnx - self.npml - sdo
                if end_z > start_z and end_x > start_x:
                    factor[sdo + self.src_cts + 2 : -sdo, sdo:-sdo] = (
                        1.0 / denom[start_z:end_z, start_x:end_x]
                    )

            # Normalize scaling factor
            max_abs = np.max(np.abs(factor))
            if max_abs > 0:
                factor /= max_abs

            # return factor
            return factor.astype(np.float32)

        # --------------------------------------------------
        # Apply preconditioning and remove PML region
        # --------------------------------------------------
        factor_m = denom2factor(g_m_precond)
        factor_rho = denom2factor(g_rho_precond)

        # core = self._core_slice()
        gm = fold_padding(g_m, self.npml) * factor_m
        grho = fold_padding(g_rho, self.npml) * factor_rho
        return gm, grho

    # def make_seismogram(self, s, t):
    def make_seismogram(self, s):
        """Retrieve seismogram data from GPU for one source"""

        # Allocate host array for seismogram
        # Shape: (extended time steps, number of receivers)
        seismogram_id = np.zeros((self.nt_ext, self.nr), dtype=np.float32)

        # Copy seismogram data from device (GPU) to host (CPU)
        cl.enqueue_copy(self.queue, seismogram_id, self.seismogramid_p_b)

        # Store the seismogram for source index s
        # 'p' typically represents pressure wavefield recordings
        # self.seismogram['p'][:, :, s] = np.copy(seismogram_id)
        self.seismogram["p"][:, :, s] = seismogram_id

    # def make_residual(self, res, s, t):
    def make_residual(self, res, s, it_ext):
        """
        Load one external-time residual trace gather for source s into GPU memory.
        Assumes res['p'] has shape (nt_ext, nr * ns).
        """
        # --------------------------------------------------
        # Prepare residual data for GPU processing
        # --------------------------------------------------

        values = self._pressure_traces(np.asarray(res["p"]))
        if it_ext < 0 or it_ext >= values.shape[0]:
            return

        # Compute start and end indices for source s
        # Residuals are stored sequentially by source
        start_idx = s * self.nr
        end_idx = (s + 1) * self.nr

        # Safety check to prevent out-of-bounds access
        if end_idx > values.shape[1]:
            raise ValueError("Residual index out of bounds")

        # Extract residual pressure data for time step t-1 and source s
        # Ensure C-contiguous float32 array for OpenCL
        # res_src_p = res['p'][np.int32(t - 1), start_idx:end_idx].astype(np.float32, order='C')
        res_src_p = np.zeros(self.n_unique_rec, dtype=np.float32)
        np.add.at(res_src_p, self.receiver_inverse, values[it_ext, start_idx:end_idx])

        # Copy residual data from host to device (GPU)
        cl.enqueue_copy(self.queue, self.res_p_b, res_src_p)

    def pml_preparation(self, v_max):
        # --------------------------------------------------
        # Prepare Perfectly Matched Layer (PML) parameters
        # --------------------------------------------------

        # Scale PML damping profiles by maximum velocity
        vdx_pml = (self.dx_pml * v_max).astype(np.float32)
        vdz_pml = (self.dz_pml * v_max).astype(np.float32)

        # Transfer PML coefficients to GPU memory
        self.vdx_pml_b = cl.Buffer(
            self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=vdx_pml
        )
        self.vdz_pml_b = cl.Buffer(
            self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=vdz_pml
        )

    def kernel_caller(self):
        # --------------------------------------------------
        # Select finite-difference coefficients based on
        # spatial derivative order (sdo)
        # --------------------------------------------------
        if self.sdo == 2:  # 4th-order finite-difference scheme (sdo=4 input)
            c1, c2, c3, c4 = 9.0 / 8.0, -1.0 / 24.0, 0.0, 0.0
        elif self.sdo == 4:  # 8th-order finite-difference scheme (sdo=8 input)
            # Exact 8th-order STAGGERED-grid Taylor coefficients.
            # Consistency: c1 + 3*c2 + 5*c3 + 7*c4 = (1225 - 245 + 49 - 5)/1024 = 1 exactly.
            c1, c2, c3, c4 = (
                1225.0 / 1024.0,
                -245.0 / 3072.0,
                49.0 / 5120.0,
                -5.0 / 7168.0,
            )
        else:
            raise ValueError(f"Unsupported sdo={self.sdo}")

        # --------------------------------------------------
        # OpenCL macro definitions
        # These values are injected into the kernel source
        # at compile time for performance
        # --------------------------------------------------
        macro = f"""
            #define FACE_DENSITY {int(self.density_sampling == "face")}
            #define Nz {int(self.tnz)}              // number of depth grid points
            #define Nx {int(self.tnx)}              // number of horizontal grid points
            #define Ns {int(self.ns)}               // number of sources
            #define Nr {int(self.nr)}               // number of receivers

            #define dt {float(self.dt)}f            // time step
            #define source_dt {float(self.dt_ext)}f // source quadrature interval
            #define dx {float(self.dh)}f            // grid spacing in x-direction
            #define dz {float(self.dh)}f            // grid spacing in z-direction

            #define npml {int(self.npml)}            // PML thickness (absorbing boundary)

            #define n_main_rec {int(self.n_surface_rec)} // number of surface receivers
            #define n_extera_rec {int(self.n_well_rec)}  // number of well/crosswell receivers

            #define sdo {int(self.sdo)}                  // spatial derivative order

            // Finite-difference coefficients
            #define c1 {float(c1)}f
            #define c2 {float(c2)}f
            #define c3 {float(c3)}f
            #define c4 {float(c4)}f

            // --------------------------------------------------
            // Indexing macros (2D grid stored as 1D array)
            // i -> depth index, j -> horizontal index
            // --------------------------------------------------
            #define center (i)*Nx + (j)

            // Vertical neighbors
            #define below (i+1)*Nx + (j)
            #define below2 (i+2)*Nx + (j)
            #define below3 (i+3)*Nx + (j)
            #define below4 (i+4)*Nx + (j)

            #define above (i-1)*Nx + (j)
            #define above2 (i-2)*Nx + (j)
            #define above3 (i-3)*Nx + (j)
            #define above4 (i-4)*Nx + (j)

            // Horizontal neighbors
            #define right (i)*Nx + (j+1)
            #define right2 (i)*Nx + (j+2)
            #define right3 (i)*Nx + (j+3)
            #define right4 (i)*Nx + (j+4)

            #define left (i)*Nx + (j-1)
            #define left2 (i)*Nx + (j-2)
            #define left3 (i)*Nx + (j-3)
            #define left4 (i)*Nx + (j-4)

            // --------------------------------------------------
            // Source and receiver geometry
            // --------------------------------------------------
            #define src_depth {int(self.src_cts)}    // source depth index

            #define rec_top_left_const {int(self.rec_top_left_const)}
            #define rec_top_left_var {int(self.rec_top_left_var)}
            #define rec_top_right_const {int(self.rec_top_right_const)}
            #define rec_top_right_var {int(self.rec_top_right_var)}
            #define rec_surface_const {int(self.rec_surface_const)}
            #define rec_surface_var {int(self.rec_surface_var)}
        """

        # --------------------------------------------------
        # Path to OpenCL kernel source files
        # --------------------------------------------------
        path = os.path.join(os.path.dirname(__file__), "kernel") + os.sep

        # --------------------------------------------------
        # Helper function to read OpenCL source files
        # Handles potential encoding issues
        # --------------------------------------------------
        def read_cl(fname):
            try:
                with open(path + fname, "r", encoding="utf-8") as f:
                    return f.read()
            except UnicodeDecodeError:
                with open(path + fname, "r", encoding="latin-1", errors="ignore") as f:
                    return f.read()

        # --------------------------------------------------
        # Read kernel source files
        # --------------------------------------------------
        fstr = read_cl("acoustic.cl")
        # All three acquisition entries use the same compiled source.
        fstr_cw = fstr_surf = fstr

        # --------------------------------------------------
        # Return kernels with macros prepended
        # --------------------------------------------------
        return macro + fstr, macro + fstr_cw, macro + fstr_surf

    def initial_wavefield_plot(self, model, plot_type="Forward"):
        """
        Initialize wavefield visualization for forward or backward propagation.

        Parameters
        ----------
        model : dict
            Dictionary containing model parameters (e.g., {'vp': ..., 'rho': ...}).
        plot_type : str, optional
            Type of wavefield visualization. Options are:
            - "Forward": single-panel plot with model background
            - "Backward": two-panel plot for adjoint/backward fields
        """
        # Extract first model key for visualization (e.g., vp or rho)
        key = list(model.keys())[0]

        # Placeholder array for wavefield overlay (physical domain only)
        show_purpose = np.zeros((self.tnz - 2 * self.npml, self.tnx - 2 * self.npml))

        if plot_type == "Forward":
            # Single-axis plot for forward modeling
            fig, ax = plt.subplots(1, 1)

            # Plot background model (excluding PML)
            ax.imshow(
                model[key][
                    self.npml : self.tnz - self.npml, self.npml : self.tnx - self.npml
                ],
                cmap="jet",
                vmin=show_purpose.min(),
            )

            # Overlay wavefield placeholder
            ax.imshow(show_purpose, alpha=0.65, cmap="seismic")

        elif plot_type == "Backward":
            # Two-axis plot for backward/adjoint propagation
            fig, ax = plt.subplots(1, 2)

            # Initialize placeholders for both panels
            ax[1].imshow(show_purpose)
            ax[0].imshow(show_purpose)
        else:
            raise ValueError(f"Unknown plot_type: {plot_type}")

    def acoustic_buffers(self, model):
        """
        Prepare acoustic model parameters and transfer them to OpenCL buffers.

        Parameters
        ----------
        model : dict
            Dictionary containing acoustic parameters:
            - 'vp'  : P-wave velocity model
            - 'rho' : Density model

        Raises
        ------
        ValueError
            If required model parameters are missing.
        """
        # Validate required model fields
        if "vp" not in model or "rho" not in model:
            raise ValueError("Model must contain 'vp' and 'rho'")

        # Copy model parameters to internal arrays
        self.vp = model["vp"].copy().astype(np.float32)
        self.rho = model["rho"].copy().astype(np.float32)

        # Compute bulk modulus (kappa = rho * vp^2)
        self.kappa = (self.rho * (self.vp**2)).astype(np.float32)

        # Compute inverse density
        density = (
            face_density(self.rho) if self.density_sampling == "face" else self.rho
        )
        self.invrho = (1.0 / density).astype(np.float32)

        # Transfer acoustic parameters to device memory
        self.invrho_b = cl.Buffer(
            self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=self.invrho
        )
        self.kappa_b = cl.Buffer(
            self.ctx, self.mf.READ_ONLY | self.mf.COPY_HOST_PTR, hostbuf=self.kappa
        )


class WavePropagator(WavePreparation):
    """
    Main engine for acoustic propagation, conventional FWI gradient, and second-order gradient.
    It inherits setup logic from WavePreparation.

    WavePropagator class handles acoustic wave propagation, seismogram generation,
    and gradient computation (first-order and second-order) using OpenCL.
    """

    def __init__(
        self, inpa, src, rec_loc, model_shape, components=0, n_well_rec=0, chpr=0
    ):
        # Initialize base class
        super().__init__(inpa, src, rec_loc, model_shape, components, n_well_rec, chpr)

        # Create OpenCL kernel objects
        self._create_kernel_objects()

        # Flags for live wavefield plotting
        self.forward_show, self.backward_show = False, False

        # ---------------------------------------------------------------------
        # Extend Checkpointing for Second-Order Fields
        # We need to store 'mu' fields to reconstruct them during the backward pass
        # ---------------------------------------------------------------------
        # Meta-adjoint checkpoints are allocated lazily when requested.

    # -------------------------------------------------------------------------
    # CONVENTIONAL FWI FUNCTIONS (Forward & First-Order Gradient)
    # -------------------------------------------------------------------------
    def forward_modeling(self, model0, show=False):
        """
        High-level forward modeling interface.
        Prepares the model (PML expansion), buffers, and runs the simulation.
        Source samples are retained for this run's checkpoint replay and
        derivatives. Source edits take effect on the next forward call.
        Any failed attempt invalidates the derivative state.

        Parameters
        ----------
        model0 : dict
            Acoustic model containing 'vp' and 'rho' (physical dimensions)
        show : bool
            Whether to visualize forward wavefields live

        Returns
        -------
        seismic_section : ndarray
            Seismic data after forward modeling, formatted by acquisition type.
        """
        # Derivatives belong to this forward attempt, including its fixed source.
        # An exception must not leave a previous run marked as usable.
        self._has_forward = False
        self._forward_generation = getattr(self, "_forward_generation", 0) + 1
        self.forward_show = show
        validate_source_sampling(self.src, float(self.dh), self.dt_ext)
        samples = source_samples(self.src, self.nt_ext)
        with np.errstate(over="raise", invalid="raise"):
            self._forward_source = samples.astype(np.float32)
        self._forward_source.setflags(write=False)
        model = validate_model(model0, (self.nz, self.nx), self.max_velocity)

        # 1. Expand model to include PML boundaries
        #    (Original model is usually the physical size, we need to add padding)
        for params in model:
            model[params] = expand_model(model[params], self.tnz, self.tnx, self.npml)

        # 2. Prepare PML damping profiles based on max velocity
        # A fixed bound makes the absorbing operator model-independent and
        # keeps the CFL subdivision fixed throughout an inversion/line search.
        self.pml_preparation(self.max_velocity)

        # 3. Transfer model parameters to GPU buffers
        self.acoustic_buffers(model)

        # 4. Run the propagation engine
        seismo = self.forward_propagator(model)

        # 5. format the output (e.g., removing ghost receivers, reshaping)
        data = {
            key: value.copy()
            for key, value in acq.seismic_section(
                seismo, components=self.components, shape=self.seismo_shape
            ).items()
        }
        self._has_forward = True
        return data

    def forward_propagator(self, model):
        """Run forward propagation for all sources and generate seismograms."""
        coeff = np.int32(+1)

        if self.forward_show:
            self.initial_wavefield_plot(model)

        for s in range(self.ns):
            # Reset buffers
            self.kernel_MakeAllZero(
                self.queue, (self.tnz, self.tnx), None, self.p_b, self.vx_b, self.vz_b
            )
            self._clear_seismogram_device()

            # Propagate
            self.__kernel(s, coeff)

        return self.seismogram

    def born_modeling(self, direction):
        """Apply the exact pressure Jacobian to a ``{'vp', 'rho'}`` direction.

        Uses the most recently modeled medium; checkpoint contents are preserved
        so an adjoint may be applied immediately to the returned data.
        """
        if not getattr(self, "_has_forward", False):
            raise ValueError("Run forward_modeling before applying the Jacobian.")
        core = self._core_slice()
        fields = {}
        for name in ("vp", "rho"):
            if np.iscomplexobj(direction[name]):
                raise ValueError("Tangent directions must be real-valued.")
            value = np.asarray(direction[name], dtype=np.float64)
            if value.shape != (self.nz, self.nx) or not np.isfinite(value).all():
                raise ValueError(
                    "Tangent directions must be finite and match the physical grid."
                )
            fields[name] = value
        delta_kappa = (
            2 * self.rho[core].astype(float) * self.vp[core] * fields["vp"]
            + self.vp[core].astype(float) ** 2 * fields["rho"]
        )
        buffers = []
        for plane, value in enumerate((delta_kappa, fields["rho"])):
            expanded = expand_model(value, self.tnz, self.tnx, self.npml)
            if plane == 1 and self.density_sampling == "face":
                expanded = face_density(expanded)
            buffers.append(
                cl.Buffer(
                    self.ctx,
                    self.mf.READ_ONLY | self.mf.COPY_HOST_PTR,
                    hostbuf=expanded,
                )
            )
        dkappa_b, drho_b = buffers
        zero = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        dp, dvx, dvz = (
            cl.Buffer(
                self.ctx, self.mf.READ_WRITE | self.mf.COPY_HOST_PTR, hostbuf=zero
            )
            for _ in range(3)
        )
        output = np.empty((self.nt_ext, self.nr, self.ns), dtype=np.float32)
        grid = (self.tnz, self.tnx)
        for shot in range(self.ns):
            self._reset_fields(["p"])
            self.kernel_MakeAllZero(self.queue, grid, None, dp, dvx, dvz)
            self._clear_seismogram_device()
            index = np.int32(self.srcz[shot] * self.tnx + self.srcx[shot])
            for step in range(self.nt):
                if self._is_coarse_step(step):
                    sample = step // self.dt_scale
                    self.__injSrc(sample, shot)
                    self.kernel_injSrc(
                        self.queue,
                        (1,),
                        None,
                        dp,
                        dkappa_b,
                        index,
                        self._forward_source[sample],
                    )
                    self._record(dp, sample)
                if step == self.nt - 1:
                    break
                self.kernel_tangent_velocity(
                    self.queue,
                    grid,
                    None,
                    dvx,
                    dvz,
                    dp,
                    self.p_b,
                    self.invrho_b,
                    drho_b,
                    self.vdx_pml_b,
                    self.vdz_pml_b,
                )
                for kernel, velocity in (
                    (self.kernel_update_velx, self.vx_b),
                    (self.kernel_update_velz, self.vz_b),
                ):
                    kernel(
                        self.queue,
                        grid,
                        None,
                        np.int32(1),
                        velocity,
                        self.p_b,
                        self.invrho_b,
                        self.vdx_pml_b,
                        self.vdz_pml_b,
                    )
                self.kernel_tangent_pressure(
                    self.queue,
                    grid,
                    None,
                    dp,
                    dvx,
                    dvz,
                    self.vx_b,
                    self.vz_b,
                    self.kappa_b,
                    dkappa_b,
                    self.vdx_pml_b,
                    self.vdz_pml_b,
                )
                self.kernel_update_pressure(
                    self.queue,
                    grid,
                    None,
                    np.int32(1),
                    self.p_b,
                    self.vx_b,
                    self.vz_b,
                    self.kappa_b,
                    self.vdx_pml_b,
                    self.vdz_pml_b,
                )
            gather = np.empty((self.nt_ext, self.nr), dtype=np.float32)
            cl.enqueue_copy(self.queue, gather, self.seismogramid_p_b)
            output[:, :, shot] = gather
        if self.seismo_shape == "3d":
            return {"p": output}
        return {"p": output.reshape((self.nt_ext, self.nr * self.ns), order="F")}

    # def __injSrc(self, t, s):
    #     """ Inject source at time t for source index s. """
    #     src_kp = np.float32(self.src(t))
    #     self.kernel_injSrc(
    #         self.queue, (self.tnz, self.tnx), None,
    #         self.p_b, self.vx_b, self.vz_b, self.seismogramid_p_b,
    #         np.int32(self.dxr), np.int32(self.srcx[s]), np.int32(self.srcz[s]),
    #         src_kp, np.int32(t))

    def __injSrc(self, t, s):
        """Inject this forward run's retained coarse-time source sample."""
        src_kp = self._forward_source[t]
        self.kernel_injSrc(
            self.queue,
            (1,),
            None,
            self.p_b,
            self.kappa_b,
            np.int32(self.srcz[s] * self.tnx + self.srcx[s]),
            src_kp,
        )

    def _record(self, buffer, it_ext):
        self.kernel_record(
            self.queue,
            (self.nr,),
            None,
            buffer,
            self.seismogramid_p_b,
            self.rec_indices_b,
            np.int32(it_ext),
        )

    def _scatter(self, buffer, res, s, it_ext):
        self.make_residual(res, s, it_ext)
        self.kernel_scatter(
            self.queue,
            (self.n_unique_rec,),
            None,
            buffer,
            self.res_p_b,
            self.unique_rec_indices_b,
        )

    def _source_gradient(self, buffer, accumulator, s, t):
        if self._is_coarse_step(t):
            self.kernel_grad_source(
                self.queue,
                (1,),
                None,
                buffer,
                self.kappa_b,
                accumulator,
                np.int32(self.srcz[s] * self.tnx + self.srcx[s]),
                self._forward_source[t // self.dt_scale],
            )

    def __update_fwd(self, coeff):
        """Update forward wavefields (p, v)."""
        self.kernel_update_velx(
            self.queue,
            (self.tnz, self.tnx),
            None,
            coeff,
            self.vx_b,
            self.p_b,
            self.invrho_b,
            self.vdx_pml_b,
            self.vdz_pml_b,
        )
        self.kernel_update_velz(
            self.queue,
            (self.tnz, self.tnx),
            None,
            coeff,
            self.vz_b,
            self.p_b,
            self.invrho_b,
            self.vdx_pml_b,
            self.vdz_pml_b,
        )
        self.kernel_update_pressure(
            self.queue,
            (self.tnz, self.tnx),
            None,
            coeff,
            self.p_b,
            self.vx_b,
            self.vz_b,
            self.kappa_b,
            self.vdx_pml_b,
            self.vdz_pml_b,
        )

    def __kernel(self, s, coeff=+1):
        """Core forward loop for standard FWI."""
        chpc = 0

        for t in range(self.nt):
            # State currently stored is time index t
            if self.nchp > 0 and chpc < self.nchp and t == self.chp[chpc]:
                self._checkpoint_save(s, chpc, ["p", "vx", "vz"])
                chpc += 1

            if self.forward_show and t % 20 == 0:
                self._plot_wavefield(self.p_b, f"Forward t={t * self.dt:.3f}")

            if self._is_coarse_step(t):
                src_idx = self._coarse_index_from_internal(t)
                self.__injSrc(np.int32(src_idx), s)
                self._record(self.p_b, src_idx)
            if t < self.nt - 1:
                self.__update_fwd(coeff=coeff)

        # self.make_seismogram(s, self.nt_ext - 1)
        self.make_seismogram(s)

    # --------------------------------------------------
    # First-order gradient
    # --------------------------------------------------
    def gradient(self, res, show=False):
        """Computes First-Order Gradient (Adjoint Method)."""
        if not getattr(self, "_has_forward", False) or self.nchp < 2:
            raise ValueError(
                "Run forward_modeling with chpr > 0 before computing gradients."
            )
        self.backward_show = show
        # State-adjoint convention: the transpose kernels propagate lambda = dJ/dp,
        # so the injected source must be dJ/dp = (d_est - d_obs) = -res.
        # Callers pass res = d_obs - d_est (CostFunction convention); negate here.
        res = self._prepare_gather(res, -1.0)
        self.adjoint_buffer_preparing()

        if show:
            self.initial_wavefield_plot({"vp": self.vp}, plot_type="Backward")

        self.__adjoint_modelling_per_source(res)

        # g_m (Compressibility Gradient) and g_rho_mom (Density Momentum Gradient)
        g_m, g_rho_mom = self.gradient_reading()

        # Convert to physical parameters
        # vp_core  = self.vp[self.npml:-self.npml, self.npml:-self.npml]
        # rho_core = self.rho[self.npml:-self.npml, self.npml:-self.npml]

        core = self._core_slice()
        vp_core = self.vp[core]
        rho_core = self.rho[core]

        # Chain Rule: m = 1/(rho * vp^2)
        # Computed in float64: vp^3 overflows float32 when the optimizer
        # probes extreme trial models (matches the second-order path).
        vp64 = vp_core.astype(np.float64)
        rho64 = rho_core.astype(np.float64)

        # Gradient w.r.t VP: dJ/dvp = dJ/dm * dm/dvp,  dm/dvp = -2/(rho*vp^3)
        gvp = g_m.astype(np.float64) * (-2.0 / (rho64 * vp64**3))

        # Gradient w.r.t Rho: dJ/drho = dJ/drho_mom + dJ/dm * dm/drho,
        # dm/drho = -1/(rho^2 * vp^2)
        grho_chain = g_m.astype(np.float64) * (-1.0 / (rho64**2 * vp64**2))
        grho_total = g_rho_mom.astype(np.float64) + grho_chain

        if self.g_smooth > 0:
            gvp = gaussian_filter(gvp, self.g_smooth)
            grho_total = gaussian_filter(grho_total, self.g_smooth)

        return {"vp": gvp, "rho": grho_total}

    def __adjoint_modelling_per_source(self, res):
        """Loop over sources for conventional gradient using interval replay."""
        self.kernel_MakeGradZero(
            self.queue,
            (self.tnz, self.tnx),
            None,
            self.Gm_b,
            self.Grho_b,
            self.g_m_precond_b,
            self.g_rho_precond_b,
        )

        for s in range(self.ns):
            # Clear wavefields
            self._reset_fields(["ap"])
            self.__kernel_gradient_replay(res, s)

    def _replay_interval_first_order(self, s, t0, t1):
        """
        Replay forward fields p,v from checkpoint time t0 to t1 and cache them.
        """
        if t1 < t0:
            raise ValueError("t1 must be >= t0")

        nloc = int(t1 - t0 + 1)
        cache = {
            "p": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
            "vx": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
            "vz": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
        }

        chp_idx = int(np.where(self.chp == t0)[0][0])
        self._checkpoint_load(s, chp_idx, ["p", "vx", "vz"])

        coeff = np.int32(+1)

        for t in range(t0, t1 + 1):
            k = t - t0
            cache["p"][k] = self._copy_device_field_to_host("p")
            cache["vx"][k] = self._copy_device_field_to_host("vx")
            cache["vz"][k] = self._copy_device_field_to_host("vz")

            if t < t1:
                if self._is_coarse_step(t):
                    src_idx = self._coarse_index_from_internal(t)
                    if src_idx < self.nt_ext:
                        self.__injSrc(np.int32(src_idx), s)

                self.__update_fwd(coeff)

        return cache

    def __kernel_gradient_replay(self, res, s):
        """
        Backward loop for conventional gradient using exact replay between checkpoints.
        """
        if self.nchp < 2:
            raise ValueError(
                "Adjoint replay requires checkpoints including 0 and nt-1."
            )

        t_ext = np.int32(self.nt_ext - 1)

        for ichp in range(self.nchp - 2, -1, -1):
            t0 = int(self.chp[ichp])
            t1 = int(self.chp[ichp + 1])
            cache = self._replay_interval_first_order(s, t0, t1)

            t_stop = t0 if ichp == 0 else t0 + 1

            for t in range(t1, t_stop - 1, -1):
                k = t - t0

                self._copy_host_field_to_device("p", cache["p"][k])
                self._copy_host_field_to_device("vx", cache["vx"][k])
                self._copy_host_field_to_device("vz", cache["vz"][k])

                if self._is_coarse_step(t):
                    self.__injSrc(np.int32(t // self.dt_scale), s)

                self.__update_adj(self.ap_b, self.avx_b, self.avz_b)

                # The undamped intermediate qv includes the same-step pressure
                # use of velocity, including contributions in the padded grid.
                self.kernel_Grad_Rho(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.p_b,
                    self.qvx_b,
                    self.qvz_b,
                    self.invrho_b,
                    self.Grho_b,
                    self.g_rho_precond_b,
                )

                # Exact discrete adjoint: lambda^t = A^T lambda^{t+1} + dJ/dp^t,
                # so the residual for sample t is injected AFTER the transpose step
                # (injecting before would apply one extra A^T to the source).
                if self._is_coarse_step(t) and t_ext >= 0:
                    self._scatter(self.ap_b, res, s, t_ext)
                    t_ext -= 1

                # m-correlation AFTER injection: pairs the complete lambda_p^t
                # with div(v^t) (shift-equivalent to the exact sum since v^0 = 0)
                self.kernel_Grad_M(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.vx_b,
                    self.vz_b,
                    self.ap_b,
                    self.p_b,
                    self.kappa_b,
                    self.Gm_b,
                    self.g_m_precond_b,
                )
                self._source_gradient(self.ap_b, self.Gm_b, s, t)

                if self.backward_show and (t % 20 == 0):
                    self._plot_wavefield(self.ap_b, f"Adjoint t={t * self.dt:.3f}")

    # -------------------------------------------------------------------------
    # GRADIENT-NORM OBJECTIVE DERIVATIVES
    # -------------------------------------------------------------------------
    def gradient_second_order(
        self,
        res,
        g_conventional_vp,
        show=False,
        snapshot_time=None,
        include_explicit=True,
        data_hessian=None,
    ):
        """Differentiate Phi = 0.5 * ||grad_m J||^2, where m = 1/(rho*vp^2).

        ``res`` uses the cost utility convention: the negative data derivative.
        ``g_conventional_vp`` must be the raw vp derivative of the same J; it is
        converted back to the compressibility derivative at fixed density.
        ``data_hessian`` applies the data-misfit Hessian to complete receiver
        traces, including filtering and gain. The default is identity (raw L2).

        ``include_explicit=False`` requires zero residuals. For a compressibility
        direction w pass (dm/dvp)*w as ``g_conventional_vp`` since the method
        divides by dm/dvp on both paths. For the full objective use only the
        current raw gradient or its fixed binary free-cell mask. Physical vp/rho
        directions instead require ``born_modeling`` followed by ``gradient``.
        The returned dictionary contains both physical derivatives of Phi.
        """
        self.backward_show = show
        if not getattr(self, "_has_forward", False) or self.nchp < 2:
            raise ValueError(
                "Run forward_modeling with chpr > 0 before computing gradients."
            )
        if self.energy_balancing or self.g_smooth:
            raise ValueError(
                "Second-order derivatives require raw gradients: disable energy_balancing and g_smooth."
            )
        res = self._prepare_gather(res, -1.0)
        if not include_explicit and np.any(res["p"]):
            raise ValueError(
                "include_explicit=False is supported for zero-residual Gauss-Newton actions only."
            )
        if np.iscomplexobj(g_conventional_vp):
            raise ValueError("Gradient weights must be real-valued.")

        self.adjoint_buffer_preparing()
        self.second_order_buffer_preparing()
        for field in ("mup", "muvx", "muvz"):
            if field not in self.W:
                self.W[field] = np.zeros(
                    (self.tnz, self.tnx, self.ns, self.nchp), dtype=np.float32
                )

        core = self._core_slice()
        vp = self.vp[core].astype(np.float64)
        rho = self.rho[core].astype(np.float64)
        dm_dvp = -2.0 / (rho * vp**3)
        g_conventional_vp = np.asarray(g_conventional_vp, dtype=np.float64)
        if (
            g_conventional_vp.shape != (self.nz, self.nx)
            or not np.isfinite(g_conventional_vp).all()
        ):
            raise ValueError(
                "Gradient weight must be finite and match the physical model shape."
            )
        g_m = g_conventional_vp / dm_dvp

        # Normalize the linear wavefield chains to keep float32 intermediates safe.
        scale = np.max(np.abs(g_m)) + 1e-20
        weight = (g_m / scale).astype(np.float32)
        # Edge replication is the transpose of folding extended-grid gradients.
        weight = expand_model(weight, self.tnz, self.tnx, self.npml)
        self.kernel_MakeGradZero_SO(
            self.queue, (self.tnz, self.tnx), None, self.G_SO_b, self.Grho_SO_b
        )
        cl.enqueue_copy(self.queue, self.Gm_b, weight)

        # A data Hessian can couple different receiver times, so gather every
        # mu trace before applying the callback and running the backward chains.
        self._mu_data = np.zeros((self.nt_ext, self.nr, self.ns), dtype=np.float32)
        for shot in range(self.ns):
            self._reset_fields(["p", "ap", "mup", "etap"])
            self.__forward_second_order(shot)
        mu_data = self._mu_data.reshape((self.nt_ext, self.nr * self.ns), order="F")
        eta_data = mu_data if data_hessian is None else data_hessian(mu_data)
        if np.shape(eta_data) != mu_data.shape or not np.isfinite(eta_data).all():
            raise ValueError(
                "data_hessian must return finite traces with the input shape."
            )
        self._eta_receiver_data = prepare_residual(eta_data)
        for shot in range(self.ns):
            self.__backward_second_order(shot, res, snapshot_time=snapshot_time)

        g_m_phi, g_rho_mom = self.gradient_reading(second_order=True)
        g_m_phi = g_m_phi.astype(np.float64) * scale
        g_rho_mom = g_rho_mom.astype(np.float64) * scale
        if include_explicit:
            # d(kappa^2)/dm = -2*kappa^3; this is part of the exact Hessian.
            g_m_phi += -2.0 * (rho * vp**2) * g_m**2
        return {"vp": g_m_phi * dm_dvp, "rho": g_rho_mom - g_m_phi / (rho**2 * vp**2)}

    def _mu_source(self, s, t):
        if self._is_coarse_step(t):
            self.kernel_mu_source(
                self.queue,
                (1,),
                None,
                self.mup_b,
                self.Gm_b,
                self.kappa_b,
                np.int32(self.srcz[s] * self.tnx + self.srcx[s]),
                self._forward_source[t // self.dt_scale],
            )

    def _mu_step(self, coeff):
        """
        One exact-discrete step of the mu chain (adjoint of the lambda chain):

            mu^t = A mu^{t-1} + q_t,    q_t = g * dt * kappa^2 * div(v^t)

        A is the forward operator ((A^T)^T = A), so mu uses the forward update
        kernels; the source is injected AFTER the A step, using the CURRENT
        forward velocity buffers (v^t, i.e. before the state step to t+1).
        """
        self.kernel_update_velx(
            self.queue,
            (self.tnz, self.tnx),
            None,
            coeff,
            self.muvx_b,
            self.mup_b,
            self.invrho_b,
            self.vdx_pml_b,
            self.vdz_pml_b,
        )
        self.kernel_update_velz(
            self.queue,
            (self.tnz, self.tnx),
            None,
            coeff,
            self.muvz_b,
            self.mup_b,
            self.invrho_b,
            self.vdx_pml_b,
            self.vdz_pml_b,
        )
        self.kernel_update_pressure(
            self.queue,
            (self.tnz, self.tnx),
            None,
            coeff,
            self.mup_b,
            self.muvx_b,
            self.muvz_b,
            self.kappa_b,
            self.vdx_pml_b,
            self.vdz_pml_b,
        )

        self.kernel_Inject_Meta_Sources_Mu(
            self.queue,
            (self.tnz, self.tnx),
            None,
            self.mup_b,
            self.vx_b,
            self.vz_b,
            self.Gm_b,
            self.kappa_b,
        )

    def __forward_second_order(self, s):
        """
        Solves p and mu forward in time (0 -> T) and stores sparse checkpoints.
        Per iteration t: mu^{t-1} -> mu^t (A step + source from div v^t), then
        checkpoint (p,v,mu)^t, then state step t -> t+1.
        """
        chpc = 0
        coeff = np.int32(+1)
        self._clear_seismogram_device()

        for t in range(self.nt):
            # mu^t = A mu^{t-1} + g*dt*kappa^2*div(v^t)   (v-buffer still holds v^t)
            self._mu_step(coeff)
            self._mu_source(s, t)

            # Save/checkpoint current state at time index t
            if self.nchp > 0 and chpc < self.nchp and t == self.chp[chpc]:
                self._checkpoint_save(s, chpc, ["p", "vx", "vz", "mup", "muvx", "muvz"])
                chpc += 1

            if self._is_coarse_step(t):
                src_idx = self._coarse_index_from_internal(t)
                self.__injSrc(np.int32(src_idx), s)
                self._record(self.mup_b, src_idx)
            if t < self.nt - 1:
                # Advance forward field to p(t+dt)
                self.__update_fwd(coeff)

        gather = np.empty((self.nt_ext, self.nr), dtype=np.float32)
        cl.enqueue_copy(self.queue, gather, self.seismogramid_p_b)
        self._mu_data[:, :, s] = gather

    def _buffer_from_field_name(self, field_name):
        """Map logical field names to OpenCL buffers without touching uninitialized attributes."""
        if field_name == "p":
            return self.p_b
        elif field_name == "vx":
            return self.vx_b
        elif field_name == "vz":
            return self.vz_b
        elif field_name == "ap":
            return self.ap_b
        elif field_name == "avx":
            return self.avx_b
        elif field_name == "avz":
            return self.avz_b
        elif field_name == "mup":
            if not hasattr(self, "mup_b"):
                raise AttributeError(
                    "Second-order buffer 'mup_b' is not initialized. Call second_order_buffer_preparing() first."
                )
            return self.mup_b
        elif field_name == "muvx":
            if not hasattr(self, "muvx_b"):
                raise AttributeError(
                    "Second-order buffer 'muvx_b' is not initialized. Call second_order_buffer_preparing() first."
                )
            return self.muvx_b
        elif field_name == "muvz":
            if not hasattr(self, "muvz_b"):
                raise AttributeError(
                    "Second-order buffer 'muvz_b' is not initialized. Call second_order_buffer_preparing() first."
                )
            return self.muvz_b
        elif field_name == "etap":
            if not hasattr(self, "etap_b"):
                raise AttributeError(
                    "Second-order buffer 'etap_b' is not initialized. Call second_order_buffer_preparing() first."
                )
            return self.etap_b
        elif field_name == "etavx":
            if not hasattr(self, "etavx_b"):
                raise AttributeError(
                    "Second-order buffer 'etavx_b' is not initialized. Call second_order_buffer_preparing() first."
                )
            return self.etavx_b
        elif field_name == "etavz":
            if not hasattr(self, "etavz_b"):
                raise AttributeError(
                    "Second-order buffer 'etavz_b' is not initialized. Call second_order_buffer_preparing() first."
                )
            return self.etavz_b
        elif field_name == "ap_tmp":
            return self.ap_tmp_b
        elif field_name == "qvx":
            return self.qvx_b
        elif field_name == "qvz":
            return self.qvz_b
        else:
            raise KeyError(f"Unknown field name: {field_name}")

    def _copy_device_field_to_host(self, field_name):
        """Read one device field into a fresh host array."""
        arr = np.empty((self.tnz, self.tnx), dtype=np.float32)
        cl.enqueue_copy(self.queue, arr, self._buffer_from_field_name(field_name))
        return arr

    def _copy_host_field_to_device(self, field_name, arr):
        """Write one host array into the corresponding device field."""
        cl.enqueue_copy(
            self.queue,
            self._buffer_from_field_name(field_name),
            np.ascontiguousarray(arr, dtype=np.float32),
        )

    def _replay_interval_second_order(self, s, t0, t1):
        """
        Replay p, v, mu forward from checkpoint time t0 to t1 and cache all states.

        Returns
        -------
        cache : dict
            cache[field][k] stores the field at physical time index (t0 + k)
            for field in {'p','vx','vz','mup','muvx','muvz'}.
        """
        if t1 < t0:
            raise ValueError("t1 must be >= t0")

        nloc = int(t1 - t0 + 1)

        cache = {
            "p": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
            "vx": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
            "vz": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
            "mup": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
            "muvx": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
            "muvz": np.empty((nloc, self.tnz, self.tnx), dtype=np.float32),
        }

        # Load checkpoint state at the left endpoint t0
        chp_idx = int(np.where(self.chp == t0)[0][0])
        self._checkpoint_load(s, chp_idx, ["p", "vx", "vz", "mup", "muvx", "muvz"])

        coeff = np.int32(+1)

        # Replay exactly the same discrete stepping used in __forward_second_order:
        # the checkpoint at t0 stores (p,v,mu)^{t0}; each cycle advances the state
        # t -> t+1, then advances mu (A step + source from div v^{t+1}).
        for t in range(t0, t1 + 1):
            k = t - t0

            # Store current state at time index t
            cache["p"][k] = self._copy_device_field_to_host("p")
            cache["vx"][k] = self._copy_device_field_to_host("vx")
            cache["vz"][k] = self._copy_device_field_to_host("vz")
            cache["mup"][k] = self._copy_device_field_to_host("mup")
            cache["muvx"][k] = self._copy_device_field_to_host("muvx")
            cache["muvz"][k] = self._copy_device_field_to_host("muvz")

            # Advance to t+1 unless this is the last state in the interval
            if t < t1:
                if self._is_coarse_step(t):
                    src_idx = self._coarse_index_from_internal(t)
                    if src_idx < self.nt_ext:
                        self.__injSrc(np.int32(src_idx), s)

                # Advance p, v to t+1
                self.__update_fwd(coeff)

                # mu^{t+1} = A mu^t + g*dt*kappa^2*div(v^{t+1})
                self._mu_step(coeff)
                self._mu_source(s, t + 1)

        return cache

    def __backward_second_order(self, s, res, snapshot_time=None):
        """Solve lambda and eta backward in time using interval replay for p and mu."""
        if self.nchp < 2:
            raise ValueError(
                "Second-order replay requires checkpoints including 0 and nt-1."
            )

        self._reset_fields(["ap", "etap"])
        t_ext = np.int32(self.nt_ext - 1)
        ap_next_b = self.ap_next_b
        self.snapshots = {}

        for ichp in range(self.nchp - 2, -1, -1):
            t0 = int(self.chp[ichp])
            t1 = int(self.chp[ichp + 1])
            cache = self._replay_interval_second_order(s, t0, t1)

            # Prevent overlapping execution at checkpoint boundaries
            t_stop = t0 if ichp == 0 else t0 + 1

            # for t in range(t1, t0 - 1, -1):
            for t in range(t1, t_stop - 1, -1):
                k = t - t0

                self._copy_host_field_to_device("p", cache["p"][k])
                self._copy_host_field_to_device("vx", cache["vx"][k])
                self._copy_host_field_to_device("vz", cache["vz"][k])
                self._copy_host_field_to_device("mup", cache["mup"][k])
                self._copy_host_field_to_device("muvx", cache["muvx"][k])
                self._copy_host_field_to_device("muvz", cache["muvz"][k])
                if self._is_coarse_step(t):
                    self.__injSrc(np.int32(t // self.dt_scale), s)

                cl.enqueue_copy(self.queue, ap_next_b, self.ap_b)  # Caches lambda^{t+1}

                # lambda^t = A^T lambda^{t+1} + dJ/dp^t. The transpose step also
                # leaves qv^t = lambda_v^{t+1} - dt*D^T(K lambda_p^{t+1}) in
                # qvx_b/qvz_b, needed by Grad_SecondOrder_A below.
                self.__update_adj(self.ap_b, self.avx_b, self.avz_b)

                if self._is_coarse_step(t) and t_ext >= 0:
                    self._scatter(self.ap_b, res, s, t_ext)
                    t_ext -= 1

                # w^t = Sv*mu_v^t - dt*R*G*mu_p^t  (forward velocity update on a
                # copy of mu) -- the lambda-chain m-term pairs it with lambda^{t+1}.
                cl.enqueue_copy(self.queue, self.w_vx_b, self.muvx_b)
                cl.enqueue_copy(self.queue, self.w_vz_b, self.muvz_b)
                self.kernel_update_velx(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    np.int32(1),
                    self.w_vx_b,
                    self.mup_b,
                    self.invrho_b,
                    self.vdx_pml_b,
                    self.vdz_pml_b,
                )
                self.kernel_update_velz(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    np.int32(1),
                    self.w_vz_b,
                    self.mup_b,
                    self.invrho_b,
                    self.vdx_pml_b,
                    self.vdz_pml_b,
                )

                # lambda-chain contributions to grad Phi (must run BEFORE eta's
                # transpose step, which overwrites the qv scratch buffers)
                self.kernel_Grad_SecondOrder_A(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    ap_next_b,
                    self.w_vx_b,
                    self.w_vz_b,
                    self.qvx_b,
                    self.qvz_b,
                    self.mup_b,
                    self.G_SO_b,
                    self.Grho_SO_b,
                    self.kappa_b,
                    self.invrho_b,
                )

                # eta^t = A^T eta^{t+1} + dt*D^T(kappa^2 g lambda_p^t)|_v
                #                       + P^T P mu_p^t|_p (coarse steps only)
                self.__update_adj(self.etap_b, self.etavx_b, self.etavz_b)

                # forward-chain rho-term of grad Phi: pair eta_v right after the
                # transpose step and BEFORE the velocity injection (eta_v^t here
                # equals the complete adjoint of v-at-creation on the core).
                self.kernel_Grad_Rho(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.p_b,
                    self.qvx_b,
                    self.qvz_b,
                    self.invrho_b,
                    self.Grho_SO_b,
                    self.g_rho_precond_b,
                )

                self.kernel_Inject_Eta_Velocity(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.etavx_b,
                    self.etavz_b,
                    self.ap_b,
                    self.Gm_b,
                    self.kappa_b,
                )

                if self._is_coarse_step(t):
                    self._scatter(
                        self.etap_b, self._eta_receiver_data, s, t // self.dt_scale
                    )

                # forward-chain m-term of grad Phi: eta_p^t with div(v^t)
                self.kernel_Grad_M(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.vx_b,
                    self.vz_b,
                    self.etap_b,
                    self.p_b,
                    self.kappa_b,
                    self.G_SO_b,
                    self.g_m_precond_b,
                )
                self._source_gradient(self.etap_b, self.G_SO_b, s, t)

                if snapshot_time is not None and t == snapshot_time:
                    tmp_p = self._copy_device_field_to_host("p")
                    tmp_lam = self._copy_device_field_to_host("ap")
                    tmp_mu = self._copy_device_field_to_host("mup")
                    tmp_eta = self._copy_device_field_to_host("etap")

                    s_slice = self._core_slice()
                    self.snapshots = {
                        "p": tmp_p[s_slice].copy(),
                        "lambda": tmp_lam[s_slice].copy(),
                        "mu": tmp_mu[s_slice].copy(),
                        "eta": tmp_eta[s_slice].copy(),
                    }

                if self.backward_show and (t % 20 == 0):
                    self._plot_wavefield(
                        self.etap_b, f"Backward Eta t={t * self.dt:.3f}"
                    )

    # -------------------------------------------------------------------------
    # UTILITY FUNCTIONS
    # -------------------------------------------------------------------------
    # def __update_adj(self, p_buf, vx_buf, vz_buf):
    #     """ Update adjoint-like fields (lambda, eta). """
    #     self.kernel_Adj_update_pressure(self.queue, (self.tnz, self.tnx), None,
    #         p_buf, vx_buf, vz_buf, self.kappa_b, self.vdx_pml_b, self.vdz_pml_b)
    #     self.kernel_Adj_update_vel(self.queue, (self.tnz, self.tnx), None,
    #         vx_buf, vz_buf, p_buf, self.invrho_b, self.vdx_pml_b, self.vdz_pml_b)

    def __update_adj(self, p_buf, vx_buf, vz_buf):
        """
        Exact discrete adjoint of one forward time step.

        Inputs
        ------
        p_buf, vx_buf, vz_buf
            These contain adjoint variables at time n+1 on entry and are overwritten
            with adjoint variables at time n on exit.
        """
        # Stage 1: transpose of pressure substep
        self.kernel_Adjoint_from_pressure_step(
            self.queue,
            (self.tnz, self.tnx),
            None,
            p_buf,
            vx_buf,
            vz_buf,
            self.ap_tmp_b,
            self.qvx_b,
            self.qvz_b,
            self.kappa_b,
            self.vdx_pml_b,
            self.vdz_pml_b,
        )

        # Stage 2: transpose of velocity substep
        self.kernel_Adjoint_from_velocity_step(
            self.queue,
            (self.tnz, self.tnx),
            None,
            p_buf,
            vx_buf,
            vz_buf,
            self.ap_tmp_b,
            self.qvx_b,
            self.qvz_b,
            self.invrho_b,
            self.vdx_pml_b,
            self.vdz_pml_b,
        )

    def _reset_fields(self, field_list):
        """
        Zero requested field groups.
        Safely evaluates buffers to prevent crashing if second-order
        buffers are uninitialized during first-order operations.
        """
        for f in field_list:
            if f == "p":
                self.kernel_MakeAllZero(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.p_b,
                    self.vx_b,
                    self.vz_b,
                )
            elif f == "ap":
                self.kernel_MakeAllZero(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.ap_b,
                    self.avx_b,
                    self.avz_b,
                )
            elif f == "mup":
                self.kernel_MakeAllZero(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.mup_b,
                    self.muvx_b,
                    self.muvz_b,
                )
            elif f == "etap":
                self.kernel_MakeAllZero(
                    self.queue,
                    (self.tnz, self.tnx),
                    None,
                    self.etap_b,
                    self.etavx_b,
                    self.etavz_b,
                )
            else:
                # Handle single arrays (e.g., 'vx', 'muvx', 'p_only')
                buf_name = (
                    f + "_b" if not f.endswith("_only") else f.replace("_only", "_b")
                )

                # Check if the buffer actually exists before trying to zero it
                if hasattr(self, buf_name):
                    buf = getattr(self, buf_name)
                    zero = np.zeros((self.tnz, self.tnx), dtype=np.float32)
                    cl.enqueue_copy(self.queue, buf, zero)

    def _checkpoint_save(self, s, chpc, fields):
        """
        Save fields to host memory.
        Handle non-contiguous memory slices.
        """
        # Create a temporary contiguous buffer to receive data from the GPU
        # PyOpenCL requires the host destination to be C-contiguous.
        tmp = np.empty((self.tnz, self.tnx), dtype=np.float32)

        for f in fields:
            if f == "p":
                buf = self.p_b
            elif f == "vx":
                buf = self.vx_b
            elif f == "vz":
                buf = self.vz_b
            elif f == "mup":
                buf = self.mup_b
            elif f == "muvx":
                buf = self.muvx_b
            elif f == "muvz":
                buf = self.muvz_b
            else:
                continue

            # 1. Copy from GPU buffer to temporary contiguous host array
            cl.enqueue_copy(self.queue, tmp, buf)

            # 2. Assign the contiguous data to the storage slice
            self.W[f][:, :, s, chpc] = tmp

    def _checkpoint_load(self, s, chpc, fields):
        """Load fields from host memory."""
        for f in fields:
            if f == "p":
                buf = self.p_b
            elif f == "vx":
                buf = self.vx_b
            elif f == "vz":
                buf = self.vz_b
            elif f == "mup":
                buf = self.mup_b
            elif f == "muvx":
                buf = self.muvx_b
            elif f == "muvz":
                buf = self.muvz_b
            else:
                continue
            cl.enqueue_copy(
                self.queue, buf, np.ascontiguousarray(self.W[f][:, :, s, chpc])
            )

    def _plot_wavefield(self, buffer, title):
        """Helper for visualization."""
        tmp = np.zeros((self.tnz, self.tnx), dtype=np.float32)
        cl.enqueue_copy(self.queue, tmp, buffer)
        core = self._core_slice()
        plt.imshow(tmp[core], cmap="seismic")
        plt.title(title)
        plt.pause(0.01)
        plt.clf()

    def plot_physics_banana_doughnut(
        self, g_conventional, g_second_order, save_filename=None, percentile=99
    ):
        """
        Plot four wavefields at the snapshot time, plus the first and second-order sensitivity kernels.

        Parameters
        ----------
        g_conventional : ndarray
            First-order gradient (:math:`\\nabla_m J`)
        g_second_order : ndarray
            Second-order gradient (:math:`\\nabla_m \\Phi`)
        save_filename : str, optional
            If provided, saves figure to disk
        percentile : float
            Percentile for robust amplitude clipping (default=99)
        """

        if not hasattr(self, "snapshots") or not self.snapshots:
            print(
                "No snapshots found. Make sure to pass snapshot_time to gradient_second_order."
            )
            return

        def robust_vmax(data):
            abs_data = np.abs(data).flatten()
            max_val = np.max(abs_data)

            # Safe fallback for truly empty arrays
            if max_val < 1e-25:
                return 1e-10

            # DYNAMIC FILTER: Keep only data that is at least 1-millionth of the max amplitude.
            active_data = abs_data[abs_data > (max_val * 1e-6)]

            if len(active_data) == 0:
                return max_val

            return np.percentile(active_data, percentile)

        # Independent scaling for every field
        vmax_p = robust_vmax(self.snapshots["p"])
        vmax_lambda = robust_vmax(self.snapshots["lambda"])
        vmax_g1 = robust_vmax(g_conventional)

        vmax_mu = robust_vmax(self.snapshots["mu"])
        vmax_eta = robust_vmax(self.snapshots["eta"])
        vmax_g2 = robust_vmax(g_second_order)

        # Create figure
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(
            "Second-Order Adjoint Physics & Sensitivity Kernels",
            fontsize=18,
            fontweight="bold",
        )

        cmap = "RdBu_r"

        # ---------------------------
        # Plotting helper
        # ---------------------------
        def plot_panel(ax, data, vmax, title):
            im = ax.imshow(data, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_title(title, fontsize=12)
            ax.axis("off")

            # Create a divider for the existing axes instance
            divider = make_axes_locatable(ax)

            # Append an axes to the right of the main axes, with 5% width and a little padding
            cax = divider.append_axes("right", size="5%", pad=0.05)

            # Draw the colorbar in the new appended axes
            cbar = ax.figure.colorbar(im, cax=cax)

            # Make colorbar use scientific notation
            from matplotlib import ticker

            cbar.formatter = ticker.ScalarFormatter(useMathText=True)
            cbar.formatter.set_scientific(True)
            cbar.formatter.set_powerlimits((0, 0))
            cbar.update_ticks()  # Apply the formatter

            return im

        # ---------------------------
        # Top Row — First Order Physics
        # ---------------------------
        plot_panel(axes[0, 0], self.snapshots["p"], vmax_p, r"Forward Wavefield ($p$)")

        plot_panel(
            axes[0, 1],
            self.snapshots["lambda"],
            vmax_lambda,
            r"Adjoint Wavefield ($\lambda$)",
        )

        plot_panel(
            axes[0, 2], g_conventional, vmax_g1, r"1st-Order Kernel ($\nabla_m J$)"
        )

        # ---------------------------
        # Bottom Row — Second Order Physics
        # ---------------------------
        plot_panel(
            axes[1, 0], self.snapshots["mu"], vmax_mu, r"Second-Order Forward ($\mu$)"
        )

        plot_panel(
            axes[1, 1],
            self.snapshots["eta"],
            vmax_eta,
            r"Second-Order Adjoint ($\eta$)",
        )

        plot_panel(
            axes[1, 2], g_second_order, vmax_g2, r"2nd-Order Kernel ($\nabla_m \Phi$)"
        )

        # fig.subplots_adjust()
        fig.subplots_adjust(
            left=0.06, right=0.96, bottom=0.06, top=0.92, wspace=0.1, hspace=0.15
        )

        if save_filename:
            plt.savefig(save_filename, dpi=600, bbox_inches="tight")
            print(f"Saved figure as: {save_filename}")

        plt.show()
