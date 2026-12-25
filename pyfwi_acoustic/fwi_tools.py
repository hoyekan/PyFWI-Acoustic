import copy
import numpy as np
import numpy.fft as fft
import matplotlib.pyplot as plt

import scipy.sparse as sp
from scipy.signal import butter, freqz, hilbert

from . import rock_physics as rp


def derivative(nx, nz, dx, dz, order):
    """
    Build sparse first- or second-order derivative operators on a 2D grid
    flattened in C-order: k = z * nx + x.

    Parameters
    ----------
    nx, nz : int
        Number of samples in X and Z.
    dx, dz : float
        Grid spacing in X and Z.
    order : int
        1 for first derivative, 2 for second derivative.

    Returns
    -------
    Dx, Dz : scipy.sparse.csr_matrix
        Sparse derivative operators in X and Z.
    """
    if any(int(n) != n or n < 2 for n in (nx, nz)):
        raise ValueError("nx and nz must be integer dimensions of at least two.")
    if not np.isfinite([dx, dz]).all() or min(dx, dz) <= 0:
        raise ValueError("Grid spacings must be finite and positive.")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")

    if order == 2 and (nx < 3 or nz < 3):
        raise ValueError("Second-order derivative requires nx >= 3 and nz >= 3")

    def lin(z, x):
        return z * nx + x

    rows_x, cols_x, vals_x = [], [], []
    rows_z, cols_z, vals_z = [], [], []

    for z in range(nz):
        for x in range(nx):
            r = lin(z, x)

            if order == 1:
                # ----- Dx -----
                if x == 0:
                    rows_x.extend([r, r])
                    cols_x.extend([lin(z, 0), lin(z, 1)])
                    vals_x.extend([-1.0 / dx, 1.0 / dx])
                elif x == nx - 1:
                    rows_x.extend([r, r])
                    cols_x.extend([lin(z, nx - 2), lin(z, nx - 1)])
                    vals_x.extend([-1.0 / dx, 1.0 / dx])
                else:
                    rows_x.extend([r, r])
                    cols_x.extend([lin(z, x - 1), lin(z, x + 1)])
                    vals_x.extend([-0.5 / dx, 0.5 / dx])

                # ----- Dz -----
                if z == 0:
                    rows_z.extend([r, r])
                    cols_z.extend([lin(0, x), lin(1, x)])
                    vals_z.extend([-1.0 / dz, 1.0 / dz])
                elif z == nz - 1:
                    rows_z.extend([r, r])
                    cols_z.extend([lin(nz - 2, x), lin(nz - 1, x)])
                    vals_z.extend([-1.0 / dz, 1.0 / dz])
                else:
                    rows_z.extend([r, r])
                    cols_z.extend([lin(z - 1, x), lin(z + 1, x)])
                    vals_z.extend([-0.5 / dz, 0.5 / dz])

            else:
                # ----- Dxx -----
                if x == 0:
                    cols = [lin(z, 0), lin(z, 1), lin(z, 2)]
                elif x == nx - 1:
                    cols = [lin(z, nx - 3), lin(z, nx - 2), lin(z, nx - 1)]
                else:
                    cols = [lin(z, x - 1), lin(z, x), lin(z, x + 1)]

                rows_x.extend([r, r, r])
                cols_x.extend(cols)
                vals_x.extend([1.0 / (dx * dx), -2.0 / (dx * dx), 1.0 / (dx * dx)])

                # ----- Dzz -----
                if z == 0:
                    cols = [lin(0, x), lin(1, x), lin(2, x)]
                elif z == nz - 1:
                    cols = [lin(nz - 3, x), lin(nz - 2, x), lin(nz - 1, x)]
                else:
                    cols = [lin(z - 1, x), lin(z, x), lin(z + 1, x)]

                rows_z.extend([r, r, r])
                cols_z.extend(cols)
                vals_z.extend([1.0 / (dz * dz), -2.0 / (dz * dz), 1.0 / (dz * dz)])

    Dx = sp.csr_matrix(
        (np.asarray(vals_x), (np.asarray(rows_x), np.asarray(cols_x))),
        shape=(nz * nx, nz * nx),
    )
    Dz = sp.csr_matrix(
        (np.asarray(vals_z), (np.asarray(rows_z), np.asarray(cols_z))),
        shape=(nz * nx, nz * nx),
    )

    return Dx, Dz


class Regularization:
    """
    Prepares tools for regularizing the FWI problem.

    This class splits the model vector into independent parameter blocks (Vp and Rho).
    This prevents the large magnitudes of Vp from overpowering the small magnitudes of Rho
    by allowing passage of a list of weights (e.g., lambda_weight=[0.1, 0.001]) in the inpa dict.

    independent lambda_weights for each parameter block.

    Parameters
    ----------
    nx : int scalar
        Number of samples in x-direction
    nz : int scalar
        Number of samples in z-direction
    dx : float scalar
        Spatial sampling rate in x-direction
    dz : float scalar
        Spatial sampling rate in z-direction
    """

    # def __init__(self, nx, nz, dx, dz):
    def __init__(self, nx, nz, dx, dz, npml=0):
        self.idx = 1 / dx
        self.idz = 1 / dz
        self.idx2 = 1 / (dx * dx)
        self.idz2 = 1 / (dz * dz)
        self.dx = dx
        self.dz = dz
        self.nx = nx
        self.nz = nz
        self.n_elements = nz * nx
        self.npml = int(npml)

        self.Bx2, self.Bz2 = derivative(nx, nz, dx, dz, 2)
        self.Bx1, self.Bz1 = derivative(nx, nz, dx, dz, 1)  # 1st order for TV/Tikhonov

        self.D2 = self.Bx2.T @ self.Bx2 + self.Bz2.T @ self.Bz2

    def _top_mask_n(self):
        return min(self.npml * self.nx, self.n_elements)

    def _block_weights(self, weight, count):
        values = np.asarray(weight, dtype=float)
        if values.ndim == 0:
            values = np.full(count, float(values))
        if (
            values.shape != (count,)
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError(
                "Regularization weights must be finite, non-negative, and match the blocks."
            )
        return values

    def cost_regularization(
        self,
        x0,
        tv_properties=None,
        tikhonov_properties=None,
        tikhonov0_properties=None,
    ):
        x = np.copy(x0)
        rms = 0.0
        # grad = np.zeros(x.shape)
        grad = np.zeros(x.shape, dtype=np.float64)

        # Each penalty function applies its configured weight internally.
        # so they can be decoupled per-parameter.
        if tv_properties:
            f_tv, g_tv = self.tv(
                x,
                1e-7,
                tv_properties["az"],
                tv_properties["ax"],
                tv_properties["lambda_weight"],
            )
            rms += f_tv
            grad += g_tv

        if tikhonov_properties:
            f_tikh, g_tikh = self.tikhonov(
                x,
                tikhonov_properties["az"],
                tikhonov_properties["ax"],
                tikhonov_properties["lambda_weight"],
            )
            rms += f_tikh
            grad += g_tikh

        if tikhonov0_properties:
            f_tikh0, g_tikh0 = self.tikhonov_0(x, tikhonov0_properties["lambda_weight"])
            rms += f_tikh0
            grad += g_tikh0

        return rms, grad

    def tv(self, x0, eps, alpha_z, alpha_x, lambda_weight):
        """
        Smooth isotropic TV:
            sum sqrt((alpha_x * Dx m)^2 + (alpha_z * Dz m)^2 + eps^2)
        """
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("TV epsilon must be finite and positive.")
        x = np.asarray(x0, dtype=np.float64).reshape(-1).copy()
        ln = self.n_elements

        if x.size % ln != 0:
            raise ValueError("Input vector length is not a multiple of n_elements.")

        n = x.size // ln

        lambda_weight = self._block_weights(lambda_weight, n)
        if not all(np.isfinite(v) and v >= 0 for v in (alpha_x, alpha_z)):
            raise ValueError(
                "Spatial regularization scales must be finite and non-negative."
            )

        total_rms = 0.0
        total_grad = np.zeros_like(x, dtype=np.float64)

        mask = np.ones(ln, dtype=np.float64)
        top_n = self._top_mask_n()
        if top_n > 0:
            mask[:top_n] = 0.0

        for i in range(n):
            lam = float(lambda_weight[i])
            if lam == 0.0:
                continue

            m = x[i * ln : (i + 1) * ln]

            mx = np.asarray(self.Bx1 @ m).reshape(-1) * mask
            mz = np.asarray(self.Bz1 @ m).reshape(-1) * mask

            axmx = alpha_x * mx
            azmz = alpha_z * mz

            denom = np.sqrt(axmx * axmx + azmz * azmz + eps * eps)
            rms_block = float(np.sum(denom))

            wx = (alpha_x * axmx) / denom
            wz = (alpha_z * azmz) / denom

            grad_block = np.asarray(self.Bx1.T @ wx).reshape(-1) + np.asarray(
                self.Bz1.T @ wz
            ).reshape(-1)

            total_rms += lam * rms_block
            total_grad[i * ln : (i + 1) * ln] = lam * grad_block

        return total_rms, total_grad

    @staticmethod
    def l1(x0, eps=1e-7):
        """
        Differentiable L1 approximation:
            sum_i sqrt(x_i^2 + eps^2)
        """
        x = np.asarray(x0, dtype=np.float64).reshape(-1)
        rms = np.sum(np.sqrt(x * x + eps * eps))
        grad = x / np.sqrt(x * x + eps * eps)
        return float(rms), grad

    @staticmethod
    def l2(x0):
        x = np.copy(x0)
        rms = x.T @ x
        return rms

    def tikhonov(self, x0, alpha_z, alpha_x, lambda_weight):
        """
        First-order Tikhonov:
            ||alpha_x * Dx m||_2^2 + ||alpha_z * Dz m||_2^2
        """
        x = np.asarray(x0, dtype=np.float64).reshape(-1).copy()
        ln = self.n_elements

        if x.size % ln != 0:
            raise ValueError("Input vector length is not a multiple of n_elements.")

        n = x.size // ln

        lambda_weight = self._block_weights(lambda_weight, n)
        if not all(np.isfinite(v) and v >= 0 for v in (alpha_x, alpha_z)):
            raise ValueError(
                "Spatial regularization scales must be finite and non-negative."
            )

        total_rms = 0.0
        total_grad = np.zeros_like(x, dtype=np.float64)

        mask = np.ones(ln, dtype=np.float64)
        top_n = self._top_mask_n()
        if top_n > 0:
            mask[:top_n] = 0.0

        for i in range(n):
            lam = float(lambda_weight[i])
            if lam == 0.0:
                continue

            m = x[i * ln : (i + 1) * ln]

            mx = np.asarray(self.Bx1 @ m).reshape(-1) * mask
            mz = np.asarray(self.Bz1 @ m).reshape(-1) * mask

            axmx = alpha_x * mx
            azmz = alpha_z * mz

            rms_block = float(np.dot(axmx, axmx) + np.dot(azmz, azmz))

            grad_block = 2.0 * (
                alpha_x * np.asarray(self.Bx1.T @ axmx).reshape(-1)
                + alpha_z * np.asarray(self.Bz1.T @ azmz).reshape(-1)
            )

            total_rms += lam * rms_block
            total_grad[i * ln : (i + 1) * ln] = lam * grad_block

        return total_rms, total_grad

    def tikhonov_0(self, x0, lambda_weight):
        """
        Zeroth-order Tikhonov:
            ||m||_2^2
        """
        x = np.asarray(x0, dtype=float).reshape(-1)
        ln = self.n_elements
        if x.size == 0 or x.size % ln:
            raise ValueError("Input vector must contain complete parameter blocks.")
        n = len(x) // ln
        lambda_weight = self._block_weights(lambda_weight, n)

        total_rms = 0.0
        total_grad = np.zeros_like(x, dtype=np.float64)

        for i in range(n):
            lam = lambda_weight[i]
            if lam == 0:
                continue

            m = x[i * ln : (i + 1) * ln]
            rms_block = float(np.dot(m, m))
            grad_block = 2.0 * m

            total_rms += lam * rms_block
            total_grad[i * ln : (i + 1) * ln] = lam * grad_block

        return total_rms, total_grad

    def parameter_relation(self, m0, models, k0, kend, freq):
        """
        parameter_relation considers regularization for the
        relation between parameters.

        Parameters
        ----------
        m0 : ndarray
            Vector of parameters
        models : dict
            A dictionary containing couple of dictionaries which includes a numpy
            polyfit model and regularization parameter.
        k0 : int
            Index of the first parameter in m0
        kend : int
            Index of the last parameter in m0


        Returns
        -------
        rms : float
            rms of regularization
        grad: ndarray
            Vector of gradient of the regularization

        Both predictor and dependent blocks receive the exact chain rule.
        """
        rms = 0.0
        grad = np.zeros(m0.shape, dtype=np.float64)

        for param in models:
            if not param.isdigit() or len(param) != 2:
                continue

            par_int = np.int32(list(param))
            model = models[param]["model"]
            lam = float(self._block_weights(models[param]["lam"], 1)[0])
            desired_freq = models[param]["freqs"]

            if freq not in np.array(desired_freq).reshape(-1):
                continue

            if np.any(par_int < 1) or np.any(par_int * self.n_elements > len(m0)):
                raise ValueError("Parameter relation refers to a nonexistent block.")
            pre21 = model(
                m0[(par_int[0] - 1) * self.n_elements : par_int[0] * self.n_elements]
            )
            dm21 = (
                m0[(par_int[1] - 1) * self.n_elements : par_int[1] * self.n_elements]
                - pre21
            )

            rms += 0.5 * lam * np.dot(dm21.T, dm21)
            dependent = slice(
                (par_int[1] - 1) * self.n_elements, par_int[1] * self.n_elements
            )
            predictor = slice(
                (par_int[0] - 1) * self.n_elements, par_int[0] * self.n_elements
            )
            grad[dependent] += lam * dm21
            if hasattr(model, "deriv"):
                derivative_model = model.deriv()
            else:
                derivative_model = models[param].get("derivative")
                if derivative_model is None:
                    raise ValueError(
                        "Parameter relations require a polynomial or an explicit derivative callable."
                    )
            grad[predictor] -= lam * dm21 * derivative_model(m0[predictor])

        return rms, grad

    def priori_regularization(self, m0, regularization_dict, k0, kend, freq):
        """
        Prior-model regularization on parameter blocks [k0, kend).
        Returns a gradient only for the active local block range.

        priori_regularization consider the priori information regularization.


        Parameters
        ----------
        m0 : float
            Vector of parameters
        regularization_dict : dict
            A dictionary containing couple of priori model and regularization hyperparameter
        k0 : int
            Index of the first parameter in m0
        kend : int
            Index of the last parameter in m0

        Returns
        -------
        rms : float
            rms of regularization
        grad: ndarray
            Vector of gradient of the regularization

        References
        ----------
        Asnaashari et al., 2013, Regularized seismic full waveform inversion with prior model information,
        Geophysics, 78(2), R25-R36, eq. 5.

        """
        ln = self.n_elements

        if regularization_dict is None:
            return 0.0, np.zeros((kend - k0) * ln, dtype=np.float64)

        full_m0 = np.asarray(m0, dtype=np.float64).reshape(-1)
        if full_m0.size % ln != 0:
            raise ValueError("Input vector length is not a multiple of n_elements.")
        if full_m0.size < kend * ln:
            raise ValueError("m0 is too short for the requested parameter range.")

        desired_freq = regularization_dict["freqs"]
        if freq not in np.array(desired_freq).reshape(-1):
            return 0.0, np.zeros((kend - k0) * ln, dtype=np.float64)

        total_blocks = full_m0.size // ln
        active_blocks = kend - k0
        mp_dict = regularization_dict["mp"]
        mp_keys = [key for key in ("vp", "rho") if key in mp_dict]
        if len(mp_keys) != len(mp_dict):
            mp_keys = list(mp_dict)

        raw_lam = np.asarray(regularization_dict["lam"], dtype=float)
        if raw_lam.ndim == 0 or raw_lam.shape == (total_blocks,):
            full_lam = self._block_weights(raw_lam, total_blocks)
            eval_blocks = range(min(total_blocks, len(mp_keys)))
            if len(mp_keys) < kend and any(
                full_lam[i] != 0 for i in range(len(mp_keys), total_blocks)
            ):
                raise ValueError(
                    "regularization_dict['mp'] does not contain enough parameter blocks."
                )
        elif raw_lam.shape == (len(mp_keys),) and len(mp_keys) >= kend:
            full_lam = np.zeros(total_blocks, dtype=float)
            full_lam[: len(mp_keys)] = self._block_weights(raw_lam, len(mp_keys))
            eval_blocks = range(len(mp_keys))
        elif raw_lam.shape == (active_blocks,):
            if len(mp_keys) < kend:
                raise ValueError(
                    "regularization_dict['mp'] does not contain enough parameter blocks."
                )
            full_lam = np.zeros(total_blocks, dtype=float)
            full_lam[k0:kend] = self._block_weights(raw_lam, active_blocks)
            eval_blocks = range(k0, kend)
        else:
            # Delegate invalid shapes or negative/non-finite weights to _block_weights.
            self._block_weights(raw_lam, total_blocks)

        rms = 0.0
        full_grad = np.zeros(total_blocks * ln, dtype=np.float64)

        for global_i in eval_blocks:
            weight = float(full_lam[global_i])
            if weight == 0.0:
                continue
            block_mp = np.asarray(mp_dict[mp_keys[global_i]], dtype=np.float64).reshape(
                -1
            )
            if block_mp.size != ln:
                raise ValueError(f"Prior block '{mp_keys[global_i]}' has wrong size.")

            block_m0 = full_m0[global_i * ln : (global_i + 1) * ln]
            var_mp = float(np.var(block_mp))
            if var_mp <= 0.0:
                raise ValueError(
                    f"Prior block '{mp_keys[global_i]}' has zero variance."
                )

            w = 1.0 / var_mp
            diff = block_m0 - block_mp

            rms += weight * 0.5 * w * float(np.dot(diff, diff))
            full_grad[global_i * ln : (global_i + 1) * ln] = weight * w * diff

        return rms, full_grad[k0 * ln : kend * ln]


class Fdm(object):
    def __init__(self, order):
        """
        Fdm implements staggered-grid finite-difference first derivatives.

        Coefficients: 4th order from Levander (1988); 8th order are the EXACT
        staggered-grid Taylor coefficients (consistency c1+3c2+5c3+7c4 = 1
        exactly, matching wave_propagation.kernel_caller and the OpenCL
        kernels).

        Args:
            order (int): 4 or 8.
        """
        self._order = order

        if order == 4:
            self._c1 = 9 / 8
            self._c2 = -1 / 24
            self._c3 = 0
            self._c4 = 0

        elif order == 8:
            # Exact 8th-order staggered-grid Taylor coefficients
            # (c1 + 3*c2 + 5*c3 + 7*c4 = 1 exactly; matches wave_propagation.kernel_caller)
            self._c1 = 1225 / 1024
            self._c2 = -245 / 3072
            self._c3 = 49 / 5120
            self._c4 = -5 / 7168

        else:
            raise AssertionError("Order of the derivative has be either 4 or 8!")

        dh_n = {  # Dablain, 1986, Bai et al., 2013
            "4": 4,
            "8": 3,
        }

        self.dh_n = dh_n[str(order)]  # Pick the appropriate n for calculating dh

    @property
    def order(self):
        return self._order

    @order.setter
    def order(self, value):
        if value in [4, 8]:
            self.__init__(value)
        else:
            raise AssertionError("Order of the derivative has be either 4 or 8!")

    @property
    def c1(self):
        return self._c1

    @c1.setter
    def c1(self, value):
        raise AttributeError("Denied! You can't change the derivative's coefficients")

    @property
    def c2(self):
        return self._c2

    @c2.setter
    def c2(self, value):
        raise AttributeError("Denied! You can't change the derivative's coefficients")

    @property
    def c3(self):
        return self._c3

    @c3.setter
    def c3(self, value):
        raise AttributeError("Denied! You can't change the derivative's coefficients")

    @property
    def c4(self):
        return self._c4

    @c4.setter
    def c4(self, value):
        raise AttributeError("Denied! You can't change the derivative's coefficients")

    def dxp(self, x, dx):
        """Forward difference in x-direction."""
        if self.order == 4:
            return self._dxp4(x, dx)
        else:
            return self._dxp8(x, dx)

    def dxm(self, x, dx):
        """Backward difference in x-direction."""
        if self.order == 4:
            return self._dxm4(x, dx)
        else:
            return self._dxm8(x, dx)

    def dzp(self, x, dx):
        """Forward difference in z-direction."""
        if self.order == 4:
            return self._dzp4(x, dx)
        else:
            return self._dzp8(x, dx)

    def dzm(self, x, dx):
        """Backward difference in z-direction."""
        if self.order == 4:
            return self._dzm4(x, dx)
        else:
            return self._dzm8(x, dx)

    def _dxp4(self, x, dx):
        """4th order forward difference in x-direction."""
        y = np.zeros(x.shape)

        y[2:-2, 2:-2] = (
            self._c1 * (x[2:-2, 3:-1] - x[2:-2, 2:-2])
            + self._c2 * (x[2:-2, 4:] - x[2:-2, 1:-3])
        ) / dx
        return y

    def _dxp8(self, x, dx):
        """8th order forward difference in x-direction."""
        y = np.zeros(x.shape)

        y[4:-4, 4:-4] = (
            self._c1 * (x[4:-4, 5:-3] - x[4:-4, 4:-4])
            + self._c2 * (x[4:-4, 6:-2] - x[4:-4, 3:-5])
            + self._c3 * (x[4:-4, 7:-1] - x[4:-4, 2:-6])
            + self._c4 * (x[4:-4, 8:] - x[4:-4, 1:-7])
        ) / dx
        return y

    def _dxm4(self, x, dx):
        """4th order backward difference in x-direction."""
        y = np.zeros((x.shape))

        y[2:-2, 2:-2] = (
            self._c1 * (x[2:-2, 2:-2] - x[2:-2, 1:-3])
            + self._c2 * (x[2:-2, 3:-1] - x[2:-2, :-4])
        ) / dx
        return y

    def _dxm8(self, x, dx):
        """8th order backward difference in x-direction."""
        y = np.zeros((x.shape))

        y[4:-4, 4:-4] = (
            self._c1 * (x[4:-4, 4:-4] - x[4:-4, 3:-5])
            + self._c2 * (x[4:-4, 5:-3] - x[4:-4, 2:-6])
            + self._c3 * (x[4:-4, 6:-2] - x[4:-4, 1:-7])
            + self._c4 * (x[4:-4, 7:-1] - x[4:-4, :-8])
        ) / dx
        return y

    def _dzp4(self, x, dx):
        """4th order forward difference in z-direction."""
        y = np.zeros(x.shape)

        y[2:-2, 2:-2] = (
            self.c1 * (x[3:-1, 2:-2] - x[2:-2, 2:-2])
            + self.c2 * (x[4:, 2:-2] - x[1:-3, 2:-2])
        ) / dx
        return y

    def _dzp8(self, x, dx):
        """8th order forward difference in z-direction."""
        y = np.zeros(x.shape)

        y[4:-4, 4:-4] = (
            self.c1 * (x[5:-3, 4:-4] - x[4:-4, 4:-4])
            + self.c2 * (x[6:-2, 4:-4] - x[3:-5, 4:-4])
            + self.c3 * (x[7:-1, 4:-4] - x[2:-6, 4:-4])
            + self.c4 * (x[8:, 4:-4] - x[1:-7, 4:-4])
        ) / dx
        return y

    def _dzm4(self, x, dx):
        """4th order backward difference in z-direction."""
        y = np.zeros((x.shape))

        y[2:-2, 2:-2] = (
            self.c1 * (x[2:-2, 2:-2] - x[1:-3, 2:-2])
            + self.c2 * (x[3:-1, 2:-2] - x[:-4, 2:-2])
        ) / dx
        return y

    def _dzm8(self, x, dx):
        """8th order backward difference in z-direction."""
        y = np.zeros((x.shape))

        y[4:-4, 4:-4] = (
            self.c1 * (x[4:-4, 4:-4] - x[3:-5, 4:-4])
            + self.c2 * (x[5:-3, 4:-4] - x[2:-6, 4:-4])
            + self.c3 * (x[6:-2, 4:-4] - x[1:-7, 4:-4])
            + self.c4 * (x[7:-1, 4:-4] - x[:-8, 4:-4])
        ) / dx
        return y

    def dot_product_test_derivatives(self):
        x = np.random.rand(100, 100)
        x[:4, :] = x[-4:, :] = x[:, :4] = x[:, -4:] = 0

        y = np.random.rand(100, 100)
        y[:4, :] = y[-4:, :] = y[:, :4] = y[:, -4:] = 0

        error_x = np.sum(x * self.dxp(y, 1)) - np.sum(-self.dxm(x, 1) * y)
        error_z = np.sum(x * self.dzp(y, 1)) - np.sum(-self.dzm(x, 1) * y)

        print("Errors for derivatives are \n {}, {}".format(error_x, error_z))

    def dt_computation(self, vp_max, dx, dz=None):
        """
        ref: Bai et al, 2013
        """
        if dz is None:
            dz = dx

        c_sum = (
            np.abs(self._c1) + np.abs(self._c2) + np.abs(self._c3) + np.abs(self._c4)
        )

        if not np.isfinite([vp_max, dx, dz]).all() or min(vp_max, dx, dz) <= 0:
            raise ValueError("Velocity and grid spacings must be finite and positive.")
        dt = 1 / (vp_max * c_sum * np.sqrt(dx**-2 + dz**-2))

        return dt


def _acoustic_model_preparation(model, med_type):
    model = dict(model)  # avoid in-place surprises

    keys = list(model.keys())
    shape = model[keys[0]].shape

    # model['mu'] = np.zeros(shape, np.float32)
    if "mu" not in model:
        model["mu"] = np.zeros(shape, np.float32)

    if "rho" not in model:
        model["rho"] = np.ones(shape, np.float32)
        print("Density not found. Using constant density.")

    if "lam" in model and "vp" not in model:
        model["vp"] = rp.p_velocity().lam_mu_rho(
            model["lam"], model["mu"], model["rho"]
        )

    return model


def dispersion_stability(vp, sdo, fn, *, half_order=False, cfl_safety=0.9):
    """Estimate grid spacing and a conservative undamped internal time step.

    vp is a positive scalar or array, fn the highest frequency of interest.
    sdo is the full order (4 or 8). Pass half_order=True for half orders
    2 or 4. With either setting, sdo=2 selects order 4. The solver applies the
    density contrast, damping and recording-grid restrictions separately.
    """
    from ._numerics import positive_scalar

    if np.iscomplexobj(vp):
        raise ValueError("Velocity must be real.")
    velocity = np.asarray(vp, dtype=float)
    if not velocity.size or not np.isfinite(velocity).all() or velocity.min() <= 0:
        raise ValueError("Velocity must be finite and positive.")
    fn = positive_scalar(fn, "fn")
    safety = positive_scalar(cfl_safety, "cfl_safety")
    if safety > 1:
        raise ValueError("cfl_safety must not exceed 1.")
    order = 2 * sdo if half_order or sdo == 2 else sdo
    if order not in (4, 8):
        raise ValueError("Specify order 4 or 8, or use half_order=True with 2 or 4.")
    stencil = Fdm(order=int(order))
    dh = float(velocity.min()) / (stencil.dh_n * fn)
    return dh, safety * (1 - 1e-6) * stencil.dt_computation(float(velocity.max()), dh)


def modeling_model(model, med_type):
    # Enforce acoustic preparation
    if str(med_type).lower() == "acoustic" or med_type == 0:
        model = _acoustic_model_preparation(model, med_type)
    return model


class Recorder:
    def __init__(self, nt, rec_loc, ns, dh):
        """
        Initialize Recorder for acoustic wave propagation

        Parameters
        ----------
        nt : int
            Number of time steps
        rec_loc : ndarray
            Receiver locations
        ns : int
            Number of sources
        dh : float
            Spatial sampling
        """
        # self.rec_loc = np.int32(rec_loc/dh)
        # self.nr = rec_loc.shape[0]

        # Round to the nearest grid node, do not truncate
        self.rec_loc = np.int32(np.rint(rec_loc / dh))
        self.nr = rec_loc.shape[0]

        # For acoustic case, we only need pressure
        self.p = np.zeros((nt, ns * self.nr), dtype=np.float32)

        # Initialize other components as empty arrays
        # Allocate these only if needed to avoid memory waste,
        # but initializing them helps prevent AttributeErrors
        self.vx = np.zeros((nt, ns * self.nr), dtype=np.float32)
        self.vz = np.zeros((nt, ns * self.nr), dtype=np.float32)

    def __call__(self, t, s, **kargs):
        for key, value in kargs.items():
            if not hasattr(self, key):
                continue

            if t < 0 or t >= self.p.shape[0]:
                continue

            iz = self.rec_loc[:, 1]
            ix = self.rec_loc[:, 0]

            if (
                np.any(iz < 0)
                or np.any(ix < 0)
                or np.any(iz >= value.shape[0])
                or np.any(ix >= value.shape[1])
            ):
                raise IndexError(
                    f"Receiver index out of bounds for field '{key}'. "
                    f"Field shape={value.shape}, min/max z={iz.min()}/{iz.max()}, min/max x={ix.min()}/{ix.max()}."
                )

            target_idx_start = s * self.nr
            target_idx_end = (s + 1) * self.nr
            getattr(self, key)[t, target_idx_start:target_idx_end] = value[iz, ix]

    def acquire(self):
        # Return primarily pressure for acoustic FWI
        data = {"p": self.p}
        return data


def residual(d_est, d_obs):
    """
    Use the same sign convention as the adjoint source:
        residual = d_obs - d_est
    """
    res = {}
    for key in d_obs:
        if key in d_est:
            res[key] = np.asarray(d_obs[key], dtype=np.float32) - np.asarray(
                d_est[key], dtype=np.float32
            )
    return res


def cost_function(d_est, d_obs):
    total = 0.0
    for key in d_obs:
        if key in d_est:
            diff = np.asarray(d_obs[key], dtype=np.float64) - np.asarray(
                d_est[key], dtype=np.float64
            )
            total += 0.5 * float(np.dot(diff.reshape(-1), diff.reshape(-1)))
    return total


def expand_model(parameter, TNz, TNx, n_pml=10):
    """
    This function make room around the 'parameter' to stick the pml layer.

    Parameters
    ----------
        parameter : float
            Matrix of property that we are going to consider pml around.

        TNz : int
            Number of samples in z-direction (`n_z + 2 * n_pml`).

        TNx : int
            Number of samples in x-direction (`n_x + 2 * n_pml`).

        n_pml : int, optional = 10
            Number of pml layer

    Returns
    --------
        nu : float
            A float32 [TNz, TNx] array with the physical grid at its center
            and edge values replicated into the absorbing padding.

    """

    parameter = np.asarray(parameter)
    if int(n_pml) != n_pml or n_pml < 0:
        raise ValueError("n_pml must be a non-negative integer.")
    if parameter.ndim != 2 or tuple(np.array(parameter.shape) + 2 * n_pml) != (
        TNz,
        TNx,
    ):
        raise ValueError(
            "Expanded dimensions must match the physical grid plus padding."
        )
    return np.ascontiguousarray(
        np.pad(parameter, int(n_pml), mode="edge"), dtype=np.float32
    )


class CPML:
    """Reserved API; the propagator implements exponential sponge damping."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "Acoustic CPML is not implemented; use the supported npml sponge layers."
        )


def pml_delta_calculation(spacing, n_pml=10, pml_r=1e-5):
    """
    Calculates the damping profile vector (delta) for a specific grid spacing.
    """
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("spacing must be positive.")
    if int(n_pml) != n_pml or n_pml < 0:
        raise ValueError("n_pml must be non-negative.")
    if not np.isfinite(pml_r) or pml_r <= 0 or pml_r >= 1:
        raise ValueError("pml_r must be in (0, 1).")

    if n_pml == 0:
        return np.zeros((0,), dtype=np.float32)

    L = n_pml * spacing
    r = np.arange(n_pml, dtype=np.float32) * spacing
    delta = np.float32(-(3.0 / (2.0 * L)) * ((r / L) ** 2) * np.log(pml_r))
    return delta


def pml_construction(TNz, TNx, dx, dz, n_pml=10, pml_r=1e-5, pml_dir=3):
    """
    Constructs 2D damping matrices with support for different dx/dz.
    """
    if any(int(n) != n or n <= 0 for n in (TNz, TNx)):
        raise ValueError("TNz and TNx must be positive.")
    if int(n_pml) != n_pml or n_pml < 0:
        raise ValueError("n_pml must be non-negative.")

    if pml_dir not in (0, 1, 2, 3):
        raise ValueError("pml_dir must be one of {0, 1, 2, 3}.")
    delta_x = pml_delta_calculation(dx, n_pml, pml_r)
    delta_z = pml_delta_calculation(dz, n_pml, pml_r)

    dx_pml = np.zeros((TNz, TNx), dtype=np.float32, order="C")
    dz_pml = np.zeros((TNz, TNx), dtype=np.float32, order="C")

    if n_pml == 0:
        return dx_pml, dz_pml

    if 2 * n_pml > TNx or 2 * n_pml > TNz:
        raise ValueError("n_pml is too large for the grid dimensions.")

    dx_pml[:, TNx - n_pml :] = delta_x
    dx_pml[:, :n_pml] = np.flip(delta_x, axis=0)

    dz_pml[TNz - n_pml :, :] = delta_z.reshape(-1, 1)
    dz_pml[:n_pml, :] = np.flip(delta_z, axis=0).reshape(-1, 1)

    if pml_dir == 0:
        dx_pml[:] = 0.0
    elif pml_dir == 1:
        dz_pml[:] = 0.0
    elif pml_dir == 2:
        pass
    elif pml_dir == 3:
        dz_pml[:n_pml, :] = 0.0
    else:
        raise ValueError("pml_dir must be one of {0, 1, 2, 3}.")

    return dx_pml, dz_pml


def vel_dict2vec(m0, acoustic=True):
    """
    Flatten acoustic model (vp, rho) to vector.

    Convert velocity dictionary to vector

    Parameters
    ----------
    m0 : dict
        Dictionary containing model parameters
    acoustic : bool
        If True, only include vp and rho for acoustic case

    Returns
    -------
    m : ndarray
        Flattened vector of model parameters
    """
    if not acoustic:
        raise ValueError("Only the two-parameter acoustic model is supported.")
    nz, nx = np.asarray(m0["vp"]).shape
    if np.asarray(m0["rho"]).shape != (nz, nx):
        raise ValueError("vp and rho must have identical shapes.")

    # if acoustic:
    # For acoustic: only vp and rho - 2 parameters per grid point
    m = np.zeros((2 * nz * nx))
    m[: nz * nx] = m0["vp"].reshape(-1)
    m[nz * nx :] = m0["rho"].reshape(-1)

    return m


def vec2vel_dict(m0, nz, nx, acoustic=True):
    """
    Reshape vector to acoustic dictionary.

    vec2vel_dict converts a vector of DV to dictionary

    This function converts a vector of DV to dictionary which is
    used during the inversion.

    Args:
        m0 (1-d ndarray): a vector containing the whole parameters of the model
        nz ([type]): Number of samples of the model in z-direction
        nx ([type]): Number of samples of the model in x-direction
        acoustic (bool): If True, treat as acoustic case (vp, rho only)

    Returns:
        m (dictionary): A dictionary containing model parameters.
    """
    # if acoustic:

    m0 = np.asarray(m0)
    if not acoustic or m0.ndim != 1 or m0.size != 2 * nz * nx:
        raise ValueError(
            "Acoustic model vectors must contain exactly vp and rho blocks."
        )
    m = {"vp": m0[: nz * nx].reshape(nz, nx), "rho": m0[nz * nx :].reshape(nz, nx)}

    return m


def pcs_dict2vec(m0):
    """
    pcs_dict2vec converts a dictionary of PCS to a vector

    This function converts a dictionary of PCS to vector which is
    used during the inversion.

    Args:
        m0 (dictionary): A dictionary containing 'phi', 'cc', 'sw'.

    Returns:
        m (dictionary): A vector containing the whole parameters of the model.
    """
    nz, nx = m0[[*m0][0]].shape
    m = np.zeros((3 * nz * nx))

    m[: nz * nx] = m0["phi"].reshape(-1)
    m[nz * nx : 2 * nz * nx] = m0["cc"].reshape(-1)
    m[2 * nz * nx :] = m0["sw"].reshape(-1)
    return m


def vec2pcs_dict(m0, nz, nx):
    """
    vec2pcs_dict converts a vector of PCS to dictionary

    This function converts a vector of PCS to dictionary which is
    used during the inversion.

    Args:
        m0 (1-d ndarray): a vector containing the whole parameters of the model
        nz ([type]): Number of samples of the model in z-direction
        nx ([type]): Number of samples of the model in x-direction

    Returns:
        m (dictionary): A dictionary containing 'phi', 'cc', 'sw'.
    """
    m = {
        "phi": m0[: nz * nx].reshape(nz, nx),
        "cc": m0[nz * nx : 2 * nz * nx].reshape(nz, nx),
        "sw": m0[2 * nz * nx :].reshape(nz, nx),
    }

    return m


def svd_reconstruction(m, begining_component, num_components):
    """Reconstruct matrix using truncated SVD."""
    U, s, Vt = np.linalg.svd(m, full_matrices=False)

    # Truncate
    U_k = U[:, begining_component : begining_component + num_components]
    s_k = np.diag(s[begining_component : begining_component + num_components])
    Vt_k = Vt[begining_component : begining_component + num_components, :]

    # Reconstruct
    reconst_img = U_k @ s_k @ Vt_k
    return reconst_img


def cost_preparation(dpre, dobs, fn, freq=None, order=None, axis=None, params_oh=None):
    """
    cost_preparation prepare the data for calculating the cost function

    This function prepare the data for calculating the cost function.
    This preparation is based on multi-scale inversion strategy (Bunks et al., 1995).

    Args:
        dpre ([type]): Predicted data
        dobs ([type]): Observed data
        fn (float): Nyquist frequency
        freq (float, optional): Desire frequency for filtering. Defaults to None.
        order (int, optional): Order of the filter. Defaults to None.
        axis (int, optional): Axis of the filter. Defaults to None.
        params_oh ([type], optional): Parameter to prepare the data for different offsets. Defaults to None.

    Returns:
        [type]: [description]
    """

    x_pre = copy.deepcopy(dpre)
    x_obs = copy.deepcopy(dobs)

    if freq is not None:
        x_obs = lowpass(x_obs, freq, fn, order=order, axis=axis)
        x_pre = lowpass(x_pre, freq, fn, order=order, axis=axis)

    if params_oh is not None:
        x_obs = params_oh * x_obs
        x_pre = params_oh * x_pre

    return x_pre, x_obs


def lowpass(x1, highcut, fn, order=1, axis=1, show=False):
    """
    Zero-phase Butterworth low-pass filter.
    Assumes fn is the Nyquist frequency.
    """
    x = np.asarray(copy.deepcopy(x1))
    axis = 1 if axis is None else axis
    order = 1 if order is None else order

    if highcut <= 0:
        raise ValueError("highcut must be positive.")
    if fn <= 0:
        raise ValueError("fn must be positive.")
    if highcut >= fn:
        raise ValueError("highcut must be strictly less than Nyquist frequency fn.")

    padding = 512
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (0, padding)
    x = np.pad(x, pad_width, mode="constant")

    nt = x.shape[axis]
    x_fft = fft.fft(x, n=nt, axis=axis)

    # Normalize the cutoff by the Nyquist frequency for scipy.signal.butter.
    scaled_highcut = highcut / fn
    b, a = butter(order, scaled_highcut, btype="lowpass", output="ba")
    _, h = freqz(b, a, worN=nt, whole=True)

    shape = [1] * x.ndim
    shape[axis] = nt
    H = h.reshape(shape)

    # Zero-phase double filtering
    fd = x_fft * H
    fd = fd * np.conjugate(H)

    f_inv = fft.ifft(fd, n=nt, axis=axis).real

    slicer = [slice(None)] * x.ndim
    slicer[axis] = slice(0, nt - padding)
    return f_inv[tuple(slicer)]


def adj_lowpass(x, highcut, fn, order, axis=1):
    """
    Adjoint of the zero-phase low-pass filter.
    For this symmetric construction, the operator is self-adjoint.
    """
    return lowpass(x, highcut, fn, order=order, axis=axis)


def adj_cost_preparation(res, fn, freq=None, order=None, axis=None, params_oh=None):
    x_res = np.copy(res)

    if params_oh is not None:
        x_res = params_oh * x_res

    if freq is not None:
        x_res = adj_lowpass(x_res, freq, fn, order=order, axis=axis)

    return x_res


def source_weighting(d_pre, d_obs, ns, nr):
    """
    Estimate one scalar source-weight per source and broadcast it over all
    components, times, and receivers belonging to that source.
    """
    # x_pre = np.asarray(d_pre)
    # x_obs = np.asarray(d_obs)

    x_pre = np.asarray(d_pre, dtype=np.float64)
    x_obs = np.asarray(d_obs, dtype=np.float64)

    squeeze_back = False
    if x_pre.ndim == 2:
        x_pre = x_pre[np.newaxis, ...]
        x_obs = x_obs[np.newaxis, ...]
        squeeze_back = True

    if x_pre.ndim != 3 or x_obs.ndim != 3:
        raise ValueError("source_weighting expects 2D or 3D arrays")

    if x_pre.shape != x_obs.shape:
        raise ValueError("d_pre and d_obs must have the same shape")

    if x_pre.shape[-1] != ns * nr:
        raise ValueError("Last dimension must be ns * nr")

    alpha_res = np.ones_like(x_pre, dtype=np.float64)

    for k in range(ns):
        sl = slice(k * nr, (k + 1) * nr)

        pre_block = x_pre[..., sl].reshape(-1)
        obs_block = x_obs[..., sl].reshape(-1)

        # denom = float(np.dot(pre_block, pre_block)) + 1e-12
        # numer = float(np.dot(pre_block, obs_block))
        # alpha = np.float32(numer / denom)

        denom = np.dot(pre_block, pre_block)
        if denom <= 1e-20:
            alpha = 1.0
        else:
            alpha = float(np.dot(pre_block, obs_block) / denom)

        alpha_res[..., sl] = alpha

    return alpha_res[0] if squeeze_back else alpha_res


def cost_seismic(
    d_pre0,
    d_obs0,
    fun,
    fn=None,
    freq=None,
    order=None,
    axis=None,
    source_weight=False,
    ns=None,
    nr=None,
    params_oh=None,
):
    d_pre = copy.deepcopy(d_pre0)
    d_obs = copy.deepcopy(d_obs0)

    dpre_list = []
    dobs_list = []

    keys = ["p"]
    for k in keys:
        if k in d_pre and k in d_obs:
            predicted, observed = np.asarray(d_pre[k]), np.asarray(d_obs[k])
            if np.iscomplexobj(predicted) or np.iscomplexobj(observed):
                raise ValueError("Pressure data must be real-valued.")
            if (
                predicted.ndim == observed.ndim == 3
                and predicted.shape != observed.shape
            ):
                raise ValueError(
                    "Pressure time, receiver and shot dimensions must match."
                )
            if predicted.ndim == 3:
                predicted = predicted.reshape((predicted.shape[0], -1), order="F")
            if observed.ndim == 3:
                observed = observed.reshape((observed.shape[0], -1), order="F")
            if predicted.ndim != 2 or predicted.shape != observed.shape:
                raise ValueError(
                    "Predicted and observed pressure must have matching time/trace dimensions."
                )
            if not np.isfinite(predicted).all() or not np.isfinite(observed).all():
                raise ValueError("Pressure data must be finite.")
            dpre_list.append(predicted)
            dobs_list.append(observed)

    if not dpre_list:
        raise ValueError(
            "Predicted and observed data must contain pressure under key 'p'."
        )

    dpre = np.array(dpre_list, dtype=np.float64)
    dobs = np.array(dobs_list, dtype=np.float64)

    x_pre_cost, x_obs_cost = cost_preparation(
        dpre, dobs, fn, freq=freq, order=order, axis=axis, params_oh=params_oh
    )

    alpha_res = 1.0
    if source_weight:
        if ns is None or nr is None:
            raise ValueError("ns and nr must be provided when source_weight=True")
        alpha_res = source_weighting(x_pre_cost, x_obs_cost, ns, nr)

    rms, res = fun(alpha_res * x_pre_cost, x_obs_cost)

    if source_weight:
        # alpha = <predicted, observed> / <predicted, predicted> depends on
        # predicted data. Its derivative cancels for L2 at the fitted alpha,
        # but must be included for the other supported loss functions.
        weighted_residual = alpha_res * res
        for shot in range(ns):
            traces = slice(shot * nr, (shot + 1) * nr)
            predicted = x_pre_cost[..., traces]
            observed = x_obs_cost[..., traces]
            denominator = float(np.sum(predicted * predicted))
            if denominator > 1e-20:
                sensitivity = float(np.sum(res[..., traces] * predicted))
                weighted_residual[..., traces] += (
                    sensitivity
                    * (observed - 2 * alpha_res[..., traces] * predicted)
                    / denominator
                )
        res = weighted_residual

    adj_src_ndarray = adj_cost_preparation(
        res, fn, freq=freq, order=order, axis=axis, params_oh=params_oh
    )

    adj_src = {}
    for i, comp in enumerate(keys):
        if i < adj_src_ndarray.shape[0]:
            adj_src[comp] = adj_src_ndarray[i, :, :].astype(np.float32)

    return rms, adj_src


class CostFunction:
    """
    CostFunction provides different cost functions.

    Parameters
    ----------
    cost_function_type : str, optional
            Type of cost function, by default "l2"
    """

    # def __init__(self, cost_function_type="l2"):
    #     self.cost_function_method = "self." + cost_function_type

    def __init__(self, cost_function_type="l2", *, tau=6.5):
        from ._numerics import positive_scalar

        self.tau = positive_scalar(tau, "tau")
        if cost_function_type not in (
            "l1",
            "l2",
            "l2_intensity",
            "exponential_cost",
            "l2_hilbert",
            "l2_envelope",
        ):
            raise ValueError(f"Unknown cost function type: {cost_function_type}")
        self.cost_function_method = getattr(self, cost_function_type)

    def __call__(self, dest, dobs):
        """Return loss and negative data gradient in the supplied layout.

        Dictionary components use time first. A bare 3-D array uses the
        internal (component, time, trace) convention of cost_seismic.
        """
        if isinstance(dest, dict) or isinstance(dobs, dict):
            if (
                not isinstance(dest, dict)
                or not isinstance(dobs, dict)
                or not dest
                or set(dest) != set(dobs)
            ):
                raise ValueError("Predicted and observed components must match.")
            total, adj = 0.0, {}
            for key in dest:
                a, b = np.asarray(dest[key]), np.asarray(dobs[key])
                if a.shape != b.shape:
                    raise ValueError("Predicted and observed shapes must match.")
                if a.ndim == 3:
                    cost, weight = self(
                        a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)
                    )
                    adj[key] = weight.reshape(a.shape)
                else:
                    cost, adj[key] = self(a, b)
                total += cost
            if not np.isfinite(total):
                raise FloatingPointError("Non-finite total data cost.")
            return total, adj
        if np.iscomplexobj(dest) or np.iscomplexobj(dobs):
            raise ValueError("Pressure data must be real-valued.")
        a, b = np.asarray(dest, dtype=float), np.asarray(dobs, dtype=float)
        if a.shape != b.shape:
            raise ValueError("Predicted and observed shapes must match.")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Pressure data must be finite.")
        with np.errstate(over="raise", invalid="raise"):
            cost, adj = self.cost_function_method(a, b)
        if not np.isfinite(cost) or not np.isfinite(adj).all():
            raise FloatingPointError("Non-finite loss or adjoint. Check data scaling.")
        return cost, adj

    @staticmethod
    def list2dict(x):
        x_dict = {
            "p": x[0, :, :] if x.shape[0] > 0 else np.zeros((x.shape[1], x.shape[2]))
            # 'vx': x[1, :, :] if x.shape[0] > 1 else np.zeros((x.shape[1], x.shape[2])),
            # 'vz': x[2, :, :] if x.shape[0] > 2 else np.zeros((x.shape[1], x.shape[2]))
        }
        return x_dict

    def l1(self, dest, dobs):
        # Match the L2 convention: dobs - dest (computed in float64 to avoid underflow/overflow).
        res = np.asarray(dobs, dtype=np.float64) - np.asarray(dest, dtype=np.float64)

        # L1 RMS is the sum of absolute differences
        rms = float(np.sum(np.abs(res)))

        # The Adjoint Source for L1 is the sign of the residual
        adj_src = np.sign(res)

        return rms, adj_src

    def l2(self, dest0, dobs0):
        if isinstance(dest0, dict):
            if set(dest0) != set(dobs0):
                raise ValueError("Predicted and observed components must match.")
            residuals = {}
            total = 0.0
            for key in dest0:
                cost, residuals[key] = self.l2(
                    np.asarray(dest0[key]), np.asarray(dobs0[key])
                )
                total += cost
            return total, residuals
        if np.iscomplexobj(dest0) or np.iscomplexobj(dobs0):
            raise ValueError("Pressure data must be real-valued.")
        dest = np.asarray(dest0, dtype=np.float64)
        dobs = np.asarray(dobs0, dtype=np.float64)
        if dest.shape != dobs.shape:
            raise ValueError("Predicted and observed shapes must match.")
        residual = dobs - dest
        return 0.5 * float(np.dot(residual.ravel(), residual.ravel())), residual

    def l2_intensity(self, dest, dobs):
        res = dest**2 - dobs**2
        rms = 0.25 * (res.reshape(-1).T @ res.reshape(-1))
        # adj_src = -dJ/d(dest): J = 0.25||res||^2, dJ/d(dest) = dest*res, so adj_src = -dest*res
        adj_src = -dest * res
        return rms, adj_src

    def exponential_cost(self, dest, dobs):
        """
        Based on the `discussion of objective functions
        <https://stats.stackexchange.com/questions/154879/a-list-of-cost-functions-used-in-neural-networks-alongside-applications>`_.

        """
        with np.errstate(over="raise", invalid="raise"):
            res = np.asarray(dobs, dtype=float) - np.asarray(dest, dtype=float)
            exponent = float(np.dot(res.ravel(), res.ravel())) / self.tau
            if exponent >= np.log(np.finfo(float).max) - np.log(max(1.0, self.tau)):
                raise FloatingPointError(
                    "Exponential loss overflow. Rescale pressure or increase tau."
                )
            factor = np.exp(exponent)
            return self.tau * factor, (2 * res) * factor

    def l2_hilbert(self, dest, dobs):
        """
        Hilbert-domain L2 cost.
        Applies Hilbert transform along the time axis.
        """
        time_axis = 1 if np.ndim(dobs) == 3 else 0

        dobs_hilbert = hilbert(dobs, axis=time_axis)
        dest_hilbert = hilbert(dest, axis=time_axis)

        H_obs = np.imag(dobs_hilbert)
        H_est = np.imag(dest_hilbert)

        rms, adj_src_hilbert = self.l2(H_est, H_obs)

        # Adjoint of the imaginary-part Hilbert mapping
        adj_src = -np.imag(hilbert(adj_src_hilbert, axis=time_axis))

        return rms, adj_src

    def l2_envelope(self, dest, dobs):
        """
        Envelope-based L2 cost.
        Returns the negative gradient w.r.t. the predicted data, consistent with
        the sign convention used by CostFunction.l2.
        """
        time_axis = 1 if np.ndim(dobs) == 3 else 0

        analytical_dobs = hilbert(dobs, axis=time_axis)
        analytical_dest = hilbert(dest, axis=time_axis)

        e_est = np.abs(analytical_dest)
        e_obs = np.abs(analytical_dobs)
        E = e_est - e_obs

        h_est = np.imag(analytical_dest)

        rms = 0.5 * float(np.dot(E.reshape(-1), E.reshape(-1)))

        # Use the exact amplitude derivative away from zero; an absolute
        # epsilon would change the derivative when pressure units are small.
        # At zero analytic amplitude choose the zero subgradient.
        term1 = E * np.divide(dest, e_est, out=np.zeros_like(e_est), where=e_est > 0)
        term2 = E * np.divide(h_est, e_est, out=np.zeros_like(e_est), where=e_est > 0)

        # Hilbert transform of the real-valued term2
        H_term2 = np.imag(hilbert(term2, axis=time_axis))

        grad = term1 - H_term2
        adj_src = -grad

        """
        Plot to compare the envelope adjoint source with normal l2
        """
        SHOW = False
        if SHOW:
            trace_number = 30
            dt = 0.0006

            _, l2_src = self.l2(dest, dobs)
            self.plot_trace(
                l2_src[0, :, trace_number],
                adj_src[0, :, trace_number],
                "residual AS",
                "envelope AS",
            )
            self.plot_trace(
                dobs[0, :, trace_number],
                e_obs[0, :, trace_number],
                "$d_{obs}$",
                "envelope",
            )
            self.plot_amp_spectrum(
                l2_src[0, :, trace_number],
                adj_src[0, :, trace_number],
                dt,
                case_a_label="residual AS",
                case_b_label="envelope AS",
            )

        return rms, adj_src

    def plot_trace(self, case_a, case_b, case_a_label=None, case_b_label=None):
        """
        to compare two trace

        """
        plt.figure()
        plt.plot(case_a, np.arange(case_a.size), label=case_a_label)
        plt.plot(case_b, np.arange(case_b.size), label=case_b_label)
        plt.legend()
        plt.gca().invert_yaxis()
        plt.grid()

    def plot_amp_spectrum(
        self, case_a, case_b, dt, case_a_label=None, case_b_label=None
    ):
        """
        to compare two amplitude spectrum

        """
        fdomain_a = np.abs(np.fft.fftshift(np.fft.fft(case_a)))

        fdomain_b = np.abs(np.fft.fftshift(np.fft.fft(case_b)))

        f_idx = np.fft.fftshift(np.fft.fftfreq(fdomain_b.size, d=dt))
        fig, ax = plt.subplots()
        ax.plot(f_idx, (fdomain_a / fdomain_a.max()) ** 2, label=case_a_label)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Normalized amplitude")
        plt.plot(f_idx, (fdomain_b / fdomain_b.max()) ** 2, label=case_b_label)
        ax.legend()
        ax.set_xlim([0, 125])
        ax.grid()


def dict_diff(dict1, dict2, positivity=False):
    """
    dict_diff subtracts the contents of two dictionaries

    This function is used to subtract the parameters of a
    dictionary with the same parameter in another dictionary.

    Args:
        dict1 (dict): The first dictionary
        dict2 (dict): The second dictionary
        positivity (boolean, optional): A boolean variable to specify if the used wants
        to filter out the negative differences. Defaults to False.

    Returns:
        dic: A dictionary containing the common parameters of ```dict1``` and ```dict2```, but their difference.
    """
    diff_vel = {}
    common_keys = set(dict1.keys()) & set(dict2.keys())
    for params in common_keys:
        diff_vel[params] = dict1[params] - dict2[params]
        if positivity:
            diff_vel[params][diff_vel[params] < 0] = 0
    return diff_vel


def dict_summation(dict1, dict2, division=1.0):
    """
    dict_summation add the contents of two dictionaries

    This function is used to add the parameters of a
    dictionary with the same parameter in another dictionary.

    Args:
        dict1 (dict): The first dictionary
        dict2 (dict): The second dictionary
        division (float, optional): In cas if user wants to devide the summation to a number (e.g. averaging)
        of amplifying the result. Defaults to 1.0.
    Returns:
        dic: A dictionary containing the common parameters of ```dict1``` and ```dict2```, but their summation.
    """
    sum_val = {}
    common_keys = set(dict1.keys()) & set(dict2.keys())
    for params in common_keys:
        sum_val[params] = (dict1[params] + dict2[params]) / division

    return sum_val


def parameter_relation(m1, m2, order, idx=20, idx_test=-20, show=False):
    x = m1[:, idx]
    y = m2[:, idx]

    model = np.poly1d(np.polyfit(x, y, order))

    if show:
        x_test = m1[:, idx_test]
        y_test = m2[:, idx_test]

        y_test_pre = model(x_test)
        y_train_pre = model(x)

        fig = plt.figure(figsize=(8, 4))
        ax = fig.add_subplot(1, 2, 1)
        ax.plot(x, y, "*", label="True")
        ax.plot(x, y_train_pre, label="Predicted")
        res = y - y_train_pre
        l2 = np.linalg.norm(res, ord=2)
        ax.set_title(f"Training data rms: {l2:1.3}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        plt.legend()
        ax.grid()

        ax = fig.add_subplot(1, 2, 2)
        ax.plot(x_test, y_test, "*", label="True")
        ax.plot(x_test, y_test_pre, "o", label="Predicted")
        ax.plot([x_test, x_test], [y_test, y_test_pre], "r--")
        res = y_test_pre - y_test
        l2 = np.linalg.norm(res, ord=2)
        ax.set_title(f"Test data rms: {l2:1.3}")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        plt.legend()
        ax.grid()
        plt.subplots_adjust(wspace=0.15)
        plt.show(block=False)

    return model


if __name__ == "__main__":
    # Test the Recorder
    rec_loc = np.array([[10, 20]])
    R = Recorder(100, rec_loc, 10, 1)
    print(f"Recorder pressure shape: {R.p.shape}")
