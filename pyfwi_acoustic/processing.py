import numpy as np
import matplotlib.pyplot as plt
from .seiplot import seismic_section


# -------------
# Gain classes
# -------------
class Gain:
    """
    Base class for seismic gain functions.

    Args:
        t (float): Total recording time
        dt (float): Sampling interval
        nt (int): Number of time samples
    """

    def __init__(self, t, dt, nt):
        self.t = float(t)
        self.dt = float(dt)
        self.nt = int(nt)

        # Discrete acquisition time axis: 0, dt, 2dt, ..., (nt-1)dt
        self.t_axis = np.arange(self.nt, dtype=np.float32) * self.dt

        # Optional epsilon protection only where needed
        self.t_axis_safe = self.t_axis.copy()
        if self.nt > 0:
            self.t_axis_safe[0] = np.finfo(np.float32).eps

        self.gain_function = None

    def time_linear(self, show_gain=False):
        """
        Generates a linear time-gain function: g(t) = t
        """
        self.gain_function = self.t_axis.copy()
        if show_gain:
            self._show_gain(self.gain_function)
        return self.gain_function

    def constant(self, s=1.0, show_gain=False):
        """
        Generates a constant gain: g(t) = s
        """
        self.gain_function = np.full(self.nt, s, dtype=np.float32)
        if show_gain:
            self._show_gain(self.gain_function)
        return self.gain_function

    def tpow(self, power=2.0, show_gain=False):
        """
        Generates a power time-gain function: g(t) = t^power
        Used primarily to compensate for spherical divergence.
        """
        # self.gain_function = (self.t_axis ** power).astype(np.float32)
        axis = self.t_axis_safe if power < 0 else self.t_axis
        self.gain_function = (axis**power).astype(np.float32)
        if show_gain:
            self._show_gain(self.gain_function)
        return self.gain_function

    def epow(self, power=1.0, show_gain=False):
        """
        Generates an exponential time-gain function: g(t) = exp(power * t)
        Used primarily to compensate for intrinsic attenuation (Q).
        """
        self.gain_function = np.exp(power * self.t_axis).astype(np.float32)
        if show_gain:
            self._show_gain(self.gain_function)
        return self.gain_function

    def apply(self, data, gain_array):
        """
        Apply a 1D gain array to 2D (nt, nr) or 3D (nt, nr, ns) seismic data.
        """
        # Create a copy so we don't accidentally overwrite raw data in memory
        data_out = np.array(
            data, dtype=np.result_type(np.asarray(data).dtype, np.float32), copy=True
        )

        if data_out.ndim == 2:
            data_out *= gain_array[:, np.newaxis]
        elif data_out.ndim == 3:
            data_out *= gain_array[:, np.newaxis, np.newaxis]
        else:
            raise ValueError("Data must be 2D or 3D.")

        return data_out

    def _show_gain(self, gain_function):
        fig = plt.figure(figsize=(4, 6))
        ax = fig.add_subplot(1, 1, 1)
        ax.plot(gain_function, self.t_axis, linewidth=2)
        ax.invert_yaxis()
        ax.grid(True, linestyle="--", alpha=0.7)
        ax.set_xlabel("Gain Amplitude multiplier")
        ax.set_ylabel("Time (s)")
        ax.set_title("Seismic Gain Function")
        plt.tight_layout()
        plt.show()


class GainFunction(Gain):
    """
    Applies a gain function to seismic data
    """

    def __init__(self, t, dt, nt):
        super().__init__(t, dt, nt)

    def apply(self, data, show=False):
        """
        Apply the calculated gain function to the data.

        Parameters
        ----------
        data : ndarray, list, or dict
            Seismic data.
        show : bool
            Plot before/after. A 1D trace is displayed as one column; a 3D
            gather displays its first shot. Lists display their first component.

        Returns
        -------
        gained_data : same type as input
        """
        if self.gain_function is None:
            raise ValueError(
                "Gain function not initialized. Call time_linear(), constant(), tpow(), or epow() first."
            )

        def _apply_one(arr):
            arr = np.asarray(arr)
            gain = np.asarray(self.gain_function, dtype=np.float32)

            if arr.shape[0] != gain.size:
                raise ValueError(
                    f"Gain length mismatch: gain has length {gain.size}, "
                    f"but data first dimension is {arr.shape[0]}."
                )

            if arr.ndim == 1:
                return arr * gain
            if arr.ndim == 2:
                return arr * gain[:, np.newaxis]
            if arr.ndim == 3:
                return arr * gain[:, np.newaxis, np.newaxis]

            raise ValueError("Array must be 1D, 2D, or 3D")

        if isinstance(data, dict):
            self.gained_data = {k: _apply_one(v) for k, v in data.items()}
        elif isinstance(data, list):
            self.gained_data = [_apply_one(comp) for comp in data]
        elif isinstance(data, np.ndarray):
            self.gained_data = _apply_one(data)
        else:
            raise TypeError("Data must be dict, list, or ndarray")

        if show:
            if isinstance(data, dict):
                original_plot = data["p"] if "p" in data else next(iter(data.values()))
                gained_plot = (
                    self.gained_data["p"]
                    if "p" in self.gained_data
                    else next(iter(self.gained_data.values()))
                )
            elif isinstance(data, list):
                original_plot = data[0]
                gained_plot = self.gained_data[0]
            else:
                original_plot = data
                gained_plot = self.gained_data

            def section(values):
                values = np.asarray(values)
                if values.ndim == 1:
                    return values[:, np.newaxis]
                if values.ndim == 3:
                    return values[:, :, 0]
                return values

            fig = plt.figure(figsize=(10, 5))
            ax1 = fig.add_subplot(1, 2, 1)
            seismic_section(ax1, section(original_plot), t_axis=self.t_axis)
            ax1.set_title("Original Data")

            ax2 = fig.add_subplot(1, 2, 2)
            seismic_section(ax2, section(gained_plot), t_axis=self.t_axis)
            ax2.set_title("Gained Data")
            ax2.set_yticks([])

            plt.show()

        return self.gained_data


def prepare_residual(res, s=1.0):
    """
    Format seismic data for acoustic FWI.
    Ensures output is {'p': ...} and applies scalar weighting.
    """
    if isinstance(res, dict):
        if "p" not in res:
            raise KeyError("Acoustic FWI requires pressure data under key 'p'.")
        p = res["p"]
    elif isinstance(res, np.ndarray):
        p = res
    else:
        raise TypeError(f"Input res must be dict or ndarray, got {type(res)}")

    p = np.asarray(p)
    if np.iscomplexobj(p) or np.iscomplexobj(s):
        raise ValueError("Residual pressure and scale must be real-valued.")
    with np.errstate(over="raise", invalid="raise"):
        pressure = (s * p).astype(np.float32)
    if not np.isfinite(pressure).all():
        raise ValueError("Residual pressure must be finite.")
    return {"p": pressure}


# -----------------
# Self-test
# -----------------
if __name__ == "__main__":
    # Test block
    nt, nr = 1000, 50
    dt = 0.001
    t_total = nt * dt

    # Synthetic traces
    t = np.linspace(0, t_total, nt)
    trace = np.sin(2 * np.pi * 10 * t) * np.exp(-2 * t)
    data = np.tile(trace[:, np.newaxis], (1, nr))

    # Apply Gain
    G = GainFunction(t=t_total, dt=dt, nt=nt)
    G.time_linear(show_gain=True)

    gained = G.apply(data, show=True)

    # Test prepare_residual
    res_dict = prepare_residual(gained, s=0.5)
    print("Residual keys:", res_dict.keys())
