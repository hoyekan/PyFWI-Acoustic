import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

# -------------------------
# Earth model visualization
# -------------------------


def earth_model(
    model,
    keys=None,
    dh=1.0,
    offset=None,
    depth=None,
    figsize=None,
    dpi=600,
    aspect="auto",
    **kwargs,
):
    # def earth_model(model, keys=None, offset=None, depth=None, figsize=None, dpi=600, aspect='auto', **kwargs):
    """
    Display the earth model parameters (e.g., Vp, Rho).

    Args:
        model (dict): Dictionary containing earth model 2D arrays.
        keys (list, optional): List of parameters to show. Defaults to all keys.
        dh (float, optional): Grid spacing. Defaults to 1.0.
        offset (float, optional): Maximum x-axis extent.
        depth (float, optional): Maximum depth extent.
        figsize (tuple, optional): Size of the figure.
        dpi (int, optional): Resolution of the figure.
        aspect (str, optional): 'auto' stretches to fill, 'equal' keeps true geological proportions.

    Returns:
        fig: The figure object.
    """

    # Get arbitrary first key to determine shape
    first_key = list(model.keys())[0]
    nz, nx = model[first_key].shape

    # if offset is None: offset = nx
    # if depth is None: depth = nz

    # plots to always show meters
    if offset is None:
        offset = nx * dh
    if depth is None:
        depth = nz * dh

    if keys is None:
        keys = list(model.keys())

    n = len(keys)

    # DEFAULT SIZE: 8 inches wide per plot, 5 inches tall
    if figsize is None:
        figsize = (8 * n, 5)

    fig = plt.figure(figsize=figsize, dpi=dpi)

    ims = []

    for i, param in enumerate(keys, 1):
        ax = fig.add_subplot(1, n, i)

        # Plot (Using the passed aspect ratio)
        im = ax.imshow(
            model[param], extent=[0, offset, depth, 0], aspect=aspect, **kwargs
        )
        ims.append(im)

        # Colorbar handling
        axes_divider = make_axes_locatable(ax)
        cax = axes_divider.append_axes("right", size="5%", pad="2%")
        fig.colorbar(im, cax=cax)

        ax.set_title(param, loc="center", fontsize=14, fontweight="bold")
        ax.set_xlabel("Offset (m)", fontsize=12)
        if i == 1:
            ax.set_ylabel("Depth (m)", fontsize=12)
        else:
            ax.set_yticks([])

    # Store references to images for external updates (e.g. set_clim)
    fig.__dict__["ims"] = ims

    # Adjust layout so it doesn't overlap
    plt.tight_layout()

    return fig


# -------------------------
# Seismic section plotting
# -------------------------


def seismic_section(
    ax, data, dh=1.0, x_axis=None, t_axis=None, aspect_preserving=False, **kwargs
):
    """
    Display a seismic section (Gather/Shot record).

    Args:
        ax (Axes): Matplotlib axes to plot on.
        data (ndarray): 2D Seismic data [nt, nr].
        x_axis (array, optional): Receiver coordinates.
        t_axis (array, optional): Time axis.
    """

    nt, nr = data.shape

    if x_axis is None:
        x_axis = np.arange(nr) * dh
    # if t_axis is None: t_axis = np.arange(nt)

    if t_axis is None:
        t_axis = np.arange(nt)
        y_label = "Sample index"
    else:
        y_label = "Time (s)"

    # Determine extent for imshow [left, right, bottom, top]
    # Note: Seismic vertical axis is Time (top=0, bottom=max)
    extent = [x_axis[0], x_axis[-1], t_axis[-1], t_axis[0]]
    if nr == 1:
        # Give a single trace a finite-width display cell centred at its offset.
        extent[:2] = [x_axis[0] - dh / 2, x_axis[0] + dh / 2]
    aspect = "equal" if aspect_preserving else "auto"

    # Use imshow for performance (pcolor is too slow for dense seismic)
    ax.imshow(data, cmap="gray", extent=extent, aspect=aspect, **kwargs)
    ax.set_xlabel("Offset (m)")
    # ax.set_ylabel('Time (s)')
    ax.set_ylabel(y_label)

    return ax


# -------------------------------------
# Gradient / parameter diagnostic plot
# -------------------------------------
def gn_plot(p, grad, nz, nx):
    """
    Plot Model (p) and Gradient (grad) vectors side-by-side.
    Configured for Acoustic FWI (Vp, Rho).
    """
    n_elements = nz * nx
    n_params = len(p) // n_elements

    # Strictly Acoustic titles
    if n_params == 1:
        titles = ["Vp"]
    elif n_params == 2:
        titles = ["Vp", "Rho"]
    else:
        # Fallback generic titles (prevents crash if inputs are unexpected)
        titles = [f"Param {i + 1}" for i in range(n_params)]

    fig = plt.figure(figsize=(10, 3 * n_params))

    for i in range(n_params):
        # Extract slices
        start = i * n_elements
        end = (i + 1) * n_elements

        # Reshape vector to 2D grid
        p_slice = p[start:end].reshape(nz, nx)
        g_slice = grad[start:end].reshape(nz, nx)

        # --- Plot Model Parameter (Left Column) ---
        ax1 = fig.add_subplot(n_params, 2, 2 * i + 1)
        im1 = ax1.imshow(p_slice, cmap="jet", aspect="auto")
        _add_colorbar(ax1, im1)

        label = titles[i] if i < len(titles) else f"Param {i + 1}"
        ax1.set_ylabel(label)
        if i == 0:
            ax1.set_title("Model")

        # --- Plot Gradient (Right Column) ---
        ax2 = fig.add_subplot(n_params, 2, 2 * i + 2)
        # Plot negative gradient (-g) as that is the update direction
        im2 = ax2.imshow(-g_slice, cmap="seismic", aspect="auto")
        _add_colorbar(ax2, im2)

        if i == 0:
            ax2.set_title("Update Direction (-Gradient)")

    plt.tight_layout()
    return fig


def _add_colorbar(ax, im):
    """Helper to add nice colorbars"""
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im, cax=cax)


# -----------------------------
# Inversion progress animation
# -----------------------------


def inversion_video(m_video, pause=0.2, pml_strip=0, **kwargs):
    """
    Visualize model evolution iteration by iteration.

    Args:
        m_video (ndarray): 3D array [nz, nx, n_iterations]
        pause (float): Time to pause between frames.
        pml_strip (int): Number of pixels to strip from edges (PML).
    """
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="4%", pad="2%")

    # Handle PML stripping dynamically
    if pml_strip > 0:
        nz, nx, _ = m_video.shape
        sl_z = slice(pml_strip, nz - pml_strip)
        sl_x = slice(pml_strip, nx - pml_strip)
    else:
        sl_z, sl_x = slice(None), slice(None)

    # Initial plot to set color limits based on the final result
    im = ax.imshow(m_video[sl_z, sl_x, 0], **kwargs)
    fig.colorbar(im, cax=cax)

    print("Starting Video playback...")
    for i in range(m_video.shape[2]):
        im.set_data(m_video[sl_z, sl_x, i])
        ax.set_title(f"Iteration {i + 1}")
        plt.pause(pause)


if __name__ == "__main__":
    # Test block
    # Mocking imports for standalone testing
    class MockModelGenerator:
        def circle(self, background, inclusion, center, rad):
            arr = np.ones((100, 100)) * background
            cy, cx = center
            y, x = np.ogrid[-cy : 100 - cy, -cx : 100 - cx]
            mask = x * x + y * y <= rad * rad
            arr[mask] = inclusion
            return arr

    class MockDensity:
        def gardner(self, vp):
            return 0.31 * vp**0.25

    Model = MockModelGenerator()
    model = {"vp": Model.circle(2500, 3000, [50, 50], 10)}
    model["rho"] = MockDensity().gardner(model["vp"])

    earth_model(model)
    plt.show()
