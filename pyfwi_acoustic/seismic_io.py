import numpy as np
import os
import datetime
import pickle
import scipy.io as sio

# Optional: segyio for SEG-Y files (ships with the [marmousi] extra).
# Guarded so that `import seismic_io` never fails on a base install.
try:
    import segyio

    HAS_SEGYIO = True
except ImportError:
    HAS_SEGYIO = False

# Optional: HDF5Storage for complex MATLAB v7.3 files
try:
    import hdf5storage as hdf5

    HAS_HDF5 = True
except ImportError:
    HAS_HDF5 = False

# -------------------------------------------
# SEG-Y I/O
# -------------------------------------------


def read_segy(path):
    """
    Load SEGY file into a numpy array.

    Args:
        path (str): The path of segy file.

    Returns:
        numpy.ndarray: The data stored in segy [time_sample, trace_index] (Standard FWI 2D format).
    """
    if not HAS_SEGYIO:
        raise ImportError(
            "segyio is required to read SEG-Y files. "
            "Install it via: pip install pyfwi-acoustic[marmousi]"
        )

    if not os.path.exists(path):
        raise FileNotFoundError(f"SEGY file not found: {path}")

    with segyio.open(path, "r", strict=False) as segy:
        # Load all traces into a 2D array
        # Note: segy.trace.raw[:] is often faster than list comprehension
        try:
            data = segy.trace.raw[:]
        except (AttributeError, TypeError, ValueError, RuntimeError):
            # Read traces individually when bulk access is unavailable.
            data = np.stack([segy.trace[i] for i in range(segy.tracecount)])

    # Transpose to get [time, offset] standard if needed, or keep as is.
    # Usually segyio returns [n_traces, n_samples].
    # Codes usually expect [nz, nx] which corresponds to [samples, traces].
    return data.T.astype(np.float32)


# -------------------------------------------
# MATLAB I/O
# -------------------------------------------
def save_mat(path, unique=False, **kwargs):
    """
    Save python dictionary variables as .mat files.

    If 'path' ends in .mat, saves all variables into that single file.
    Otherwise, treats 'path' as a directory and saves each variable
    as a separate .mat file inside it.

    Parameters
    ----------
    path : str
        Directory or filename.
    unique : bool
        If True, appends a timestamped subdirectory.
    **kwargs : dict
        Variables to save.
    """
    path = os.fspath(path)
    # Handle timestamping
    if unique:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if path.endswith(".mat"):
            # Inject timestamp before extension
            base, ext = os.path.splitext(path)
            path = f"{base}_{timestamp}{ext}"
        else:
            path = os.path.join(path, timestamp)

    # Mode 1: Save as single file
    if path.endswith(".mat"):
        # Ensure directory exists
        dirname = os.path.dirname(path)
        if dirname and not os.path.exists(dirname):
            os.makedirs(dirname)

        sio.savemat(path, kwargs, oned_as="row")
        print(f"Saved to {path}")
        return

    # Mode 2: Save as directory of files
    if path and not os.path.exists(path):
        os.makedirs(path)

    for key, value in kwargs.items():
        # Sanitize path joining
        file_path = os.path.join(path, f"{key}.mat")
        sio.savemat(file_path, {key: value}, oned_as="row")
        print(f"Saved {key} to {file_path}")


def load_mat(path):
    """
    Load .mat file into a python dictionary.
    Tries hdf5storage first (for v7.3), then scipy.io.

    Accepts a filename or ``os.PathLike`` object and passes a string path to
    hdf5storage and scipy.io.
    """
    path = os.fspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    data = {}
    loaded = False

    # Try HDF5 (MATLAB v7.3)
    if HAS_HDF5:
        try:
            data = hdf5.loadmat(path)
            loaded = True
        except (OSError, ValueError, NotImplementedError):
            pass

    # Try Scipy (MATLAB v7.2 and below)
    if not loaded:
        try:
            data = sio.loadmat(path)
            loaded = True
        except Exception as e:
            raise IOError(f"Could not load .mat file using hdf5storage or scipy: {e}")

    # Clean up internal MATLAB attributes
    for key in ["__header__", "__version__", "__globals__"]:
        if key in data:
            data.pop(key)

    return data


# ------------------------------------------
# PICKLE I/O
# ------------------------------------------
def save_pkl(path, unique=False, **kwargs):
    """
    Save variables as .pkl files.

    Parameters
    ----------
    path : str
        Directory to save files in.
    unique : bool
        If True, adds timestamp folder.
    **kwargs : dict
        Variables to save.
    """
    path = os.fspath(path)
    if unique:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = os.path.join(path, timestamp)

    if path and not os.path.exists(path):
        os.makedirs(path)

    for key, value in kwargs.items():
        file_path = os.path.join(path, f"{key}.pkl")
        with open(file_path, "wb") as f:
            pickle.dump(value, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"Saved {key} to {file_path}")


def load_pkl(file_path):
    """Load a pickle file."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(file_path, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    # Test
    test_data = {"vp": np.array([1, 2, 3]), "meta": {"k": 1, "c": 1}}

    # Test single file save
    save_mat("test_output.mat", unique=False, **test_data)

    # Test directory save
    save_mat("test_dir_output", unique=False, **test_data)

    print("Test complete.")
