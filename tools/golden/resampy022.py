"""resampy 0.2.2's resampler, which UVR's librosa 0.9 uses for `librosa.load`.

`resample_f` and `resample` are copied from resampy 0.2.2 (`interpn.py`,
`core.py`, ISC license); resampy 0.2.2 itself no longer installs on Python
3.12. The filter tables (`kaiser_best`, `kaiser_fast`) are read from UVR's install
(`<uvr>/resampy/data/<filter>.npz`), so the reference uses UVR's exact data.
"""

import os

import numba
import numpy as np


@numba.jit(nopython=True, nogil=True)
def resample_f(x, y, sample_ratio, interp_win, interp_delta, num_table):
    scale = min(1.0, sample_ratio)
    time_increment = 1.0 / sample_ratio
    index_step = int(scale * num_table)
    time_register = 0.0

    nwin = interp_win.shape[0]
    n_orig = x.shape[0]
    n_out = y.shape[0]
    n_channels = y.shape[1]

    for t in range(n_out):
        n = int(time_register)
        frac = scale * (time_register - n)
        index_frac = frac * num_table
        offset = int(index_frac)
        eta = index_frac - offset
        i_max = min(n + 1, (nwin - offset) // index_step)
        for i in range(i_max):
            weight = interp_win[offset + i * index_step] + eta * interp_delta[offset + i * index_step]
            for j in range(n_channels):
                y[t, j] += weight * x[n - i, j]
        frac = scale - frac
        index_frac = frac * num_table
        offset = int(index_frac)
        eta = index_frac - offset
        k_max = min(n_orig - n - 1, (nwin - offset) // index_step)
        for k in range(k_max):
            weight = interp_win[offset + k * index_step] + eta * interp_delta[offset + k * index_step]
            for j in range(n_channels):
                y[t, j] += weight * x[n + k + 1, j]
        time_register += time_increment


def resample(x, sr_orig, sr_new, uvr_dir, axis=-1, filter="kaiser_best"):
    sample_ratio = float(sr_new) / sr_orig
    shape = list(x.shape)
    shape[axis] = int(shape[axis] * sample_ratio)
    order = "F" if x.flags["F_CONTIGUOUS"] else "C"
    y = np.zeros(shape, dtype=x.dtype, order=order)
    data = np.load(os.path.join(uvr_dir, "resampy", "data", f"{filter}.npz"))
    interp_win, precision = data["half_window"].copy(), int(data["precision"])
    if sample_ratio < 1:
        interp_win *= sample_ratio
    interp_delta = np.zeros_like(interp_win)
    interp_delta[:-1] = np.diff(interp_win)
    x_2d = x.swapaxes(0, axis).reshape((x.shape[axis], -1))
    y_2d = y.swapaxes(0, axis).reshape((y.shape[axis], -1))
    resample_f(x_2d, y_2d, sample_ratio, interp_win, interp_delta, precision)
    return y


def load(path, uvr_dir, sr=44100):
    """`librosa.load(path, mono=False, sr=sr)` as librosa 0.9.2 + resampy 0.2.2 run it."""
    import soundfile as sf

    data, sr_orig = sf.read(path, dtype="float32", always_2d=True)
    y = np.ascontiguousarray(data.T)
    if sr_orig == sr:
        return y
    ratio = sr / sr_orig
    n_samples = int(np.ceil(y.shape[-1] * ratio))
    y_hat = resample(y, sr_orig, sr, uvr_dir, axis=-1)
    # librosa.util.fix_length
    if y_hat.shape[-1] < n_samples:
        y_hat = np.pad(y_hat, [(0, 0), (0, n_samples - y_hat.shape[-1])])
    return y_hat[..., :n_samples]
