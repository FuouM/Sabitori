"""librosa 0.9.2's API and resampling, as UVR's install runs it, for the vendored UVR code
(`tools/vendor/uvr/lib_v5/spec_utils.py` calls `librosa.load(path, sr, mono, ...)`,
`librosa.stft(y, n_fft, hop_length=...)` and `librosa.resample(y, orig, target, res_type=...)`
positionally, which librosa >= 0.10 rejects). `install()` puts this module in `sys.modules`
as `librosa` before the vendored code is imported.

Resampling per `res_type`, as librosa 0.9.2 dispatches it and UVR's bundled libraries run it:
- `sinc_best` / `sinc_medium` / `sinc_fastest`: python-samplerate 0.1.0 `resample(y.T, ratio)`
  (`src_simple` on float32 frames, `int(n * ratio)` frames of room) through UVR's own
  `<uvr>/samplerate/_samplerate_data/libsamplerate-64bit.dll` (libsamplerate 0.1.9).
- `kaiser_best` / `kaiser_fast`: resampy 0.2.2 (`resampy022`) with UVR's filter tables.
- `polyphase`: `scipy.signal.resample_poly(y, target // gcd, orig // gcd, axis=-1)`.
Then `fix_length` to `ceil(n * ratio)`. STFT/iSTFT defaults (Hann, center, zero padding) are
the same in librosa 0.9.2 and the installed librosa, so those calls pass through.
"""

import ctypes
import math
import os
import sys

import librosa as _librosa
import numpy as np
import scipy.signal
import soundfile as sf

import resampy022

# librosa resolves its submodules lazily; bind what this shim calls before `install` replaces the module.
_stft, _istft = _librosa.stft, _librosa.istft

UVR_DIR = None
_SRC = None
_CONVERTERS = {"sinc_best": 0, "sinc_medium": 1, "sinc_fastest": 2}


class _SrcData(ctypes.Structure):
    _fields_ = [("data_in", ctypes.POINTER(ctypes.c_float)), ("data_out", ctypes.POINTER(ctypes.c_float)),
                ("input_frames", ctypes.c_long), ("output_frames", ctypes.c_long),
                ("input_frames_used", ctypes.c_long), ("output_frames_gen", ctypes.c_long),
                ("end_of_input", ctypes.c_int), ("src_ratio", ctypes.c_double)]


def _src_simple(frames, ratio, converter):
    """python-samplerate 0.1.0 `resample(frames, ratio, converter)`; `frames` [n, channels]."""
    global _SRC
    if _SRC is None:
        _SRC = ctypes.CDLL(os.path.join(UVR_DIR, "samplerate", "_samplerate_data", "libsamplerate-64bit.dll"))
    x = np.require(frames, requirements="C", dtype=np.float32)
    n, ch = x.shape
    out = np.empty((int(n * ratio), ch), dtype=np.float32)
    data = _SrcData(x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    n, out.shape[0], 0, 0, 0, ratio)
    err = _SRC.src_simple(ctypes.byref(data), _CONVERTERS[converter], ch)
    if err:
        raise RuntimeError(f"libsamplerate error {err}")
    return out[: data.output_frames_gen]


def fix_length(y, size):
    n = y.shape[-1]
    if n > size:
        return y[..., :size]
    if n < size:
        pad = [(0, 0)] * (y.ndim - 1) + [(0, size - n)]
        return np.pad(y, pad)
    return y


def resample(y, orig_sr, target_sr, res_type="kaiser_best", fix=True, scale=False):
    if orig_sr == target_sr:
        return y
    ratio = float(target_sr) / orig_sr
    n_samples = int(np.ceil(y.shape[-1] * ratio))
    if res_type in _CONVERTERS:
        frames = y.T if y.ndim > 1 else y[:, None]
        y_hat = _src_simple(frames, ratio, res_type)
        y_hat = y_hat.T if y.ndim > 1 else y_hat[:, 0]
    elif res_type in ("kaiser_best", "kaiser_fast"):
        y_hat = resampy022.resample(y, orig_sr, target_sr, UVR_DIR, axis=-1, filter=res_type)
    elif res_type == "polyphase":
        gcd = math.gcd(int(orig_sr), int(target_sr))
        y_hat = scipy.signal.resample_poly(y, int(target_sr) // gcd, int(orig_sr) // gcd, axis=-1)
    else:
        raise ValueError(f"res_type {res_type!r} is not one UVR uses")
    if fix:
        y_hat = fix_length(y_hat, n_samples)
    if scale:
        y_hat /= np.sqrt(ratio)
    return np.asarray(y_hat, dtype=y.dtype)


def load(path, sr=22050, mono=True, offset=0.0, duration=None, dtype=np.float32, res_type="kaiser_best"):
    """librosa 0.9.2 `load` for files soundfile reads (UVR's VR path passes a file path)."""
    data, sr_native = sf.read(path, dtype=dtype, always_2d=True)
    y = data.T
    if mono:
        y = np.mean(y, axis=0)
    elif y.shape[0] == 1:
        y = y[0]
    if sr is not None and sr != sr_native:
        y = resample(y, sr_native, sr, res_type=res_type)
    else:
        sr = sr_native
    return np.ascontiguousarray(y, dtype=dtype), sr


def stft(y, n_fft=2048, hop_length=None, win_length=None, window="hann", center=True, dtype=None, pad_mode="constant"):
    return _stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length, window=window, center=center,
                 dtype=dtype, pad_mode=pad_mode)


def istft(stft_matrix, hop_length=None, win_length=None, n_fft=None, window="hann", center=True, dtype=None, length=None):
    return _istft(stft_matrix, hop_length=hop_length, win_length=win_length, n_fft=n_fft, window=window,
                  center=center, dtype=dtype, length=length)


def install(uvr_dir):
    """Serve as `librosa` for the vendored UVR modules."""
    global UVR_DIR
    UVR_DIR = uvr_dir
    sys.modules["librosa"] = sys.modules[__name__]
