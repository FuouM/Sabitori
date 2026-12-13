"""UVR's ensemble and secondary-model blending, run verbatim on stem files for parity references.

    ensemble_reference.py --algorithm "Max Spec"|"Min Spec"|Average [--wave] [--normalize] [--wav-type PCM_16]
                          --out <out.wav> <stem.wav> <stem.wav> [...]
    ensemble_reference.py --dual <scale> --out <out.wav> <stem.wav> <secondary.wav>

The first form is `spec_utils.ensemble_inputs` (what UVR.py `Ensembler.ensemble_outputs` and
`ensemble_manual_process` call): `--wave` is UVR's "Ensemble Wavforms" option (`is_wave`). Each
input is first written as the ensemble's models write their stems (`write_audio`: `normalize`, then
`sf.write` in `--wav-type`, UVR's `wav_type_set`; default FLOAT), and the output is written in it
too. Pass the inputs in the order UVR lists them (`os.listdir` of `<base>_<model>_(<stem>).wav`:
NTFS sorts by upper-cased name). The second form is `spec_utils.average_dual_sources(stem, secondary,
scale)` (separate.py `process_secondary_stem`) on the two files loaded as UVR's separators hold
sources ([samples, 2] float32 at 44.1 kHz).

The functions are the vendored `tools/vendor/uvr/lib_v5/spec_utils.py` (unmodified) with librosa
0.9.2's API from `librosa09.py`. The installed UVR's `spec_utils` bytecode differs from it only in
`to_shape`, which prints both shapes before padding (same result).

Min/Max Spec pick bins by `np.abs` of complex64 spectra, and |z| rounds differently across numpy
builds. UVR bundles numpy 1.22.4, whose complex64 `absolute` is `npy_hypotf`, the C runtime's
`hypotf` (on CPUs without AVX-512F; with it, numpy 1.22 takes a SIMD `larger * sqrt(1 + ratio^2)`
loop, the one numpy >= 2 always uses, which disagrees with hypot in about a third of the bins).
`spec_utils.np` is swapped for `_Numpy122`, whose `abs` is float32 `np.hypot` (`npy_hypotf`).
"""

import argparse
import os
import sys
import tempfile

import numpy as np
import soundfile as sf

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(TOOLS, "golden"))
import librosa09  # noqa: E402


class _Numpy122:
    """numpy, except `abs` of complex64 as UVR's numpy 1.22.4 computes it without AVX-512F."""

    def __getattr__(self, name):
        return getattr(np, name)

    @staticmethod
    def abs(x):
        x = np.asarray(x)
        if x.dtype == np.complex64:
            return np.hypot(x.real, x.imag)
        return np.abs(x)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--algorithm", choices=["Max Spec", "Min Spec", "Average"])
    p.add_argument("--wave", action="store_true", help="ensemble the waveforms (UVR is_wav_ensemble)")
    p.add_argument("--normalize", action="store_true", help="UVR is_normalization")
    p.add_argument("--dual", type=float, help="average_dual_sources scale (secondary model blend)")
    p.add_argument("--wav-type", default="FLOAT",
                   help="UVR wav_type_set (PCM_16, PCM_24, FLOAT): the members go through it as UVR writes them "
                        "(write_audio: normalize, sf.write) before ensemble_inputs reads them back; the output too")
    a = p.parse_args()
    if (a.algorithm is None) == (a.dual is None):
        sys.exit("give exactly one of --algorithm or --dual")

    librosa09.install(os.environ.get("SABITORI_UVR_DIR"))
    sys.path.insert(0, os.path.join(TOOLS, "vendor", "uvr"))
    from lib_v5 import spec_utils
    spec_utils.np = _Numpy122()

    if os.path.dirname(a.out):
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.algorithm is not None:
        if len(a.inputs) < 2:
            sys.exit("an ensemble needs at least two inputs")
        with tempfile.TemporaryDirectory() as tmp:
            members = []
            for i, f in enumerate(a.inputs):  # each model's write_audio -> save_audio_file
                source = spec_utils.normalize(librosa09.load(f, mono=False, sr=44100)[0].T.copy(), a.normalize)
                members.append(os.path.join(tmp, f"{i}_{os.path.basename(f)}"))
                sf.write(members[-1], source, 44100, subtype=a.wav_type)
            spec_utils.ensemble_inputs(members, a.algorithm, a.normalize, a.wav_type, a.out, is_wave=a.wave)
    else:
        if len(a.inputs) != 2:
            sys.exit("--dual takes the stem and the secondary model's stem")
        stem, secondary = (librosa09.load(f, mono=False, sr=44100)[0].T for f in a.inputs)
        out = spec_utils.average_dual_sources(stem, secondary, a.dual)
        sf.write(a.out, np.asarray(out, dtype=np.float32), 44100, subtype="FLOAT")


if __name__ == "__main__":
    main()
