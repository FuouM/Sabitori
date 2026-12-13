"""UVR's MDX-Net separation, run as upstream does, for parity checks and timing.

The STFT class, `demix`, `run_model` and the secondary-stem logic are copied
from ultimatevocalremovergui (`lib_v5/tfc_tdf_v3.py`, `separate.py`,
`lib_v5/spec_utils.py`) with only the GUI plumbing removed. Input loading is
UVR's `prepare_mix`: librosa 0.9 at 44.1 kHz, which resamples with resampy
0.2's `kaiser_best` (see `resampy022.py`; the filter comes from UVR's install,
found two folders above the model).

    uv run golden/mdx_reference.py --model <model.onnx> --input <audio> --out <dir>
        [--provider cpu|dml] [--overlap default|0.25] [--denoise] [--invert-spec]

Writes `<stem>.wav` (32-bit float) for the primary and secondary stems and
prints a JSON timing report.
"""

import argparse
import hashlib
import json
import os
import time

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

import resampy022

DEFAULT = "Default"


class STFT:  # lib_v5/tfc_tdf_v3.py
    def __init__(self, n_fft, hop_length, dim_f):
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.window = torch.hann_window(window_length=self.n_fft, periodic=True)
        self.dim_f = dim_f

    def __call__(self, x):
        window = self.window
        batch_dims = x.shape[:-2]
        c, t = x.shape[-2:]
        x = x.reshape([-1, t])
        x = torch.stft(x, n_fft=self.n_fft, hop_length=self.hop_length, window=window, center=True, return_complex=True)
        x = torch.view_as_real(x)
        x = x.permute([0, 3, 1, 2])
        x = x.reshape([*batch_dims, c, 2, -1, x.shape[-1]]).reshape([*batch_dims, c * 2, -1, x.shape[-1]])
        return x[..., : self.dim_f, :]

    def inverse(self, x):
        window = self.window
        batch_dims = x.shape[:-3]
        c, f, t = x.shape[-3:]
        n = self.n_fft // 2 + 1
        f_pad = torch.zeros([*batch_dims, c, n - f, t])
        x = torch.cat([x, f_pad], -2)
        x = x.reshape([*batch_dims, c // 2, 2, n, t]).reshape([-1, 2, n, t])
        x = x.permute([0, 2, 3, 1])
        x = x[..., 0] + x[..., 1] * 1.0j
        x = torch.istft(x, n_fft=self.n_fft, hop_length=self.hop_length, window=window, center=True)
        x = x.reshape([*batch_dims, 2, -1])
        return x


def model_hash(path):  # UVR.py
    with open(path, "rb") as f:
        try:
            f.seek(-10000 * 1024, 2)
        except OSError:
            f.seek(0)
        return hashlib.md5(f.read()).hexdigest()


class MdxReference:
    def __init__(self, model_path, provider, overlap, denoise):
        data_dir = os.path.join(os.path.dirname(model_path), "model_data")
        h = model_hash(model_path)
        user = os.path.join(data_dir, f"{h}.json")
        if os.path.isfile(user):
            entry = json.load(open(user))
        else:
            entry = json.load(open(os.path.join(data_dir, "model_data.json")))[h]
        self.compensate = entry["compensate"]
        self.dim_f = entry["mdx_dim_f_set"]
        self.dim_t = 2 ** entry["mdx_dim_t_set"]
        self.n_fft = entry["mdx_n_fft_scale_set"]
        self.primary_stem = entry["primary_stem"]
        self.hop = 1024
        self.mdx_segment_size = self.dim_t
        self.overlap_mdx = overlap
        self.is_denoise = denoise
        self.adjust = 1
        providers = ["DmlExecutionProvider"] if provider == "dml" else ["CPUExecutionProvider"]
        ort_ = ort.InferenceSession(model_path, providers=providers)
        self.model_run = lambda spek: ort_.run(None, {"input": spek.cpu().numpy()})[0]

    def initialize_model_settings(self):  # separate.py
        self.n_bins = self.n_fft // 2 + 1
        self.trim = self.n_fft // 2
        self.chunk_size = self.hop * (self.mdx_segment_size - 1)
        self.gen_size = self.chunk_size - 2 * self.trim
        self.stft = STFT(self.n_fft, self.hop, self.dim_f)

    def demix(self, mix, is_match_mix=False):  # separate.py, pitch shift and denoise model removed
        self.initialize_model_settings()
        tar_waves_ = []
        if is_match_mix:
            chunk_size = self.hop * (256 - 1)
            overlap = 0.02
        else:
            chunk_size = self.chunk_size
            overlap = self.overlap_mdx
        gen_size = chunk_size - 2 * self.trim
        pad = gen_size + self.trim - ((mix.shape[-1]) % gen_size)
        mixture = np.concatenate((np.zeros((2, self.trim), dtype="float32"), mix, np.zeros((2, pad), dtype="float32")), 1)
        step = self.chunk_size - self.n_fft if overlap == DEFAULT else int((1 - overlap) * chunk_size)
        result = np.zeros((1, 2, mixture.shape[-1]), dtype=np.float32)
        divider = np.zeros((1, 2, mixture.shape[-1]), dtype=np.float32)
        for i in range(0, mixture.shape[-1], step):
            start = i
            end = min(i + chunk_size, mixture.shape[-1])
            chunk_size_actual = end - start
            if overlap == 0:
                window = None
            else:
                window = np.hanning(chunk_size_actual)
                window = np.tile(window[None, None, :], (1, 2, 1))
            mix_part_ = mixture[:, start:end]
            if end != i + chunk_size:
                pad_size = (i + chunk_size) - end
                mix_part_ = np.concatenate((mix_part_, np.zeros((2, pad_size), dtype="float32")), axis=-1)
            mix_part = torch.tensor(np.array([mix_part_]), dtype=torch.float32)
            with torch.no_grad():
                for mix_wave in mix_part.split(1):
                    tar_waves = self.run_model(mix_wave, is_match_mix=is_match_mix)
                    if window is not None:
                        tar_waves[..., :chunk_size_actual] *= window
                        divider[..., start:end] += window
                    else:
                        divider[..., start:end] += 1
                    result[..., start:end] += tar_waves[..., : end - start]
        with np.errstate(divide="ignore", invalid="ignore"):
            tar_waves = result / divider
        tar_waves_.append(tar_waves)
        tar_waves_ = np.vstack(tar_waves_)[:, :, self.trim : -self.trim]
        tar_waves = np.concatenate(tar_waves_, axis=-1)[:, : mix.shape[-1]]
        source = tar_waves[:, 0:None]
        source = source if is_match_mix else source * self.compensate
        return source

    def run_model(self, mix, is_match_mix=False):  # separate.py
        spek = self.stft(mix) * self.adjust
        spek[:, :, :3, :] *= 0
        if is_match_mix:
            spec_pred = spek.cpu().numpy()
        else:
            spec_pred = -self.model_run(-spek) * 0.5 + self.model_run(spek) * 0.5 if self.is_denoise else self.model_run(spek)
        return self.stft.inverse(torch.tensor(spec_pred)).cpu().detach().numpy()


def invert_stem(mixture, stem):  # lib_v5/spec_utils.py
    mixture = librosa.stft(mixture, n_fft=2048, hop_length=1024)
    stem = librosa.stft(stem, n_fft=2048, hop_length=1024)
    ln = min([mixture.shape[2], stem.shape[2]])
    mixture, stem = mixture[:, :, :ln], stem[:, :, :ln]
    x_mag, y_mag = np.abs(mixture), np.abs(stem)
    max_mag = np.where(x_mag >= y_mag, x_mag, y_mag)
    v_spec = stem - max_mag * np.exp(1.0j * np.angle(mixture))
    return -librosa.istft(v_spec, n_fft=2048, hop_length=1024).T


def secondary_stem(stem):  # UVR.py
    pairs = {"Vocals": "Instrumental", "Instrumental": "Vocals", "Lead Vocals": "Backing Vocals", "Backing Vocals": "Lead Vocals"}
    if stem in pairs:
        return pairs[stem]
    return stem.replace("No ", "") if "No " in stem else f"No {stem}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--provider", choices=["cpu", "dml"], default="cpu")
    p.add_argument("--overlap", default=DEFAULT)
    p.add_argument("--denoise", action="store_true")
    p.add_argument("--invert-spec", action="store_true")
    a = p.parse_args()
    overlap = DEFAULT if a.overlap.lower() == "default" else float(a.overlap)

    t0 = time.perf_counter()
    m = MdxReference(a.model, a.provider, overlap, a.denoise)
    t_load = time.perf_counter()
    uvr_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(a.model))))
    mix = resampy022.load(a.input, uvr_dir)  # prepare_mix
    if mix.shape[0] == 1:
        mix = np.asfortranarray([mix[0], mix[0]])
    t_decode = time.perf_counter()
    source = m.demix(mix)
    t_demix = time.perf_counter()
    # UVR's seperate(): for vocal/instrumental models (mdx_net_cut, on by default) it
    # always computes the band-limited mix, even when spectral inversion is off.
    raw_mix = m.demix(mix, is_match_mix=True) if m.primary_stem in ("Vocals", "Instrumental") else mix
    secondary = invert_stem(raw_mix, source) if a.invert_spec else mix.T - source.T
    t_secondary = time.perf_counter()

    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    outputs = {}
    for stem, audio in ((m.primary_stem, source.T), (secondary_stem(m.primary_stem), secondary)):
        path = os.path.join(a.out, f"{base}_({stem}).wav")
        sf.write(path, audio, 44100, subtype="FLOAT")
        outputs[stem] = path
    print(
        json.dumps(
            {
                "outputs": outputs,
                "audioSeconds": mix.shape[-1] / 44100,
                "loadSeconds": t_load - t0,
                "decodeSeconds": t_decode - t_load,
                "demixSeconds": t_demix - t_decode,
                "secondarySeconds": t_secondary - t_demix,
                "totalSeconds": t_secondary - t0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
