"""UVR's VR Architecture pipeline as the installed UVR runs it, shared by the golden harness
(`golden/vr_reference.py`) and the exporter (`convert_vr.py`).

The DSP and networks are the vendored UVR modules (`vendor/uvr/lib_v5`, unmodified) with librosa
0.9.2's API and resamplers from `golden/librosa09.py` (UVR's own libsamplerate and resampy data).
`VrSeparator` holds `SeperateVR.seperate`, `loading_mix`, `inference_vr` and `spec_to_wav`
(separate.py) with the GUI plumbing removed. Model data: UVR's VR `model_data.json` by tail hash
(or `model_data/<hash>.json`), parameters from `<uvr>/lib_v5/vr_network/modelparams`; capacity and
architecture as UVR.py `ModelData` and `SeperateVR.seperate` pick them.
"""

import math
import os
import time

import numpy as np
import torch

import librosa09  # tools/golden (on sys.path via the package)

from .uvr import model_data, model_hash, secondary_stem

# gui_data/constants.py
NON_ACCOM_STEMS = ("Vocals", "Other", "Bass", "Drums", "Guitar", "Piano", "Synthesizer", "Strings", "Woodwinds",
                   "Brass", "Wind Inst")
# separate.py SeperateVR.seperate
NN_ARCH_SIZES = [31191, 33966, 56817, 123821, 123812, 129605, 218409, 537238, 537227]
VR_5_1_MODELS = [56817, 218409]


def setup(uvr):
    """librosa 0.9.2's API for the vendored modules (the package put `vendor/uvr` on sys.path)."""
    librosa09.install(uvr)


def vr_models_dir(uvr):
    return os.path.join(uvr, "models", "VR_Models")


class VrInfo:
    """One VR model as UVR resolves it."""

    def __init__(self, path, uvr):
        from lib_v5.vr_network.model_param_init import ModelParameters

        self.path, self.name = path, os.path.basename(path)
        self.hash = model_hash(path)
        self.data = model_data(vr_models_dir(uvr), self.hash)
        self.supported = self.data is not None
        self.reason = None if self.supported else "no UVR model data for this hash (UVR would ask for parameters)"
        if not self.supported:
            return
        self.param_name = self.data["vr_model_param"]
        self.param_path = os.path.join(uvr, "lib_v5", "vr_network", "modelparams", f"{self.param_name}.json")
        self.mp = ModelParameters(self.param_path)
        self.primary = self.data["primary_stem"]
        self.secondary = secondary_stem(self.primary)
        # UVR.py ModelData: v5.1 when the model data names its capacity
        self.capacity = 32, 128
        self.vr51 = False
        if "nout" in self.data and "nout_lstm" in self.data:
            self.capacity = self.data["nout"], self.data["nout_lstm"]
            self.vr51 = True
        size_kb = math.ceil(os.stat(path).st_size / 1024)
        self.arch = min(NN_ARCH_SIZES, key=lambda x: abs(x - size_kb))
        if self.arch in VR_5_1_MODELS:
            self.vr51 = True


def scan(uvr):
    d = vr_models_dir(uvr)
    return [VrInfo(os.path.join(d, n), uvr) for n in sorted(os.listdir(d)) if n.endswith(".pth")]


def build_model(info):
    """The network SeperateVR.seperate builds, weights loaded, on CPU in eval mode."""
    from lib_v5.vr_network import nets, nets_new

    if info.vr51:
        model = nets_new.CascadedNet(info.mp.param["bins"] * 2, info.arch, nout=info.capacity[0],
                                     nout_lstm=info.capacity[1])
    else:
        model = nets.determine_model_capacity(info.mp.param["bins"] * 2, info.arch)
    model.load_state_dict(torch.load(info.path, map_location="cpu"))
    return model.eval()


class VrSeparator:
    """separate.py SeperateVR for one model and UVR's VR settings."""

    def __init__(self, info, model, device, window=512, aggression=5, batch=1, tta=False, post_process=False,
                 threshold=0.2, high_end=False):
        from lib_v5 import spec_utils

        self.spec_utils = spec_utils
        self.info, self.mp = info, info.mp
        self.model_run = model.to(device)
        self.device = device
        self.is_vr_51_model = info.vr51
        self.primary_stem, self.secondary_stem = info.primary, info.secondary
        self.model_samplerate = self.mp.param["sr"]
        self.window_size = window
        self.batch_size = batch
        self.is_tta = tta
        self.is_post_process = post_process
        self.post_process_threshold = threshold
        self.high_end_process = "mirroring" if high_end else "None"
        self.input_high_end_h = None
        self.input_high_end = None
        # UVR.py: aggression_setting = int(setting) / 100
        self.aggressiveness = {"value": float(int(aggression) / 100), "split_bin": self.mp.param["band"][1]["crop_stop"],
                               "aggr_correction": self.mp.param.get("aggr_correction")}
        self.inference_seconds = 0.0

    # separate.py SeperateVR.loading_mix (Windows: wav_resolution = bp['res_type'])
    def loading_mix(self, audio_file):
        spec_utils = self.spec_utils
        X_wave, X_spec_s = {}, {}
        bands_n = len(self.mp.param["band"])
        for d in range(bands_n, 0, -1):
            bp = self.mp.param["band"][d]
            wav_resolution = bp["res_type"]
            if d == bands_n:  # high-end band
                X_wave[d], _ = librosa09.load(audio_file, bp["sr"], False, dtype=np.float32, res_type=wav_resolution)
                X_spec_s[d] = spec_utils.wave_to_spectrogram(X_wave[d], bp["hl"], bp["n_fft"], self.mp, band=d,
                                                             is_v51_model=self.is_vr_51_model)
                if X_wave[d].ndim == 1:
                    X_wave[d] = np.asarray([X_wave[d], X_wave[d]])
            else:  # lower bands
                X_wave[d] = librosa09.resample(X_wave[d + 1], self.mp.param["band"][d + 1]["sr"], bp["sr"],
                                               res_type=wav_resolution)
                X_spec_s[d] = spec_utils.wave_to_spectrogram(X_wave[d], bp["hl"], bp["n_fft"], self.mp, band=d,
                                                             is_v51_model=self.is_vr_51_model)
            if d == bands_n and self.high_end_process != "None":
                self.input_high_end_h = (bp["n_fft"] // 2 - bp["crop_stop"]) + (
                    self.mp.param["pre_filter_stop"] - self.mp.param["pre_filter_start"])
                self.input_high_end = X_spec_s[d][:, bp["n_fft"] // 2 - self.input_high_end_h:bp["n_fft"] // 2, :]
        return spec_utils.combine_spectrograms(X_spec_s, self.mp, is_v51_model=self.is_vr_51_model)

    def patches(self, X_mag, extra_pad=0):
        """`inference_vr`'s padded, normalized magnitude cut into model windows: [patches, 2, bins+1, window]."""
        n_frame = X_mag.shape[2]
        pad_l, pad_r, roi_size = self.spec_utils.make_padding(n_frame, self.window_size, self.model_run.offset)
        pad_l, pad_r = pad_l + extra_pad, pad_r + extra_pad
        X_mag_pad = np.pad(X_mag, ((0, 0), (0, 0), (pad_l, pad_r)), mode="constant")
        X_mag_pad /= X_mag_pad.max()
        patches = (X_mag_pad.shape[2] - 2 * self.model_run.offset) // roi_size
        return np.asarray([X_mag_pad[:, :, i * roi_size:i * roi_size + self.window_size] for i in range(patches)]), roi_size

    # separate.py SeperateVR.inference_vr
    def inference_vr(self, X_spec, device, aggressiveness):
        spec_utils = self.spec_utils

        def _execute(X_dataset):
            self.model_run.eval()
            with torch.no_grad():
                mask = []
                for i in range(0, len(X_dataset), self.batch_size):
                    X_batch = torch.from_numpy(X_dataset[i: i + self.batch_size]).to(device)
                    t0 = time.perf_counter()
                    pred = self.model_run.predict_mask(X_batch).detach().cpu().numpy()
                    self.inference_seconds += time.perf_counter() - t0
                    mask.append(np.concatenate(pred, axis=2))
                return np.concatenate(mask, axis=2)

        def postprocess(mask, X_mag, X_phase):
            is_non_accom_stem = self.primary_stem in NON_ACCOM_STEMS
            mask = spec_utils.adjust_aggr(mask, is_non_accom_stem, aggressiveness)
            if self.is_post_process:
                mask = spec_utils.merge_artifacts(mask, thres=self.post_process_threshold)
            y_spec = mask * X_mag * np.exp(1.j * X_phase)
            v_spec = (1 - mask) * X_mag * np.exp(1.j * X_phase)
            return y_spec, v_spec

        X_mag, X_phase = spec_utils.preprocess(X_spec)
        n_frame = X_mag.shape[2]
        X_dataset, roi_size = self.patches(X_mag)
        mask = _execute(X_dataset)
        if self.is_tta:
            X_dataset, _ = self.patches(X_mag, roi_size // 2)
            mask_tta = _execute(X_dataset)
            mask_tta = mask_tta[:, :, roi_size // 2:]
            mask = (mask[:, :, :n_frame] + mask_tta[:, :, :n_frame]) * 0.5
        else:
            mask = mask[:, :, :n_frame]
        return postprocess(mask, X_mag, X_phase)

    # separate.py SeperateVR.spec_to_wav
    def spec_to_wav(self, spec):
        spec_utils = self.spec_utils
        if self.high_end_process.startswith("mirroring") and isinstance(self.input_high_end, np.ndarray) \
                and self.input_high_end_h:
            input_high_end_ = spec_utils.mirroring(self.high_end_process, spec, self.input_high_end, self.mp)
            return spec_utils.cmb_spectrogram_to_wave(spec, self.mp, self.input_high_end_h, input_high_end_,
                                                      is_v51_model=self.is_vr_51_model)
        return spec_utils.cmb_spectrogram_to_wave(spec, self.mp, is_v51_model=self.is_vr_51_model)

    # separate.py SeperateVR.seperate: both stems as UVR writes them (44.1 kHz)
    def separate(self, audio_file):
        y_spec, v_spec = self.inference_vr(self.loading_mix(audio_file), self.device, self.aggressiveness)
        out = {}
        for stem, spec in ((self.primary_stem, y_spec), (self.secondary_stem, v_spec)):
            source = self.spec_to_wav(spec).T
            if not self.model_samplerate == 44100:
                source = librosa09.resample(source.T, orig_sr=self.model_samplerate, target_sr=44100).T
            out[stem] = source
        return out
