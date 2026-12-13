"""UVR's Apollo restoration (Audio Tools -> Apollo Restore) as the installed UVR runs it, shared by the golden
harness (`golden/apollo_reference.py`) and the exporter (`convert_apollo.py`).

Model resolution (UVR.py `ApolloModelData`, recovered from bytecode, `dis/UVR.dis.txt` ~8122-8700):
- hash: md5 of the file's last 10,240,000 bytes (whole file if smaller), `get_model_hash`;
- `<uvr>/models/Apollo_Models/model_data/<hash>.json` -> `config_yaml`, read from `model_configs/` with
  `yaml.safe_load`; `extract_model_params` passes `model.{sr, win, feature_dim, layer}` to the class;
- `BaseModel.from_pretrain(path, **params)`: `torch.load(map_location='cpu')` (torch 2.0: full unpickling, so
  `Default_Model.bin`'s omegaconf `model_args` needs omegaconf importable), `get(conf['model_name'])`, strict
  `load_state_dict(conf['state_dict'])`.

`restore` is `lib_v5/apollo_inference.restore_process` (bytecode `dis/lib_v5.apollo_inference.dis.txt`:152-570)
with the GUI progress bar removed, quirks kept: the fade-in is all ones and the fade-out all zeros
(`linspace(1, 1)`, `linspace(0, 0)`), the window array is shared between chunks and mutated in place (the first
chunk sets `window[:fade] = 1`, every chunk from the one reaching the end sets `window[-fade:] = 1`, and both
persist), `result / counter` has no clamp and `np.nan_to_num(nan=0.0)` cleans 0/0.
"""

import contextlib
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .uvr import model_data, model_hash  # (the package puts vendor/msst on sys.path: `models.look2hear`)

SAMPLE_RATE = 44100  # load_audio: librosa.load(sr=44100, mono=False); output written at 44100
DEFAULT_CHUNK = 5  # gui_data/constants.py apollo_chunk_size '5' (seconds; GUI range 1-50)
DEFAULT_OVERLAP = 2  # apollo_overlap '2' (GUI range 0-50)
MODEL_SOURCE = "MSST@e574286de6 models/look2hear"


def apollo_models_dir(uvr):
    return os.path.join(uvr, "models", "Apollo_Models")


class ApolloInfo:
    """One Apollo model file as UVR resolves it."""

    def __init__(self, path):
        self.path, self.name = path, os.path.basename(path)
        root = os.path.dirname(os.path.abspath(path))
        self.hash = model_hash(path)
        self.data = model_data(root, self.hash, mapper=False)
        self.config_name, self.params, self.reason = None, None, None
        if self.data is None:
            self.reason = f"no model_data/{self.hash}.json (UVR asks for the parameters)"
            return
        self.config_name = self.data.get("config_yaml")
        if not self.config_name:
            self.reason = f"model_data/{self.hash}.json has no config_yaml"
            return
        with open(os.path.join(root, "model_configs", self.config_name)) as f:
            cfg = yaml.safe_load(f)
        m = cfg.get("model", {})
        self.params = {k: m.get(k) for k in ("sr", "win", "feature_dim", "layer")}  # extract_model_params
        if self.params["sr"] != SAMPLE_RATE:
            self.reason = f"sr {self.params['sr']} (UVR loads and writes 44100)"

    @property
    def supported(self):
        return self.reason is None


def scan(uvr):
    d = apollo_models_dir(uvr)
    return [ApolloInfo(os.path.join(d, n)) for n in sorted(os.listdir(d))
            if os.path.isfile(os.path.join(d, n)) and n.lower().endswith((".ckpt", ".bin"))]


def build_model(info):
    """`BaseModel.from_pretrain(path, **params)`, with torch 2.0's `torch.load` (no weights_only restriction).
    Apollo's constructor prints its band widths; that goes to stderr here (the tools print JSON on stdout)."""
    from models.look2hear import models as look2hear

    conf = torch.load(info.path, map_location="cpu", weights_only=False)
    with contextlib.redirect_stdout(sys.stderr):
        model = look2hear.get(conf["model_name"])(**info.params)
    model.load_state_dict(conf["state_dict"])
    return model


def chunk_layout(chunk_size, overlap):
    """restore_process: (C, step, fade_size, border) in samples."""
    C = chunk_size * SAMPLE_RATE
    step = C // overlap if overlap else C
    fade_sec = 3 if chunk_size >= 3 else chunk_size
    return C, step, fade_sec * 44100, C - step


def get_windowing_array(window_size, fade_size):  # apollo_inference._getWindowingArray
    fadein = torch.linspace(1, 1, fade_size)
    fadeout = torch.linspace(0, 0, fade_size)
    window = torch.ones(window_size)
    window[-fade_size:] *= fadeout
    window[:fade_size] *= fadein
    return window


def restore(model, audio_data, overlap, chunk_size, device, stats):
    """restore_process from `load_audio` on: `audio_data` is librosa.load(mono=False, sr=44100)'s array
    ([channels, samples] or [samples]); returns the restored [channels, samples] float32 array."""
    audio_data = torch.from_numpy(audio_data)

    def process_chunk(chunk):
        chunk = chunk.unsqueeze(0).to(device)
        with torch.no_grad():
            return model(chunk).squeeze(0).squeeze(0).cpu()

    C, step, fade_size, border = chunk_layout(chunk_size, overlap)
    if len(audio_data.shape) == 1:
        audio_data = audio_data.unsqueeze(0)
    if audio_data.shape[1] > 2 * border and border > 0:
        audio_data = F.pad(audio_data, (border, border), mode="reflect")
    windowingArray = get_windowing_array(C, fade_size)
    result = torch.zeros((1,) + tuple(audio_data.shape), dtype=torch.float32)
    counter = torch.zeros((1,) + tuple(audio_data.shape), dtype=torch.float32)
    i = 0
    while i < audio_data.shape[1]:
        part = audio_data[:, i : i + C]
        length = part.shape[-1]
        if length < C:
            if length > C // 2 + 1:
                part = F.pad(input=part, pad=(0, C - length), mode="reflect")
            else:
                part = F.pad(input=part, pad=(0, C - length, 0, 0), mode="constant", value=0)
        t0 = time.perf_counter()
        out = process_chunk(part)
        stats["chunkSeconds"].append(time.perf_counter() - t0)
        window = windowingArray  # not a copy: the edits below persist for later chunks
        if i == 0:
            window[:fade_size] = 1
        elif i + C >= audio_data.shape[1]:
            window[-fade_size:] = 1
        result[..., i : i + length] += out[..., :length] * window[..., :length]
        counter[..., i : i + length] += window[..., :length]
        i += step
    final_output = result / counter
    final_output = final_output.squeeze(0).numpy()
    np.nan_to_num(final_output, copy=False, nan=0.0)
    if audio_data.shape[1] > 2 * border and border > 0:
        final_output = final_output[..., border:-border]
    return final_output
