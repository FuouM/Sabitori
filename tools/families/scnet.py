"""SCNet (MSST@7c4d8f908b) as stages: encoder, one per dual-path module, decoder (not sliced).

Rewrites (the math is the torch forward's):
  R1  FusionLayer's F.glu(dim=1) as two Slices.
  R4  rfft/irfft (norm='ortho') as MatMul with constant DFT matrices.
  R7  dual-path stages, second graph `stage_dpN.webgpu.onnx` (manifest `onnxWebgpu`) with the LSTMs unrolled.
  R10 DirectML and CPU run `model.onnx`, the stages composed into one graph with the fused LSTM (manifest `plans`).
"""

import contextlib
import math
import os

import numpy as np
import torch
from torch import nn

from sabiconv.graph import unroll_rnn_graph
from sabiconv.stages import Stage, compose_chain

from models.scnet import scnet as scnet_mod  # vendor/msst, on sys.path via sabiconv

from . import Plans

# The stage pass feeding the exports runs on CPU too: on CUDA, cuFFT keeps the DC/Nyquist imaginary parts SCNet's
# FFTs carry (~50 dB apart).
GEOMETRY = "scnet"
CPU_STAGE_PASS = True
VERIFY_PLANS = True  # the composed graph's ORT CPU run takes ~15-25 s
# DirectML's pool on the fused whole graph (manifest `poolFactor`): measured 10.4x its live peak (clip20,
# model_scnet_ep_36_sdr_10.0891: vramPeak 7.59 GB = 0.77 GB base and weights + 10.4 x 653 MB; ep_54: 10.2x), far
# over the planner's fused 3x.
WHOLE_POOL_FACTOR = 12


def _fusion_forward(self, x, skip=None):
    """R1: SCNet FusionLayer.forward (scnet.py:70) with F.glu(dim=1) as two Slices."""
    if skip is not None:
        x += skip
    x = x.repeat(1, 2, 1, 1)
    x = self.conv(x)
    h = x.shape[1] // 2
    return x[:, :h] * torch.sigmoid(x[:, h:])


class DftFeatureConversion(nn.Module):
    """R4: SCNet FeatureConversion (separation.py) with rfft/irfft(dim=3, norm='ortho') as MatMul.
    The inverse weights bins 1, 2, ..., 2, 1 and ignores imag at DC and Nyquist, as pocketfft's irfft."""

    def __init__(self, channels, inverse, T):
        super().__init__()
        self.channels = channels
        self.inverse = inverse
        K = T // 2 + 1
        ang = 2 * np.pi * np.arange(T)[:, None] * np.arange(K)[None, :] / T
        s = 1 / math.sqrt(T)
        if inverse:
            w = np.full(K, 2.0)
            w[0] = 1.0
            w[-1] = 1.0
            self.register_buffer("ar", torch.from_numpy((w[:, None] * np.cos(ang).T * s).astype(np.float32)))
            self.register_buffer("ai", torch.from_numpy((-w[:, None] * np.sin(ang).T * s).astype(np.float32)))
        else:
            self.register_buffer("cr", torch.from_numpy((np.cos(ang) * s).astype(np.float32)))
            self.register_buffer("ci", torch.from_numpy((-np.sin(ang) * s).astype(np.float32)))

    def forward(self, x):
        if self.inverse:
            return x[:, : self.channels // 2] @ self.ar + x[:, self.channels // 2 :] @ self.ai
        return torch.cat([x @ self.cr, x @ self.ci], dim=1)


class ScnetEncoder(nn.Module):
    """SCNet forward (MSST@7c4d8f908b scnet.py:327-375) from the STFT through the encoder: the separation net's
    input and the three skips."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec):
        B, S, Fr, T, _ = spec.shape
        x = spec.permute(0, 1, 4, 2, 3).reshape(B, S * 2, Fr, T)  # channels (s c), as scnet.py:342
        skips = []
        for sd_layer in self.m.encoder:
            x, skip, _, _ = sd_layer(x)
            skips.append(skip)
        return (x, *skips)


class ScnetDualPath(nn.Module):
    """Separation net module i: the dual-path RNN and its feature conversion (rfft or irfft along time)."""

    def __init__(self, model, i):
        super().__init__()
        sep = model.separation_net
        self.dp, self.fc = sep.dp_modules[i], sep.feature_conversion[i]

    def forward(self, x):
        return self.fc(self.dp(x))


class ScnetDecoder(nn.Module):
    """Decoder (fusion with the skips, in reverse order) to the output spectrogram."""

    def __init__(self, model, lens, olens, Fr, T):
        super().__init__()
        self.m, self.lens, self.olens, self.Fr, self.T = model, lens, olens, Fr, T

    def forward(self, x, *skips):
        m = self.m
        for k, (fusion_layer, su_layer) in enumerate(m.decoder):
            j = len(skips) - 1 - k
            x = su_layer(fusion_layer(x, skips[j]), self.lens[j], self.olens[j])
        x = x.view(1, m.dims[0], -1, self.Fr, self.T)
        x = x.reshape(-1, 2, self.Fr, self.T).permute(0, 2, 3, 1)
        return x.reshape(1, len(m.sources), m.audio_channels, self.Fr, self.T, 2)


def scnet_stages(model, spec):
    """SCNet as stages: encoder, one stage per dual-path module (its WebGPU graph gets R7), decoder. Every stage
    run is a GPU sync point: one unrolled graph for the whole net passed 7 GB on WebGPU; one dual-path module
    peaks at ~2 GB. The FFTs become R4 MatMuls (mutates the model)."""
    sep = model.separation_net
    T = spec.shape[3]
    for i, fc in enumerate(sep.feature_conversion):
        sep.feature_conversion[i] = DftFeatureConversion(fc.channels, fc.inverse, T)
    B, S, Fr, _, _ = spec.shape
    x = spec.permute(0, 1, 4, 2, 3).reshape(B, S * 2, Fr, T)
    lens, olens = [], []
    for sd_layer in model.encoder:  # the decoder's static split lengths
        x, _, length, original = sd_layer(x)
        lens.append(length)
        olens.append(original)
    n = len(model.encoder)
    skips = [f"skip{k}" for k in range(n)]
    stages = [Stage("stage_encoder.onnx", ScnetEncoder(model), ["spec"], ["d0", *skips])]
    for i in range(sep.num_layers):
        stages.append(Stage(f"stage_dp{i}.onnx", ScnetDualPath(model, i), [f"d{i}"], [f"d{i + 1}"]))
    stages.append(Stage("stage_decoder.onnx", ScnetDecoder(model, lens, olens, Fr, T), [f"d{sep.num_layers}", *skips], ["spec_out"]))
    return stages


@contextlib.contextmanager
def rewrites():
    """R1 on FusionLayer."""
    saved = scnet_mod.FusionLayer.forward
    scnet_mod.FusionLayer.forward = _fusion_forward
    try:
        yield
    finally:
        scnet_mod.FusionLayer.forward = saved


def build_msst(info):
    """utils/settings.py get_model_from_config, model_type 'scnet': SCNet(**config.model). The vendored scnet.py and
    separation.py (7c4d8f908b) equal MSST's at sabiconv.msst.MSST_COMMIT."""
    return scnet_mod.SCNet(**info.cfg.model)


def build_stages(info, model, audio, spec):
    return scnet_stages(model, spec)


def variants(tmp_dir, stages, trace_args, shapes):
    """R7 dual-path graphs; DirectML and CPU run the stages composed into one graph."""
    for st in stages:
        if isinstance(st.module, ScnetDualPath):  # R7
            st.webgpu_file = st.file.replace(".onnx", ".webgpu.onnx")
            unroll_rnn_graph(os.path.join(tmp_dir, st.file), os.path.join(tmp_dir, st.webgpu_file))
    whole = Stage("model.onnx", None, ["spec"], ["spec_out"])
    compose_chain(tmp_dir, stages, [st.file for st in stages], shapes, None, None, whole.file, whole.inputs, whole.outputs)
    return Plans([(["directml", "cpu"], True, [whole])], pool_factor=WHOLE_POOL_FACTOR)
