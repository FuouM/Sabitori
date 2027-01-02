"""MSST's SCNet variants (MSST@3e6b5011d1): `scnet_tran` (SCNet_Tran, the dual-path LSTMs replaced by rotary
transformers) and `scnet_masked` (SCNet with a frequency position embedding, a hann-window STFT, and a mask head:
output = mixture x complex mask). Built on `families/scnet.py`'s stages: its encoder, decoder, R4 DFT feature
conversion, R7 LSTM unroll and composed whole graph; R1 on each variant's own FusionLayer.

scnet_masked: SCNet's stages (encoder with `pos_embed_f`, dual-path modules with R7 WebGPU graphs, decoder with the
mask head and the complex multiply with the input spectrogram, R3) and `model.onnx` for DirectML (unfused) and CPU.

scnet_tran: per dual-path module four stages, as DualPathTran (scnet_tran.py:209) runs it: GroupNorm (whole: its
statistics span C, F and T), the frequency transformer on frame rows (sliced along T), GroupNorm, the time
transformer on band rows plus the module's R4 feature conversion (sliced along F'). Attention runs MSST's Attend
(vendored models/bs_roformer/attend.py; `tran_flash_attn: False` takes its einsum path, the pinned commit's).
  R9  time stages, second graph `stage_dpN_time.directml.onnx`: attention scores stored [key, query] (roformer.py);
      DirectML whole stage 47 -> 39 ms (476 frames), 27.5 -> 23 ms (239 bins).
  R10 DirectML: `model.directml.onnx`, the whole model (R9 time stages) with in-graph row chunks, unfused, its
      measured pool factor in the manifest.
      WebGPU: `dpNN.webgpu.onnx`, one dual-path module per graph, chunks keeping every tensor under the EP's
      128 MB buffer cache; encoder and decoder stay the staged graphs. CPU runs the stages.
"""

import contextlib

import torch
from torch import nn

from sabiconv.stages import Stage, compose_chain, export_stage

from models.scnet import scnet_masked as masked_mod  # vendor/msst, on sys.path via sabiconv
from models.scnet import scnet_tran as tran_mod

from . import Plans, scnet
from .roformer import attention_keys_first

CPU_STAGE_PASS = True  # as SCNet: the trace inputs come from the CPU forward (pocketfft, no cuFFT DC/Nyquist imag)
VERIFY_PLANS = True
WHOLE_CHUNKS = (16, 128)  # DirectML whole graph: (band rows, frame rows) per in-graph chunk
WEBGPU_CHUNKS = (8, 128)  # WebGPU dual-path graphs: 8 band rows of 476-frame scores = 58 MB
# DirectML's pool on the unfused whole graph (manifest `poolFactor`): measured 7.3x its live peak (clip20,
# scnet_tran_sdr_8.9272: vramPeak 3.73 GB = 0.57 GB base and weights + 7.3 x 431 MB), over the planner's 5x.
WHOLE_POOL_FACTOR = 8
# scnet_masked whole graph on DirectML (fused or not, the same peak): the 256-wide XL IHF net measured 9.3x its
# 772 MB live peak (vramPeak 8.17 GB = 0.77 GB base and weights + 7.4 GB; each dual-path stage alone ~0.7 GB above
# base, so the whole graph holds every layer's DirectML allocations). The 128-wide small net: 2.6x (default 5x).
MASKED_POOL_FACTOR = {256: 10}  # dual-path width -> manifest poolFactor


def _scnet_pad(hop, chunk):
    """scnet.py / scnet_masked.py forward: right pad to an even frame count after the STFT."""
    pad = hop - chunk % hop
    if (chunk + pad) // hop % 2 == 0:
        pad += hop
    return pad


def GEOMETRY(model, chunk):
    """scnet_tran: torch.stft without a window (rect); scnet_masked: its periodic hann `window` buffer."""
    c = model.stft_config
    if isinstance(model, masked_mod.SCNet):
        if c["win_length"] != c["n_fft"] or not torch.equal(model.window, torch.hann_window(c["n_fft"])):
            raise ValueError("scnet_masked window is not a full-length periodic hann")
        window = "hann"
    else:
        window = "rect"
    return {"n_fft": c["n_fft"], "hop": c["hop_length"], "win": c["win_length"], "normalized": c["normalized"],
            "window": window, "pad_right": _scnet_pad(c["hop_length"], chunk)}


def build_msst(info):
    """utils/settings.py get_model_from_config: SCNet_Tran(**config.model) / scnet_masked SCNet(**config.model)."""
    cls = tran_mod.SCNet_Tran if info.model_type == "scnet_tran" else masked_mod.SCNet
    return cls(**info.cfg.model)


@contextlib.contextmanager
def rewrites():
    """R1 on both variants' FusionLayer."""
    mods = (masked_mod, tran_mod)
    saved = [m.FusionLayer.forward for m in mods]
    for m in mods:
        m.FusionLayer.forward = scnet._fusion_forward
    try:
        yield
    finally:
        for m, f in zip(mods, saved):
            m.FusionLayer.forward = f


# ---------------------------------------------------------------- scnet_masked


class MaskedEncoder(scnet.ScnetEncoder):
    """scnet_masked.py:362-386: the STFT channels plus `pos_embed_f`, then the encoder."""

    def forward(self, spec):
        B, S, Fr, T, _ = spec.shape
        x = spec.permute(0, 1, 4, 2, 3).reshape(B, S * 2, Fr, T)
        x = x + self.m.pos_embed_f[:, :, :Fr, :]  # Fr = nfft // 2 + 1 = max_f
        skips = []
        for sd_layer in self.m.encoder:
            x, skip, _, _ = sd_layer(x)
            skips.append(skip)
        return (x, *skips)


class MaskedDecoder(nn.Module):
    """scnet_masked.py:398-414: the decoder, the mask head and the complex multiply with the mixture (R3: on the
    (re, im) axis). The mixture of source s, channel c is the input channel c (`x.repeat` then the pairwise
    complex view)."""

    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, x, *skips_spec):
        *skips, spec = skips_spec
        d, m = self.dec, self.dec.m
        for k, (fusion_layer, su_layer) in enumerate(m.decoder):
            j = len(skips) - 1 - k
            x = su_layer(fusion_layer(x, skips[j]), d.lens[j], d.olens[j])
        mask = m.mask_layer(x)
        mask = mask.view(1, m.dims[0], -1, d.Fr, d.T).reshape(-1, 2, d.Fr, d.T).permute(0, 2, 3, 1)
        mask = mask.reshape(1, len(m.sources), m.audio_channels, d.Fr, d.T, 2)
        s = spec.unsqueeze(1)
        sr, si = s[..., 0], s[..., 1]
        mr, mi = mask[..., 0], mask[..., 1]
        return torch.stack((sr * mr - si * mi, sr * mi + si * mr), dim=-1)


# ---------------------------------------------------------------- scnet_tran


# The separation net's tensors are band-major, [F', C, T] (SCNet's [1, C, F', T] with the bands first): the
# time stages' rows are then axis 0, as the converter's R9 check slices them, and the R4 conversion still runs
# on the channel axis 1 and the time axis 2.


class TranEncoder(scnet.ScnetEncoder):
    """SCNet's encoder; the separation net's input band-major."""

    def forward(self, spec):
        x, *skips = super().forward(spec)
        return (x[0].permute(1, 0, 2), *skips)


class TranDecoder(nn.Module):
    """SCNet's decoder from the band-major separation net output."""

    def __init__(self, dec):
        super().__init__()
        self.dec = dec

    def forward(self, x, *skips):
        return self.dec(x.permute(1, 0, 2).unsqueeze(0), *skips)


class TranNorm(nn.Module):
    """A dual-path module's GroupNorm(1, C) over the whole [F', C, T] tensor (as on SCNet's [1, C, F', T]), out
    in the next transformer's batch layout: `freq` [T, F', C] (frames are its rows), else [F', T, C]."""

    def __init__(self, norm, freq):
        super().__init__()
        self.norm, self.freq = norm, freq

    def forward(self, x):
        y = self.norm(x.permute(1, 0, 2).unsqueeze(0))[0]  # [C, F', T]
        return y.permute(2, 1, 0) if self.freq else y.permute(1, 2, 0)


class TranFreq(nn.Module):
    """DualPathTran frequency path (scnet_tran.py:241-246) on frame rows: normalized [rows, F', C], residual
    [F', C, rows] -> residual + freq transformer over F' per frame, [F', C, rows]."""

    def __init__(self, dp):
        super().__init__()
        self.t = dp.freq_layer

    def forward(self, a, x):
        return self.t(a).permute(1, 2, 0) + x


class TranTime(nn.Module):
    """DualPathTran time path (scnet_tran.py:248-254) on band rows: normalized [rows, T, C], residual [rows, C, T]
    -> residual + time transformer over T per band, then the module's feature conversion (R4, along T; bands
    independent): [rows, C', T']."""

    def __init__(self, dp, fc):
        super().__init__()
        self.t, self.fc = dp.time_layer, fc

    def forward(self, g, h):
        return self.fc(self.t(g).transpose(1, 2) + h)


def tran_stages(model, spec):
    """Encoder, per dual-path module norm / freq (rows = frames) / norm / time + feature conversion (rows = bands),
    decoder. The encoder, decoder and R4 conversions are scnet.py's (`scnet_stages`, which mutates the model)."""
    base = scnet.scnet_stages(model, spec)
    encoder, decoder = base[0], base[-1]
    sep = model.separation_net
    T = spec.shape[3]
    Fp = sum(decoder.module.lens[-1])  # bands after the last SD block (globalconv keeps the height)
    stages = [Stage(encoder.file, TranEncoder(model), encoder.inputs, encoder.outputs)]
    for i, (dp, fc) in enumerate(zip(sep.dp_modules, sep.feature_conversion)):
        Ti = T if i % 2 == 0 else T // 2 + 1  # odd modules run on the rfft bins
        d, a, h, g, nxt = f"d{i}", f"a{i}", f"h{i}", f"g{i}", f"d{i + 1}"
        stages += [
            Stage(f"stage_dp{i}_norm0.onnx", TranNorm(dp.norm_layers[0], True), [d], [a]),
            Stage(f"stage_dp{i}_freq.onnx", TranFreq(dp), [a, d], [h], rows=(Ti, {a: 0, d: 2, h: 2}), chunk="freq"),
            Stage(f"stage_dp{i}_norm1.onnx", TranNorm(dp.norm_layers[1], False), [h], [g]),
            Stage(f"stage_dp{i}_time.onnx", TranTime(dp, fc), [g, h], [nxt], rows=(Fp, {g: 0, h: 0, nxt: 0}), chunk="time"),
        ]
    stages.append(Stage(decoder.file, TranDecoder(decoder.module), decoder.inputs, decoder.outputs))
    return stages


def build_stages(info, model, audio, spec):
    if info.model_type == "scnet_tran":
        return tran_stages(model, spec)
    stages = scnet.scnet_stages(model, spec)
    stages[0].module = MaskedEncoder(model)
    dec = stages[-1]
    stages[-1] = Stage(dec.file, MaskedDecoder(dec.module), [*dec.inputs, "spec"], dec.outputs)
    return stages


def variants(tmp_dir, stages, trace_args, shapes):
    if not any(isinstance(st.module, TranTime) for st in stages):
        # scnet.py's R7 graphs and whole graph, run unfused, with the measured pool factor of the 256-wide nets.
        plans = scnet.variants(tmp_dir, stages, trace_args, shapes)
        width = stages[1].module.dp.d_model
        return Plans([(backends, False, chain) for backends, _, chain in plans.plans],
                     MASKED_POOL_FACTOR.get(width, plans.pool_factor), plans.whole)
    for st, args in zip(stages, trace_args):
        if isinstance(st.module, TranTime):  # R9
            st.directml_file = st.file.replace(".onnx", ".directml.onnx")
            with attention_keys_first():
                export_stage(tmp_dir, st.module, args, st.directml_file, st.inputs, st.outputs, st.rows)
    whole = Stage("model.directml.onnx", None, ["spec"], ["spec_out"])
    compose_chain(tmp_dir, stages, [st.directml_file or st.file for st in stages], shapes, *WHOLE_CHUNKS,
                  whole.file, whole.inputs, whole.outputs)
    webgpu = [stages[0]]
    for k in range(1, len(stages) - 1, 4):
        chain = stages[k : k + 4]
        i = k // 4
        layer = Stage(f"dp{i:02d}.webgpu.onnx", None, chain[0].inputs, chain[-1].outputs)
        compose_chain(tmp_dir, chain, [st.file for st in chain], shapes, *WEBGPU_CHUNKS, layer.file, layer.inputs,
                      layer.outputs)
        webgpu.append(layer)
    webgpu.append(stages[-1])
    return Plans([(["directml"], False, [whole]), (["webgpu"], True, webgpu)], pool_factor=WHOLE_POOL_FACTOR)
