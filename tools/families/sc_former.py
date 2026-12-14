"""SC-Former (MSST@3e6b5011d1a1cd827bd755e87604b11e1d659d5c models/sc_former, model_type `sc_former`, deprecated alias
`scnet_roformer`) as stages: encoder; per dual-path layer a GroupNorm, the frequency transformer (rows = frames), a
GroupNorm, the time transformer with its feature conversion (rows = encoded bins); per-source decoders with the
mask multiply.

STFT (GEOMETRY, manifest `stft`): its own, `center: false` after `padLeft` = n_fft - hop zeros, `padRight` to an even
frame count, window `hannInterior` (0.5 * (1 - cos(2 pi (k + 1) / (n + 1)))), no normalization, Nyquist bin dropped
(`dropNyquist`); the iSTFT zero-pads Nyquist, overlap-adds the windowed irfft and divides by the summed squared
window.

Separation tensors pass between stages as [bins, frames, channels] (the time transformer's batch layout); a
GroupNorm(1, C) normalizes over the whole tensor, so it is its own small stage before each row-sliced transformer.

Rewrites (the math is the torch forward's):
  R1  FusionLayer's and the final F.glu(dim=1) as two Slices.
  S1  the rotary pair swap's flip(-1) (a negative-step Slice) as two Slices and a Concat.
  R3  complex mask multiply written out on the (re, im) axis.
  R4  the separation net's rfft/irfft along frames (norm='ortho') as MatMuls with SCNet's DFT matrices.
  R9  transformer stages, second graph `stage_{time,freq}N.directml.onnx`: attention scores stored [key, query]
      (softmax along axis -2), as the Roformers' (DirectML's softmax is slow along the last axis of large
      tensors). The freq stages' plain graph hung DirectML (first probe 12.9 s with TDR resets, the next a
      DEVICE_HUNG); the R9 time stages had proved on it.
  R10 coarse plans: DirectML `model.directml.onnx` (R9 stages) and CPU `model.onnx`, the whole model in one
      graph with in-graph row chunks; WebGPU `dpNN.webgpu.onnx`, one dual-path layer per graph, chunks sized so
      every tensor stays within the EP's 128 MB buffer cache.
"""

import contextlib
import math

import torch
from einops import rearrange
from torch import nn

from sabiconv.stages import Stage, compose_chain, export_stage

from models.sc_former import sc_former as scf_mod  # vendor/msst, on sys.path via sabiconv

from . import Plans
from .scnet import DftFeatureConversion

# Small model (seconds on CPU); after a CUDA stage pass the TorchScript export crashed (access violation in its
# permute symbolic), the same pass on CPU exports cleanly.
CPU_STAGE_PASS = True
VERIFY_PLANS = True  # the whole-model graphs' ORT CPU runs take seconds (~45 MB of weights)
CHUNK_BYTES = 64 << 20  # widest tensor of an in-graph row chunk (coarse graphs), half the WebGPU EP's buffer cache
# DirectML's pool on the unfused whole graph (manifest `poolFactor`): measured 8.5x its live peak (clip20,
# scformer_fp16_musdb_only_sdr_9.0584: vramPeak 2.61 GB = 0.63 GB base and weights + 8.5 x 234 MB), over the
# planner's 4.5x.
WHOLE_POOL_FACTOR = 10


def _hann_interior(n):
    """sc_former.py SCFormer.__init__ window: float64, then float32."""
    return (0.5 * (1 - torch.cos(2 * math.pi * (torch.arange(n, dtype=torch.float64) + 1) / (n + 1)))).float()


def _geometry(model, chunk):
    """SCFormer.forward / stft: frames = ceil(L / hop) + n_fft / hop - 1, made even; pad_left = n_fft - hop,
    pad_right = (frames - 1) * hop + n_fft - pad_left - L."""
    n, hop = model.nfft, model.hop_length
    if not torch.equal(model.window, _hann_interior(n)):
        raise ValueError("SC-Former window is not the interior Hann window")
    frames = math.ceil(chunk / hop) + n // hop - 1
    frames += frames % 2
    pad_left = n - hop
    return {"n_fft": n, "hop": hop, "win": n, "normalized": False, "window": "hannInterior",
            "pad_right": (frames - 1) * hop + n - pad_left - chunk, "pad_mode": "constant",
            "center": False, "pad_left": pad_left, "drop_nyquist": True}


GEOMETRY = _geometry


def build_msst(info):
    """utils/settings.py get_model_from_config, model_type 'sc_former' / 'scnet_roformer': SCFormer(**config.model)."""
    return scf_mod.SCFormer(**dict(info.cfg.model))


def _fusion_forward(self, x, skip=None):
    """R1: FusionLayer.forward (sc_former.py) with F.glu(dim=1) as two Slices."""
    if skip is not None:
        x = x + skip
    x = self.conv(x)
    h = x.shape[1] // 2
    return x[:, :h] * torch.sigmoid(x[:, h:])


def _attention_keys_first(self, x):
    """R9: Attention.forward (sc_former.py) with the scores transposed, [.., key, query], softmax over the keys
    along axis -2; q and k each scaled by sqrt(scale), as the exported scaled_dot_product_attention."""
    x = self.norm(x)
    q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
    if self.rotary_embed is not None:
        q, k = scf_mod.rotate_queries_and_keys_exact(self.rotary_embed, q, k)
    s = self.scale**0.5
    attn = torch.matmul(k * s, (q * s).transpose(-1, -2)).softmax(dim=-2)
    out = torch.matmul(v.transpose(-1, -2), attn).transpose(-1, -2)
    gates = self.to_gates(x)
    out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
    out = rearrange(out, "b h n d -> b n (h d)")
    return self.to_out(out)


@contextlib.contextmanager
def _patched(cls, name, fn):
    saved = getattr(cls, name)
    setattr(cls, name, fn)
    try:
        yield
    finally:
        setattr(cls, name, saved)


def _pair_swap_sliced(t):
    """S1: sc_former.py _pair_swap (rotary pairs (a, b) -> (b, a)) as two Slices and a Concat (pure data
    movement, same values). Its flip(-1) exports as a Slice with step -1 and end -INT64_MAX on the attention's
    q and k; the freq stages that hung DirectML carried it (see R9)."""
    u = t.unflatten(-1, (-1, 2))
    return torch.cat((u[..., 1:2], u[..., 0:1]), dim=-1).flatten(-2)


@contextlib.contextmanager
def rewrites():
    """R1 on FusionLayer, S1 on the rotary pair swap."""
    with _patched(scf_mod.FusionLayer, "forward", _fusion_forward), _patched(scf_mod, "_pair_swap", _pair_swap_sliced):
        yield


class FramesDft(nn.Module):
    """R4: FeatureConversion (rfft or irfft along frames, norm='ortho') on [rows, frames, channels], with
    SCNet's DFT matrices (`DftFeatureConversion`) applied from the left."""

    def __init__(self, channels, inverse, T):
        super().__init__()
        self.channels, self.inverse = channels, inverse
        dft = DftFeatureConversion(channels, inverse, T)
        names = ("ar", "ai") if inverse else ("cr", "ci")
        for n in names:
            self.register_buffer(f"{n}_t", getattr(dft, n).T.contiguous())

    def forward(self, x):
        if self.inverse:
            h = self.channels // 2
            return self.ar_t @ x[..., :h] + self.ai_t @ x[..., h:]
        return torch.cat([self.cr_t @ x, self.ci_t @ x], dim=-1)


class ScfEncoder(nn.Module):
    """SCFormer.forward from the STFT through the encoder: the separation net's input [bins, frames, channels]
    and the skips."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec):
        m = self.m
        B, S, Fr, T, _ = spec.shape
        x = m.first_conv(spec.permute(0, 1, 4, 2, 3).reshape(B, S * 2, Fr, T))  # channels (s, re/im)
        skips = []
        for sd_layer in m.encoder:
            x, skip, _, _ = sd_layer(x)
            skips.append(skip)
        return (x[0].permute(1, 2, 0), *skips)


class ScfNorm(nn.Module):
    """A dual-path GroupNorm(1, C) and the switch of the next path's layout: [a, b, C] -> its transpose
    [b, a, C] and that normalized (the next transformer's input and residual, row axis first)."""

    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, x):
        x = x.transpose(0, 1)
        return x, self.norm(x.permute(2, 0, 1).unsqueeze(0))[0].permute(1, 2, 0)


class ScfFreq(nn.Module):
    """Frequency path of a dual-path layer on frame rows: (x, its norm) [rows, bins, C] -> same."""

    def __init__(self, dp):
        super().__init__()
        self.t = dp.freq_layer

    def forward(self, x, n):
        return self.t(n) + x


class ScfTime(nn.Module):
    """Time path of a dual-path layer and its feature conversion on bin rows: (y, its norm) [rows, frames, C] ->
    [rows, frames', C']."""

    def __init__(self, dp, fc, T):
        super().__init__()
        self.t = dp.time_layer
        self.fc = FramesDft(fc.channels, fc.inverse, T)

    def forward(self, y, n):
        return self.fc(self.t(n) + y)


class ScfDecoder(nn.Module):
    """Per-source decoders (fusion with the skips, in reverse order), the masks and the complex mask multiply:
    spec_out [1, N, 2, F, T, 2]."""

    def __init__(self, model, lens, olens):
        super().__init__()
        self.m, self.lens, self.olens = model, lens, olens

    def forward(self, x, spec, *skips):
        m = self.m
        x = x.permute(2, 0, 1).unsqueeze(0)
        masks = []
        for source in m.sources:
            y = x
            for level, (fusion_layer, su_layer) in enumerate(m.decoders[source]):
                depth = len(skips) - 1 - level
                y = su_layer(fusion_layer(y, skips[depth]), self.lens[depth], self.olens[depth])
            h = y.shape[1] // 2
            masks.append(y[:, :h] * torch.sigmoid(y[:, h:]))  # R1: F.glu(y, dim=1)
        mask = torch.stack(masks, dim=1)
        _, N, _, Fr, T = mask.shape
        mask = mask.view(1, N, m.audio_channels, 2, Fr, T)
        mr, mi = mask[:, :, :, 0], mask[:, :, :, 1]
        s = spec.unsqueeze(1)
        sr, si = s[..., 0], s[..., 1]
        return torch.stack((sr * mr - si * mi, sr * mi + si * mr), dim=-1)  # R3


def build_stages(info, model, audio, spec):
    """Encoder, per layer [freq norm, freq path (rows = frames), time norm, time path + feature conversion (rows =
    bins)], decoder. Mutates nothing. Between layers [bins, frames, C]; the freq path runs [frames, bins, C]."""
    sep = model.separation_net
    B, S, Fr, T, _ = spec.shape
    x = model.first_conv(spec.permute(0, 1, 4, 2, 3).reshape(B, S * 2, Fr, T))
    lens, olens = [], []
    for sd_layer in model.encoder:  # the decoders' static split lengths
        x, _, length, original = sd_layer(x)
        lens.append(length)
        olens.append(original)
    bins = x.shape[2]
    skips = [f"skip{k}" for k in range(len(model.encoder))]
    stages = [Stage("stage_encoder.onnx", ScfEncoder(model), ["spec"], ["x0", *skips])]
    for i in range(sep.num_layers):
        dp = sep.dp_modules[i]
        x, xt, f, y, yt, n = f"x{i}", f"xt{i}", f"f{i}", f"y{i}", f"yt{i}", f"n{i}"
        frames = T if i % 2 == 0 else T // 2 + 1  # odd layers run on the rfft's bins along frames
        stages += [
            Stage(f"stage_fnorm{i}.onnx", ScfNorm(dp.norm_layers[0]), [x], [xt, f]),
            Stage(f"stage_freq{i}.onnx", ScfFreq(dp), [xt, f], [y], rows=(frames, {xt: 0, f: 0, y: 0}), chunk="freq"),
            Stage(f"stage_tnorm{i}.onnx", ScfNorm(dp.norm_layers[1]), [y], [yt, n]),
            Stage(f"stage_time{i}.onnx", ScfTime(dp, sep.feature_conversion[i], T), [yt, n], [f"x{i + 1}"],
                  rows=(bins, {yt: 0, n: 0, f"x{i + 1}": 0}), chunk="time"),
        ]
    stages.append(Stage("stage_decoder.onnx", ScfDecoder(model, lens, olens), [f"x{sep.num_layers}", "spec", *skips],
                        ["spec_out"]))
    return stages


def _chunk_rows(model, st, shapes):
    """In-graph chunk height of a row-sliced transformer stage: the widest tensor of one row (attention scores,
    q/k/v, feed-forward hidden) times the rows within CHUNK_BYTES."""
    sep = model.separation_net
    attn = sep.dp_modules[0].freq_layer.layers[0][0]
    heads, inner = attn.heads, attn.to_qkv.out_features // 3
    _, seq, channels = shapes[st.inputs[0]]  # [rows, sequence, C]
    ff = st.module.t.layers[0][1].net[1].out_features
    widest = 4 * seq * max(heads * seq, 3 * inner, ff, channels)
    return max(1, CHUNK_BYTES // widest)


def variants(tmp_dir, stages, trace_args, shapes):
    """R9 transformer-stage graphs, the R10 plans."""
    model = next(st.module.m for st in stages if isinstance(st.module, ScfEncoder))
    for st, args in zip(stages, trace_args):
        if isinstance(st.module, (ScfTime, ScfFreq)):
            st.directml_file = st.file.replace(".onnx", ".directml.onnx")
            with _patched(scf_mod.Attention, "forward", _attention_keys_first):
                export_stage(tmp_dir, st.module, args, st.directml_file, st.inputs, st.outputs, st.rows)
    sliced = [st for st in stages if st.rows]
    time_rows = min(_chunk_rows(model, st, shapes) for st in sliced if st.chunk == "time")
    freq_rows = min(_chunk_rows(model, st, shapes) for st in sliced if st.chunk == "freq")
    whole = Stage("model.onnx", None, ["spec"], ["spec_out"])
    compose_chain(tmp_dir, stages, [st.file for st in stages], shapes, time_rows, freq_rows, whole.file, whole.inputs,
                  whole.outputs)
    whole_dml = Stage("model.directml.onnx", None, ["spec"], ["spec_out"])
    compose_chain(tmp_dir, stages, [st.directml_file or st.file for st in stages], shapes, time_rows, freq_rows,
                  whole_dml.file, whole_dml.inputs, whole_dml.outputs)
    layers, k = [], 0
    while k < len(stages):
        st = stages[k]
        if isinstance(st.module, ScfNorm) and isinstance(stages[k + 1].module, ScfFreq):
            chain = stages[k : k + 4]
            i = int(chain[3].file[len("stage_time"):-len(".onnx")])
            layer = Stage(f"dp{i:02d}.webgpu.onnx", None, chain[0].inputs, chain[3].outputs)
            compose_chain(tmp_dir, chain, [c.file for c in chain], shapes, _chunk_rows(model, chain[3], shapes),
                          _chunk_rows(model, chain[1], shapes), layer.file, layer.inputs, layer.outputs)
            layers.append(layer)
            k += 4
        else:
            layers.append(st)
            k += 1
    # Fused into one DirectML operator a whole graph keeps every temporary; unfused, as the Roformers'.
    return Plans([(["directml"], False, [whole_dml]), (["cpu"], True, [whole]), (["webgpu"], True, layers)],
                 pool_factor=WHOLE_POOL_FACTOR)
