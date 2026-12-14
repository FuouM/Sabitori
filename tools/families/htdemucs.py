"""Demucs hybrid models (MSST model_type `htdemucs`: MSST@3e6b5011d1 models/demucs4ht.py, `HTDemucs` for `model:
htdemucs`, demucs 4.0.0 `HDemucs` for `model: hdemucs`) as stages: encoder (the CaC spectrogram and the waveform
normalised, both encoder branches; HTDemucs also the transformer's input projection, norm and positional
embeddings), one stage per cross-transformer layer (HTDemucs), decoder (both decoder branches, the outputs
denormalised). The skips are held between stages.

The graph boundary is demucs's `_spec` / `_ispec` (manifest `stft.layout` "demucs", done in Rust) plus the chunk's
waveform: inputs `spec` [1, 2, F, T, 2] (the STFT of `_spec`: the chunk reflect-padded by 3/2 hop (and to a multiple
of the hop), torch.stft centred, normalized, Nyquist dropped, the 2 frames at each end dropped) and `mix` [1, 2, L]
(the chunk, manifest `waveInput`); outputs `spec_out` [1, N, 2, F, T, 2] (what `_mask` turns complex with CaC, as
re/im pairs) and `wave_out` [1, N, 2, L] (the time branch, manifest `waveOutput`). The model's output is
`_ispec(spec_out) + wave_out`. MSST runs these models in its demix "demucs" mode (manifest `chunking` "demucs").

Rewrites (the math is the torch forward's):
  D1  nn.MultiheadAttention (the cross-transformer's self and cross attention) one head at a time: per head the
      scores [Nq, Nk] (HTDemucs at T 474: 3792 x 3792, 57 MB; all 8 heads at once 460 MB, over the WebGPU EP's
      128 MB buffers), the projections as Linear slices of the packed in-projection.
  D2  F.glu (HEncLayer, HDecLayer) as two Slices (R1's reason).
  D3  demucs.utils.unfold (HDemucs' BLSTM frames) as Slices stacked, not as_strided (no ONNX export).
  D4  the input normalisation's mean and std with each mean reduced one axis at a time, axes over BLOCK long in
      blocks (`_mean_std`).
  D5  demucs LocalState (HDemucs' DConv attention) with its einsums as MatMuls, the decay term factored as
      -|t - s| / sqrt(ndecay) * sum_f decay_f q_f (its kernel is that product), the self-reference mask as
      `delta == 0` (torch.eye exports as a bool EyeLike, which ORT CPU lacks).
  D6  nn.GroupNorm with `_mean_from` means per group, in place of R5 (one group: the same order, plus D4's blocks
      on the time branch's 121k-sample rows) and also for GroupNorm(G > 1), which R5 leaves to InstanceNormalization
      (DrumSep's layers 4-5: ORT CPU 94 dB against torch, 114 dB with D6).
  R7  HDemucs (DConv BLSTMs): the encoder's WebGPU graph `stage_encoder.webgpu.onnx` with the LSTMs unrolled.
"""

import contextlib
import math
import os

import torch
import torch.nn.functional as F
from einops import rearrange
from omegaconf import OmegaConf
from torch import nn

from sabiconv import msst
from sabiconv.graph import unroll_rnn_graph
from sabiconv.stages import Stage

import demucs.demucs as demucs_mod  # vendor/demucs, on sys.path via sabiconv
from demucs.hdemucs import HDemucs
from demucs.transformer import create_2d_sin_embedding, create_sin_embedding
from models.demucs4ht import HTDemucs, get_model  # vendor/msst

from . import Plans

CPU_STAGE_PASS = False
VERIFY_PLANS = False
# WebGPU pool factors of the convolution stages (manifest `webgpuPoolFactor`; the planner's 3.5x fell short: htdemucs.th
# WebGPU peak 2.48 GiB > bound 2.31). Guarded single-stage probes, clip20 export of htdemucs.th: vramPeak = 768 MiB
# base + weights + 3.5x live (encoder: 1.81 GB for 281 MB live) and 5.7x live (decoder: 2.30 GB for 258 MB); with margin:
ENCODER_WEBGPU_POOL = 5
DECODER_WEBGPU_POOL = 7
# DirectML's session pools over the stage chain (manifest `stagesPoolFactor`; the planner's 3x fell short on
# htdemucs_6s, hdemucs_mmi and DrumSep): clip20 separate vramPeak = 512 MiB base + weights + f x summed stage live:
# HTDemucs 2.9x (htdemucs.th), 3.1x (htdemucs_6s.th); HDemucs 3.7x (hdemucs_mmi.th, 11 s), 4.9x (model_drumsep.th,
# 40 s: 9.38 GB under a raised cap); with margin, by class and segment (seconds):
DIRECTML_POOL = {("HTDemucs", 11): 4, ("HDemucs", 11): 5, ("HDemucs", 40): 6}


def build_msst(info):
    """utils/settings.py get_model_from_config, model_type 'htdemucs': load_config reads the YAML with
    OmegaConf.load (whose loader takes `1e-3` as a float, PyYAML's as a string), models/demucs4ht.py get_model builds
    `config.model` (htdemucs: HTDemucs, hdemucs: HDemucs)."""
    return get_model(OmegaConf.load(os.path.join(msst.WEIGHTS_DIR, info.config_name)))


def _check(model, chunk):
    """The forward paths this export covers; anything else fails the conversion."""
    if not model.cac or model.wiener_iters != 0:
        raise ValueError("only complex-as-channels models without Wiener filtering are exported")
    if model.hop_length != model.nfft // 4:
        raise ValueError(f"hop {model.hop_length} != nfft / 4")
    if isinstance(model, HTDemucs):
        if model.num_subbands != 1:
            raise ValueError(f"num_subbands {model.num_subbands}")
        if model.use_train_segment and int(model.segment * model.samplerate) != chunk:
            raise ValueError(f"use_train_segment with a training length != chunk {chunk}")
        if model.crosstransformer is None:
            raise ValueError("HTDemucs without a cross-transformer (t_layers 0)")
    elif isinstance(model, HDemucs):
        if not model.hybrid or model.hybrid_old:
            raise ValueError("HDemucs: only hybrid=True, hybrid_old=False")
    else:
        raise ValueError(f"{type(model).__name__} is not exported")
    if any(type(e).__name__ == "MultiWrap" for e in model.encoder):
        raise ValueError("multi_freqs (MultiWrap) is not exported")


def GEOMETRY(model, chunk):
    """demucs `_spec` / `_ispec` (manifest stft `layout` "demucs"); `spec`/`ispec` are the model's own methods."""
    _check(model, chunk)
    return {"n_fft": model.nfft, "hop": model.hop_length, "win": model.nfft, "normalized": True, "window": "hann",
            "pad_right": 0, "drop_nyquist": True, "layout": "demucs", "spec": model._spec, "ispec": model._ispec}


def _time_lengths(model, chunk):
    """lengths_t of the forward: the time branch's length before each time encoder (HEncLayer pads to a multiple of
    the stride, then the strided conv with pad kernel/4 divides it by the stride)."""
    lengths, le = [], chunk
    for tenc in model.tencoder:
        lengths.append(le)
        le = -(-le // tenc.stride)
    return lengths


class Encoder(nn.Module):
    """forward() from `_magnitude` through the encoder loop; HTDemucs also the CrossTransformerEncoder's input side
    (bottom up-projections, norm_in, positional embeddings). Outputs: x, xt (HTDemucs: the transformer tokens),
    mean, std, meant, stdt, the freq skips, the time skips."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec, mix):
        m = self.m
        B, C, Fr, T, _ = spec.shape
        x = spec.permute(0, 1, 4, 2, 3).reshape(B, C * 2, Fr, T)  # _magnitude (cac): view_as_real, channels (c, re/im)
        mean, std = _mean_std(x)
        x = (x - mean) / (1e-5 + std)
        xt = mix
        meant, stdt = _mean_std(xt)
        xt = (xt - meant) / (1e-5 + stdt)
        saved, saved_t = [], []
        for idx, encode in enumerate(m.encoder):
            inject = None
            if idx < len(m.tencoder):
                tenc = m.tencoder[idx]
                xt = tenc(xt)
                if not tenc.empty:
                    saved_t.append(xt)
                else:
                    inject = xt
            x = encode(x, inject)
            if idx == 0 and m.freq_emb is not None:
                frs = torch.arange(x.shape[-2], device=x.device)
                emb = m.freq_emb(frs).t()[None, :, :, None].expand_as(x)
                x = x + m.freq_emb_scale * emb
            saved.append(x)
        if isinstance(m, HTDemucs):
            if m.bottom_channels:
                f = x.shape[2]
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_upsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_upsampler_t(xt)
            ct = m.crosstransformer
            # CrossTransformerEncoder.forward up to its layers; the embeddings as constants (same functions, values)
            B, C, Fr, T1 = x.shape
            pos_emb_2d = rearrange(create_2d_sin_embedding(C, Fr, T1, "cpu", ct.max_period), "b c fr t1 -> b (t1 fr) c")
            x = rearrange(x, "b c fr t1 -> b (t1 fr) c")
            x = ct.norm_in(x)
            x = x + ct.weight_pos_embed * pos_emb_2d.to(x.device)
            B, C, T2 = xt.shape
            xt = rearrange(xt, "b c t2 -> b t2 c")
            if ct.emb != "sin" or ct.sin_random_shift:
                raise ValueError(f"transformer embedding {ct.emb!r} (random shift {ct.sin_random_shift})")
            pos_emb = rearrange(create_sin_embedding(T2, C, shift=0, device="cpu", max_period=ct.max_period), "t2 b c -> b t2 c")
            xt = ct.norm_in_t(xt)
            xt = xt + ct.weight_pos_embed * pos_emb.to(xt.device)
            return (x, xt, mean, std, meant, stdt, *saved, *saved_t)
        return (mean, std, meant, stdt, *saved, *saved_t)  # HDemucs: the decoders start from zeros


BLOCK = 4096  # D4: longest run one ReduceMean sums


def _mean_from(t, axis):
    """D4: t.mean over every axis from `axis` on (keepdim), one axis at a time, last first; an axis longer than BLOCK
    is split into equal blocks first (the mean of their means: the same sum)."""
    for d in range(t.dim() - 1, axis - 1, -1):
        n = t.shape[d]
        if n > BLOCK:
            k = max(k for k in range(1, math.isqrt(n) + 1) if n % k == 0)
            t = t.reshape(*t.shape[:d], n // k, k, *t.shape[d + 1 :]).mean(dim=d + 1).mean(dim=d, keepdim=True)
        else:
            t = t.mean(dim=d, keepdim=True)
    return t


def _mean_std(x):
    """D4: x.mean(dim=(1, ..), keepdim=True) and x.std(dim=(1, ..), keepdim=True) (unbiased) as `_mean_from` means
    (R5's reason: one ORT CPU ReduceMean over the 3.9M spectrogram values lost 67 dB against torch's)."""
    n = math.prod(x.shape[1:])
    m = _mean_from(x, 1)
    xc = x - m
    return m, torch.sqrt(_mean_from(xc * xc, 1) * (n / (n - 1)))


def _groupnorm(self, x):
    """D6: nn.GroupNorm.forward with `_mean_from` means over each group (B, G, C / G, ...): ORT CPU's
    InstanceNormalization (the export of GroupNorm(G > 1)) lost precision on HDemucs' layers 4 and 5."""
    B, C = x.shape[:2]
    g = x.reshape(B, self.num_groups, C // self.num_groups, *x.shape[2:])
    gc = g - _mean_from(g, 2)
    y = (gc / torch.sqrt(_mean_from(gc * gc, 2) + self.eps)).reshape(x.shape)
    shape = (1, -1) + (1,) * (x.dim() - 2)
    return y * self.weight.view(shape) + self.bias.view(shape)


class SelfLayer(nn.Module):
    """One classic CrossTransformerEncoder layer pair (MyTransformerEncoderLayer on each branch)."""

    def __init__(self, model, idx):
        super().__init__()
        self.layer, self.layer_t = model.crosstransformer.layers[idx], model.crosstransformer.layers_t[idx]

    def forward(self, x, xt):
        return self.layer(x), self.layer_t(xt)


class CrossLayer(SelfLayer):
    """One cross layer pair (CrossTransformerEncoderLayer each way)."""

    def forward(self, x, xt):
        return self.layer(x, xt), self.layer_t(xt, x)


class Decoder(nn.Module):
    """HTDemucs: the CrossTransformerEncoder's output side and bottom down-projections; HDemucs: zeros; then the
    decoder loop, the stems denormalised; `spec_out` = `_mask`'s CaC spectrogram as (re, im) pairs, `wave_out` = the
    time branch: the model's output is `_ispec(spec_out) + wave_out`."""

    def __init__(self, model, chunk, T1):
        super().__init__()
        self.m, self.chunk, self.T1 = model, chunk, T1
        self.lengths_t = _time_lengths(model, chunk)

    def forward(self, *args):
        m = self.m
        if isinstance(m, HTDemucs):
            x, xt, *args = args
        mean, std, meant, stdt, *skips = args
        depth = len(m.encoder)
        saved, saved_t = list(skips[:depth]), list(skips[depth:])
        if isinstance(m, HTDemucs):
            x = rearrange(x, "b (t1 fr) c -> b c fr t1", t1=self.T1)
            xt = rearrange(xt, "b t2 c -> b c t2")
            if m.bottom_channels:
                f = x.shape[2]
                x = rearrange(x, "b c f t-> b c (f t)")
                x = m.channel_downsampler(x)
                x = rearrange(x, "b c (f t)-> b c f t", f=f)
                xt = m.channel_downsampler_t(xt)
        else:  # HDemucs.forward: the decoders start from zeros like the last encoder output (the last skip)
            x = torch.zeros_like(saved[-1])
            xt = torch.zeros_like(x)
        lengths_t = list(self.lengths_t)
        T = saved[0].shape[-1]  # every freq-branch length (frames); a time layer after the merge keeps it too
        for idx, decode in enumerate(m.decoder):
            skip = saved.pop(-1)
            x, pre = decode(x, skip, T)
            offset = m.depth - len(m.tdecoder)
            if idx >= offset:
                tdec = m.tdecoder[idx - offset]
                length_t = lengths_t.pop(-1)
                if tdec.empty:
                    pre = pre[:, :, 0]
                    xt, _ = tdec(pre, None, length_t)
                else:
                    xt, _ = tdec(xt, saved_t.pop(-1), length_t)
        B, _, Fq, T = x.shape
        S = len(m.sources)
        x = x.view(B, S, -1, Fq, T)
        x = x * std[:, None] + mean[:, None]
        spec_out = x.view(B, S, -1, 2, Fq, T).permute(0, 1, 2, 4, 5, 3)  # _mask (cac) before view_as_complex
        xt = xt.view(B, S, -1, self.chunk)
        xt = xt * stdt[:, None] + meant[:, None]
        return spec_out, xt


def build_stages(info, model, audio, spec):
    """Encoder, the transformer layers (HTDemucs), decoder."""
    chunk, T1 = audio.shape[-1], spec.shape[3]
    skips = [f"skip{i}" for i in range(len(model.encoder))] + [f"tskip{i}" for i in range(len(model.tencoder)) if not model.tencoder[i].empty]
    norms = ["mean", "std", "meant", "stdt"]
    transformer = isinstance(model, HTDemucs)
    k = model.crosstransformer.num_layers if transformer else 0
    tokens = lambda i: [f"x{i}", f"xt{i}"] if transformer else []  # noqa: E731  (HDemucs: no transformer)
    encoder = Stage("stage_encoder.onnx", Encoder(model), ["spec", "mix"], [*tokens(0), *norms, *skips])
    decoder = Stage("stage_decoder.onnx", Decoder(model, chunk, T1), [*tokens(k), *norms, *skips], ["spec_out", "wave_out"])
    encoder.webgpu_pool_factor, decoder.webgpu_pool_factor = ENCODER_WEBGPU_POOL, DECODER_WEBGPU_POOL
    layers = []
    for i in range(k):
        cls = SelfLayer if i % 2 == model.crosstransformer.classic_parity else CrossLayer
        layers.append(Stage(f"stage_layer{i}.onnx", cls(model, i), tokens(i), tokens(i + 1)))
    return [encoder, *layers, decoder]


def variants(tmp_dir, stages, trace_args, shapes):
    """R7 for the stages with LSTMs (HDemucs' DConv BLSTMs); the stages' measured DirectML pool factor
    (DIRECTML_POOL)."""
    import onnx

    for st in stages:
        if any(n.op_type in ("LSTM", "GRU") for n in onnx.load(os.path.join(tmp_dir, st.file)).graph.node):
            st.webgpu_file = st.file.replace(".onnx", ".webgpu.onnx")
            unroll_rnn_graph(os.path.join(tmp_dir, st.file), os.path.join(tmp_dir, st.webgpu_file))
    m = stages[0].module.m
    return Plans(stages_pool_factor=DIRECTML_POOL[(type(m).__name__, m.segment)])


# ---------------------------------------------------------------- rewrites


def _mha_per_head(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None,
                  average_attn_weights=True, is_causal=False):
    """D1: nn.MultiheadAttention.forward (batch_first, packed in-projection with bias, no masks, no bias_k/v, eval)
    with one head's scores at a time: q, k, v = the in-projection's thirds, per head softmax(q k^T / sqrt(d)) v,
    the heads concatenated, out_proj."""
    if not (self.batch_first and self._qkv_same_embed_dim and self.in_proj_bias is not None and self.bias_k is None
            and not self.add_zero_attn and attn_mask is None and key_padding_mask is None and not is_causal):
        raise ValueError("MultiheadAttention configuration outside D1")
    E, h = self.embed_dim, self.num_heads
    d = E // h
    w, b = self.in_proj_weight, self.in_proj_bias
    q = F.linear(query, w[:E], b[:E])
    k = F.linear(key, w[E : 2 * E], b[E : 2 * E])
    v = F.linear(value, w[2 * E :], b[2 * E :])
    scale = 1.0 / math.sqrt(d)
    heads = []
    for i in range(h):
        s = slice(i * d, (i + 1) * d)
        att = torch.softmax((q[..., s] * scale) @ k[..., s].transpose(-1, -2), dim=-1)
        heads.append(att @ v[..., s])
    return self.out_proj(torch.cat(heads, dim=-1)), None


def _glu_sliced(x, dim=-1):
    """D2: F.glu as Slice + Sigmoid + Mul."""
    h = x.shape[dim] // 2
    return x.narrow(dim, 0, h) * torch.sigmoid(x.narrow(dim, h, h))


def _unfold_sliced(a, kernel_size, stride):
    """D3: demucs.utils.unfold (as_strided frames of `kernel_size` every `stride`, zero-padded to cover the input)
    as Slices stacked on a new second-to-last axis."""
    length = a.shape[-1]
    n_frames = math.ceil(length / stride)
    tgt_length = (n_frames - 1) * stride + kernel_size
    a = F.pad(a, (0, tgt_length - length))
    return torch.stack([a[..., k * stride : k * stride + kernel_size] for k in range(n_frames)], dim=-2)


def _local_state(self, x):
    """D5: demucs.demucs LocalState.forward (nfreqs 0)."""
    if self.nfreqs:
        raise ValueError("LocalState with nfreqs is outside D5")
    B, _, T = x.shape
    heads = self.heads
    indexes = torch.arange(T, device=x.device, dtype=x.dtype)
    delta = indexes[:, None] - indexes[None, :]
    queries = self.query(x).view(B, heads, -1, T)
    keys = self.key(x).view(B, heads, -1, T)
    dots = keys.transpose(-1, -2) @ queries  # einsum("bhct,bhcs->bhts")
    dots = dots / keys.shape[2] ** 0.5
    if self.ndecay:
        decays = torch.arange(1, self.ndecay + 1, device=x.device, dtype=x.dtype)
        decay_q = torch.sigmoid(self.query_decay(x).view(B, heads, -1, T)) / 2
        weighted = (decays.view(1, 1, -1, 1) * decay_q).sum(dim=2, keepdim=True)  # [B, heads, 1, s]
        dots = dots + (-delta.abs() / self.ndecay**0.5) * weighted
    dots = dots.masked_fill(delta == 0, -100)
    weights = torch.softmax(dots, dim=2)
    content = self.content(x).view(B, heads, -1, T)
    result = content @ weights  # einsum("bhts,bhct->bhcs")
    result = result.reshape(B, -1, T)
    return x + self.proj(result)


@contextlib.contextmanager
def rewrites():
    """D1, D2, D3, D5, D6 while tracing and exporting (D6 replaces R5 on GroupNorm, the same math for one group)."""
    saved = (nn.MultiheadAttention.forward, F.glu, demucs_mod.unfold, demucs_mod.LocalState.forward, nn.GroupNorm.forward)
    nn.MultiheadAttention.forward, F.glu, demucs_mod.unfold = _mha_per_head, _glu_sliced, _unfold_sliced
    demucs_mod.LocalState.forward, nn.GroupNorm.forward = _local_state, _groupnorm
    try:
        yield
    finally:
        (nn.MultiheadAttention.forward, F.glu, demucs_mod.unfold, demucs_mod.LocalState.forward,
         nn.GroupNorm.forward) = saved
