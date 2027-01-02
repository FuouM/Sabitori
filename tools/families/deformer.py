"""DeFormer (Meta, facebookresearch/DeFormer at sabiconv.deformer.DEFORMER_COMMIT; `convert.py --deformer`) as stages:

    encoder                 whole: STFT -> latent and skips, all [Fr, T, C]
    per De-Mix layer
      stage_timeN           rows = Fr: joint attention of the K slots along time (layer 0 first expands the latent)
      stage_freqN           rows = T: joint attention along frequency, the MLP (the last layer then contracts)
    per decoder level
      stage_fuseN           rows = Fr: joint attention of decoder stream and skip along time, MLP, projection
      stage_upN             rows = T: band-split transposed convolutions (kernel 1 along time); the last level has one
                            set per slot and writes the spectrogram

Between stages the K slot streams are one tensor [Fr, K, T, C]: the time and fusion stages cut it on axis 0, the
frequency and up-sampling stages on axis 2. It is large (DeFormer-M: 1.2 GB), so no stage holds it whole and the
runtime keeps it on the host.

Upstream runs bf16 autocast on CUDA and fp32 on CPU; the graphs are the fp32 path.

Rewrites (the math is the torch forward's):
  R1/R5/R6  shared ones: F.glu in the gated convolutions as two Slices, GroupNorm, Concat trees.
  D1  attention scores in chunks of queries, at most SCORES_MAX bytes per row: K joint streams make sequences of
      ~2100 tokens, whose scores alone are 209 MB per row (12 heads, DeFormer-M). Each query's softmax is its own, so
      the values are the same.
  D2  the rotary cos/sin tables as constants; upstream computes them from the ids in every call.
  R9  second graph `*.directml.onnx` of every attention stage: scores stored [key, query] (families/roformer.py).

DirectML runs the frequency stages unfused (`directmlUnfused`): fused, the Roformers' and BS-Mamba2's frequency
transformers of the same form (cut on an inner axis, ending in a Transpose back to it) hung the GPU.

No coarse plan (R10): not measured on a GPU yet. One that keeps the slot tensor on the device holds it at least twice
(input and output of a layer: 2.4 GB live for DeFormer-M).
"""

import contextlib
import math

import torch
from torch import nn

from sabiconv import deformer as src
from sabiconv.rewrites import cat_tree
from sabiconv.stages import Stage, export_stage

from . import Plans

src.source()
from deformer.model import layers as layers_mod  # noqa: E402  upstream, on sys.path via source()
from deformer.model import sparse as sparse_mod  # noqa: E402

CPU_STAGE_PASS = True  # one chunk's stage tensors (two of 1.2 GB) plus the model leave no room on smaller GPUs
PASS_ROWS = 4  # untraced (the stage pass), row-sliced stages run on this many rows only
VERIFY_PLANS = False
SCORES_MAX = 8 << 20  # D1: attention scores of one query chunk, bytes per row

_keys_first = False  # R9, set while the DirectML graphs are exported


def GEOMETRY(model, chunk):
    """DeFormer._stft: torch.stft (centred, reflect) with a rectangular window, normalized, after right padding."""
    c = model.cfg
    return {"n_fft": c.nfft, "hop": c.hop_size, "win": c.nfft, "normalized": True, "window": "rect",
            "pad_right": c.stft_padding()}


def _gated_conv_forward(self, x):
    """R1: GatedConvLayer.forward (sparse.py) with F.glu(dim=1) as two Slices."""
    h = self.expand(self.norm_in(x))
    n = h.shape[1] // 2
    h = self.norm_hidden(self.depthwise(h[:, :n] * torch.sigmoid(h[:, n:])))
    return self.project(h * torch.sigmoid(h))


def _attention_forward(self, x, ids):
    """D1, D2, R9: JointAttention.forward (layers.py). Untraced (the stage pass) it takes torch's
    fused attention, as upstream."""
    B, L, C = x.shape
    q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    cos, sin = self.sabitori_rope
    cos, sin = cos.to(x.device), sin.to(x.device)
    q = self.rope.rotate(self.q_norm(q), cos, sin)
    k = self.rope.rotate(self.k_norm(k), cos, sin)
    if not torch.jit.is_tracing():
        o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out(o.transpose(1, 2).reshape(B, L, C))
    s = self.head_dim**-0.25
    L = int(L)
    step = max(1, SCORES_MAX // (4 * self.num_heads * L))
    q, k = q * s, k * s
    keys, values = (k, v.transpose(-1, -2)) if _keys_first else (k.transpose(-1, -2), v)
    outs = []
    for i in range(0, L, step):
        qi = q.narrow(2, i, min(step, L - i))
        if _keys_first:
            outs.append(values @ (keys @ qi.transpose(-1, -2)).softmax(dim=-2))
        else:
            outs.append((qi @ keys).softmax(dim=-1) @ values)
    o = cat_tree(outs, -1).permute(0, 3, 1, 2) if _keys_first else cat_tree(outs, -2).transpose(1, 2)
    return self.out(o.reshape(B, L, C))


@contextlib.contextmanager
def rewrites():
    saved = layers_mod.JointAttention.forward, sparse_mod.GatedConvLayer.forward
    layers_mod.JointAttention.forward = _attention_forward
    sparse_mod.GatedConvLayer.forward = _gated_conv_forward
    try:
        yield
    finally:
        layers_mod.JointAttention.forward, sparse_mod.GatedConvLayer.forward = saved


@contextlib.contextmanager
def _directml_attention():
    global _keys_first
    _keys_first = True
    try:
        yield
    finally:
        _keys_first = False


class Encoder(nn.Module):
    """DeFormer.forward from the STFT to the latent and the per-level skips."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec):
        _, S, F, T, _ = spec.shape
        latent, levels = self.m._encode(spec.permute(0, 1, 4, 2, 3).reshape(1, 2 * S, F, T))
        return tuple(x[0].permute(1, 2, 0) for x in (latent, *(skip for skip, _, _ in levels)))


class Rows(nn.Module):
    """A row-sliced stage: `run` on rows of any height. Untraced, on the first PASS_ROWS rows, repeated to the full
    height: the stage pass only gives later stages something of the right shape to be traced on, and on every row it
    needs 9 GB (DeFormer S) and minutes."""

    IN_AXES, OUT_AXIS = (0,), 0  # the row axis of each input and of the output

    def forward(self, *xs):
        rows = xs[0].shape[self.IN_AXES[0]]
        if torch.jit.is_tracing() or rows <= PASS_ROWS:
            return self.run(*xs)
        y = self.run(*(x.narrow(axis, 0, PASS_ROWS) for x, axis in zip(xs, self.IN_AXES)))
        return y.index_select(self.OUT_AXIS, torch.arange(rows, device=y.device) % PASS_ROWS)


class DemixTime(Rows):
    """AxialJointBlock's time attention on [rows, K, T, C]; layer 0 takes the latent [rows, T, C'] and first runs
    DeMixBottleneck's expansion into slots."""

    def __init__(self, bottleneck, i):
        super().__init__()
        self.b, self.attn, self.first = bottleneck, bottleneck.blocks[i].time_attn, i == 0

    def run(self, x):
        if self.first:
            _, T, _ = x.shape
            x = self.b.expand(x).view(-1, T, self.b.n_slots, self.b.width).permute(0, 2, 1, 3)
            x = x + self.b.embed[:, 0]  # [K, 1, 1, width] -> [K, 1, width]
        _, K, T, C = x.shape
        return self.attn(x.reshape(-1, K * T, C)).view(-1, K, T, C)


class DemixFreq(Rows):
    """AxialJointBlock's frequency attention and MLP on [Fr, K, rows, C]; the last layer also runs
    DeMixBottleneck's contraction and per-slot affine."""

    IN_AXES, OUT_AXIS = (2,), 2

    def __init__(self, bottleneck, i):
        super().__init__()
        block = bottleneck.blocks[i]
        self.b, self.attn, self.mlp, self.last = bottleneck, block.freq_attn, block.mlp, i == len(bottleneck.blocks) - 1

    def run(self, x):
        Fr, K, _, C = x.shape
        h = self.attn(x.permute(2, 1, 0, 3).reshape(-1, K * Fr, C))
        h = self.mlp(h).view(-1, K, Fr, C)
        if self.last:
            h = self.b.contract(h) * self.b.affine_scale[:, 0] + self.b.affine_shift[:, 0]
        return h.permute(2, 1, 0, 3)


class DemixFreqLast(DemixFreq):
    """The last layer's: its own kind for the stage memory measurement (sabiconv.memory.Measured)."""


class Fuse(Rows):
    """JointFusionLayer on [rows, K, T, C] and the level's skip [rows, T, C], the same for every slot."""

    IN_AXES = (0, 0)

    def __init__(self, fusion):
        super().__init__()
        self.f = fusion

    def run(self, x, skip):
        _, K, T, C = x.shape
        h = torch.cat([x, skip.unsqueeze(1).expand(-1, K, -1, -1)], dim=2).reshape(-1, 2 * T, C)
        h = self.f.mlp(self.f.attn(h))
        return self.f.proj(torch.cat([h[:, :T], h[:, T:]], dim=-1)).view(-1, K, T, C)


class Up(Rows):
    """BandSplitUp, shared by the slots, on [Fr', K, rows, C'] -> [Fr, K, rows, C]."""

    IN_AXES, OUT_AXIS = (2,), 2

    def __init__(self, up, sizes, sizes_out):
        super().__init__()
        self.up, self.sizes, self.sizes_out = up, sizes, sizes_out

    def run(self, x):
        return self.up(x.permute(1, 3, 0, 2), self.sizes, self.sizes_out).permute(2, 0, 3, 1)


class Readout(Rows):
    """PerSlotReadout, one BandSplitUp per slot, to the output spectrogram [1, K, 2, F, rows, 2]."""

    IN_AXES, OUT_AXIS = (2,), 4

    def __init__(self, readout, sizes, sizes_out, channels):
        super().__init__()
        self.slots, self.sizes, self.sizes_out, self.channels = readout.slots, sizes, sizes_out, channels

    def run(self, x):
        outs = [up(x[:, k : k + 1].permute(1, 3, 0, 2), self.sizes, self.sizes_out) for k, up in enumerate(self.slots)]
        y = cat_tree(outs, 0)  # [K, 2 * channels, F, rows]
        return y.view(len(self.slots), self.channels, 2, sum(self.sizes_out), -1).permute(0, 1, 3, 4, 2).unsqueeze(0)


def build_stages(info, model, audio, spec):
    cfg = model.cfg
    for m in model.modules():  # D2
        if isinstance(m, layers_mod.ResidualAttention):
            m.attn.sabitori_rope = m.attn.rope(m.ids)
    # Fr and band split of every level, top first: (after, before)
    sizes, n_freq = [], cfg.nfft // 2 + 1
    for _ in model.encoder:
        before = sparse_mod.band_sizes(n_freq, cfg.band_ratios)
        after = [sparse_mod.downsampled_size(n, b.stride, b.kernel) for n, b in zip(before, cfg.bands)]
        sizes.append((after, before))
        n_freq = sum(after)
    Fr, T = cfg.latent_shape()
    assert (Fr, T) == (n_freq, spec.shape[3]), (Fr, T, n_freq, spec.shape)

    skips = [f"skip{i}" for i in range(len(sizes))]
    stages = [Stage("stage_encoder.onnx", Encoder(model), ["spec"], ["latent", *skips])]
    x, n_layers = "latent", len(model.bottleneck.blocks)
    for i in range(n_layers):
        h, y = f"h{i}", f"x{i + 1}"
        stages.append(Stage(f"stage_time{i}.onnx", DemixTime(model.bottleneck, i), [x], [h], rows=(Fr, {x: 0, h: 0})))
        freq_cls = DemixFreqLast if i == n_layers - 1 else DemixFreq
        freq = Stage(f"stage_freq{i}.onnx", freq_cls(model.bottleneck, i), [h], [y], rows=(T, {h: 2, y: 2}))
        freq.directml_unfused = True
        stages.append(freq)
        x = y
    for i, (fusion, up) in enumerate(zip(model.fusions, model.upsamplers)):
        level = len(sizes) - 1 - i
        skip, f, y, last = skips[level], f"f{i}", f"u{i}", level == 0
        stages.append(Stage(f"stage_fuse{i}.onnx", Fuse(fusion), [x, skip], [f],
                            rows=(sum(sizes[level][0]), {x: 0, skip: 0, f: 0})))
        if last:
            stages.append(Stage(f"stage_up{i}.onnx", Readout(up, *sizes[level], cfg.audio_channels), [f], ["spec_out"],
                                rows=(T, {f: 2, "spec_out": 4})))
        else:
            stages.append(Stage(f"stage_up{i}.onnx", Up(up, *sizes[level]), [f], [y], rows=(T, {f: 2, y: 2})))
        x = y
    return stages


def variants(tmp_dir, stages, trace_args, shapes):
    """R9 graphs of the attention stages."""
    for st, args in zip(stages, trace_args):
        if isinstance(st.module, (DemixTime, DemixFreq, Fuse)):
            st.directml_file = st.file.replace(".onnx", ".directml.onnx")
            with _directml_attention():
                export_stage(tmp_dir, st.module, args, st.directml_file, st.inputs, st.outputs, st.rows)
    return Plans()
