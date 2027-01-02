"""BS-Roformer (v1, v2) and Mel-Band Roformer (MSST@2b6f12dfdb; v2: lucidrains BS-RoFormer@87576b9096).

Split into stages (embed; per layer a time and a freq transformer, plus a skip add for skip-connection models;
head) that pass named band-major tensors [bands, frames, dim]; transformer stages leave their row axis free and are
run in slices. Rewrites (the math is the torch forward's):
  R2  Mel scatter_add of band masks as a sum of index_select Gathers (DirectML has no ScatterElements add).
  R3  complex mask multiply written out on the (re, im) axis (ONNX has no complex type).
  R6  band split / mask estimator: per-band Slices and Concats at most 8 wide instead of one 60-way Split/Concat.
  R8  row-sliced stages: per layer a time-transformer graph (rows = bands) and a freq-transformer graph
      (rows = frames) with the row axis free; the runtime picks the slice height for its memory limit.
  R9  time transformers, second graph `stage_timeNN.directml.onnx` (manifest `onnxDirectml`): attention scores
      stored [key, query], so the Softmax runs along axis 2 instead of the last axis. DirectML's softmax over the
      last axis of the [heads, 801, 801] scores is ~2.5x slower (whole attention 9.3 -> 5.0 ms per 6 band rows);
      the WebGPU EP is 3x slower the other way round, so it and CPU keep the usual layout.
  R10 coarse plans: staged, each of the 24 transformer stages uploads and downloads 102 MB per chunk.
      DirectML: `model.directml.onnx`, the whole model, R9 attention (run without graph fusion), in-graph chunks
      shrunk until the estimated live peak (`chain_live`) is at most WHOLE_LIVE_MAX.
      WebGPU: `layerNN.webgpu.onnx`, a layer's time and freq transformer in one graph, chunks sized so every
      tensor stays within the EP's 128 MB buffer cache; embed, skip and head stay the staged graphs.
"""

import contextlib

import torch
from einops import rearrange, repeat
from torch import nn

from sabiconv.mdxc_uvr import BS2, MEL
from sabiconv.rewrites import cat_tree
from sabiconv.stages import Stage, chain_live, compose_chain, export_stage

from bs_roformer import attend as lr_attend_mod  # vendor/lucidrains (BS-Roformer v2), on sys.path via sabiconv
from models.bs_roformer import attend as attend_mod  # vendor/msst

from . import Plans

GEOMETRY = "roformer"
CPU_STAGE_PASS = False
# The whole-model graph's ORT CPU run holds a layer's activations on top of the converter's own memory (the RAM
# watchdog stopped it at 10 GB): coarse plans run end to end only with --verify-plans.
VERIFY_PLANS = False
WHOLE_LIVE_MAX = 1 << 30  # live peak of the whole-model DirectML graph (R10); x5 pool + weights fits ~7 GB
WHOLE_CHUNKS = ((8, 104), (6, 78), (4, 52), (2, 26))  # (bands, frames) per in-graph chunk, coarsest first

rewrites = contextlib.nullcontext


def _attend_keys_first(self, q, k, v):
    """R9: Attend.forward (attend.py:99) with the scores transposed, [.., key, query]: softmax over the keys is
    then along axis -2. Scaling as torch's scaled_dot_product_attention (q and k each by sqrt(scale)) where the
    model uses it."""
    d = q.shape[-1]
    if self.flash:
        if self.scale is not None:
            q = q * (self.scale / d**-0.5)
        s = d**-0.25
        sim = torch.matmul(k * s, (q * s).transpose(-1, -2))
    else:
        sim = torch.matmul(k, q.transpose(-1, -2)) * (self.scale if self.scale is not None else d**-0.5)
    attn = sim.softmax(dim=-2)
    return torch.matmul(v.transpose(-1, -2), attn).transpose(-1, -2)


@contextlib.contextmanager
def attention_keys_first():
    """R9 on MSST's Attend and lucidrains' (BS-Roformer v2; the same math, other CUDA kernel choices)."""
    mods = (attend_mod, lr_attend_mod)
    saved = [m.Attend.forward for m in mods]
    for m in mods:
        m.Attend.forward = _attend_keys_first
    try:
        yield
    finally:
        for m, f in zip(mods, saved):
            m.Attend.forward = f


def band_split_narrow(bs, x):
    """R6: BandSplit.forward (bs_roformer.py:245, mel_band_roformer.py:254) with x.split as one Slice per band."""
    outs, off = [], 0
    for dim_in, to_feature in zip(bs.dim_inputs, bs.to_features):
        outs.append(to_feature(x.narrow(-1, off, dim_in)).unsqueeze(-2))
        off += dim_in
    return cat_tree(outs, -2)


def mask_estimate_narrow(me, x):
    """R6: MaskEstimator.forward (bs_roformer.py:305, mel_band_roformer.py:314) with x.unbind as one select per band."""
    return cat_tree([mlp(x.select(-2, i)) for i, mlp in enumerate(me.to_freqs)], -1)


class RoformerEmbed(nn.Module):
    """BSRoformer / MelBandRoformer forward (MSST@2b6f12dfdb) from the STFT to the band features, band-major
    [bands, frames, dim] (the time transformer's batch layout)."""

    def __init__(self, model, mel):
        super().__init__()
        self.m, self.mel = model, mel

    def forward(self, spec):
        m = self.m
        stft_repr = rearrange(spec, "b s f t c -> b (f s) t c")
        x = stft_repr[:, m.freq_indices] if self.mel else stft_repr
        x = rearrange(x, "b f t c -> b t (f c)")
        return rearrange(band_split_narrow(m.band_split, x), "1 t f d -> f t d")


class RoformerTime(nn.Module):
    """Layer i's time transformer on band rows: [rows, frames, dim] -> same. Rows (bands) are independent.
    BS-Roformer v2 (`residual`): layer 0 also returns its attention values [rows, heads, frames, dim_head], which
    every later layer reads as its value residual (rows independent too)."""

    def __init__(self, model, i, residual=False):
        super().__init__()
        self.t = model.layers[i][-2]
        self.residual, self.first = residual, i == 0

    def forward(self, x, *v):
        if not self.residual:
            return self.t(x)
        y, values = self.t(x, value_residual=v[0] if v else None)
        return (y, values) if self.first else y


class RoformerFreq(nn.Module):
    """Layer i's freq transformer on frame columns: [bands, rows, dim] -> same (the band-major layout, sliced
    along frames). Columns (frames) are independent. v2 value residual: [rows, heads, bands, dim_head]."""

    def __init__(self, model, i, residual=False):
        super().__init__()
        self.t = model.layers[i][-1]
        self.residual, self.first = residual, i == 0

    def forward(self, x, *v):
        if not self.residual:
            return self.t(x.transpose(0, 1)).transpose(0, 1)
        y, values = self.t(x.transpose(0, 1), value_residual=v[0] if v else None)
        y = y.transpose(0, 1)
        return (y, values) if self.first else y


class RoformerSkip(nn.Module):
    """Skip connections before layer i (i > 0): its input plus every earlier layer output, in the original order
    (the input, layer i-1's output, is the last one added)."""

    def forward(self, x, *earlier):
        prev = x
        for s in [*earlier, prev]:
            x = x + s
        return x


class RoformerHead(nn.Module):
    """Final norm, mask estimators and the complex mask multiply on [bands, frames, dim]; output before the
    iSTFT."""

    def __init__(self, model, mel):
        super().__init__()
        self.m, self.mel = model, mel
        if mel:
            # R2: scatter_add(2, freq_indices, masks) as a sum of Gathers. Slot j of output row f reads mask row
            # gather_idx[j, f] (ascending k, the scatter_add order) or the zero pad row K when f has < j+1 bands.
            idx = model.freq_indices.tolist()
            K, F2 = len(idx), int(model.num_bands_per_freq.numel()) * model.audio_channels
            slots = [[] for _ in range(F2)]
            for k, f in enumerate(idx):
                slots[f].append(k)
            g = torch.full((max(len(s) for s in slots), F2), K, dtype=torch.long)
            for f, ks in enumerate(slots):
                for j, k in enumerate(ks):
                    g[j, f] = k
            self.register_buffer("gather_idx", g, persistent=False)

    def forward(self, x, spec):
        m = self.m
        x = rearrange(x, "f t d -> 1 t f d")
        channels = spec.shape[1]
        stft_repr = rearrange(spec, "b s f t c -> b (f s) t c")
        if not self.mel:
            x = m.final_norm(x)
        mask = torch.stack([mask_estimate_narrow(fn, x) for fn in m.mask_estimators], dim=1)
        mask = rearrange(mask, "b n t (f c) -> b n f t c", c=2)
        if self.mel:
            mask = torch.cat([mask, torch.zeros_like(mask[:, :, :1])], dim=2)  # pad row K
            summed = mask.index_select(2, self.gather_idx[0])
            for j in range(1, self.gather_idx.shape[0]):
                summed = summed + mask.index_select(2, self.gather_idx[j])
            denom = repeat(m.num_bands_per_freq, "f -> (f r) 1 1", r=channels).to(mask.dtype)
            mask = summed / denom.clamp(min=1e-8)
        # R3: complex multiply on the (re, im) axis
        s = stft_repr.unsqueeze(1)
        sr, si = s[..., 0], s[..., 1]
        mr, mi = mask[..., 0], mask[..., 1]
        out = torch.stack((sr * mr - si * mi, sr * mi + si * mr), dim=-1)
        return rearrange(out, "b n (f s) t c -> b n s f t c", s=channels)


def roformer_stages(model, mel, bands, frames, residual=False):
    """R8, row-sliced stages: embed, then per layer an optional skip add, the time transformer (sliced along
    bands) and the freq transformer (sliced along frames), then the head; embed, skip and head are independent
    per frame (or element) too. Every stage run is a GPU sync point, and the runtime picks the slice height that
    fits its memory limit: whole, one layer's attention scores and feed-forward hidden are 0.4-1.3 GB each
    (BS-Roformer: 3.6 GB per layer); one band row is ~1/62 of that. `residual` (BS-Roformer v2): layer 0's time
    and freq stages also output their attention values `vt` / `vf`, which every later layer's stages read."""
    if any(len(block) == 3 for block in model.layers):
        raise ValueError("linear-attention Roformers (linear_transformer_depth > 0) are not supported yet")
    n = len(model.layers)
    # spec [1, 2, F, frames, 2]; band-major activations [bands, frames, dim]; spec_out [1, N, 2, F, frames, 2]
    stages = [Stage("stage_embed.onnx", RoformerEmbed(model, mel), ["spec"], ["x0"], rows=(frames, {"spec": 3, "x0": 1}))]
    for i in range(n):
        x = f"x{i}"
        if getattr(model, "skip_connection", False) and i > 0:
            earlier = [f"x{j + 1}" for j in range(i - 1)]
            names = [x, *earlier, f"s{i}"]
            stages.append(Stage(f"stage_skip{i:02d}.onnx", RoformerSkip(), [x, *earlier], [f"s{i}"],
                                rows=(frames, dict.fromkeys(names, 1))))
            x = f"s{i}"
        vt = ["vt"] if residual else []
        vf = ["vf"] if residual else []
        t_in, t_out = ([x], [f"t{i}", *vt]) if i == 0 else ([x, *vt], [f"t{i}"])
        f_in, f_out = ([f"t{i}"], [f"x{i + 1}", *vf]) if i == 0 else ([f"t{i}", *vf], [f"x{i + 1}"])
        stages.append(Stage(f"stage_time{i:02d}.onnx", RoformerTime(model, i, residual), t_in, t_out,
                            rows=(bands, {x: 0, f"t{i}": 0, **dict.fromkeys(vt, 0)}), chunk="time"))
        stages.append(Stage(f"stage_freq{i:02d}.onnx", RoformerFreq(model, i, residual), f_in, f_out,
                            rows=(frames, {f"t{i}": 1, f"x{i + 1}": 1, **dict.fromkeys(vf, 0)}), chunk="freq"))
    stages.append(Stage("stage_head.onnx", RoformerHead(model, mel), [f"x{n}", "spec"], ["spec_out"],
                        rows=(frames, {f"x{n}": 1, "spec": 3, "spec_out": 4})))
    return stages


def build_stages(info, model, audio, spec):
    return roformer_stages(model, info.model_type == MEL, len(model.band_split.to_features), spec.shape[3],
                           residual=info.model_type == BS2)


def variants(tmp_dir, stages, trace_args, shapes):
    """R9 time-stage graphs and the R10 plans. 8 bands / 104 frames per chunk hold 394 MB live; the WebGPU chunks
    keep the widest tensor (6 bands of attention scores, 123 MB) cacheable."""
    for st, args in zip(stages, trace_args):
        if isinstance(st.module, RoformerTime):
            st.directml_file = st.file.replace(".onnx", ".directml.onnx")
            with attention_keys_first():
                export_stage(tmp_dir, st.module, args, st.directml_file, st.inputs, st.outputs, st.rows)
    layers, time_stage = [], None
    for st in stages:
        if isinstance(st.module, RoformerTime):
            time_stage = st
        elif isinstance(st.module, RoformerFreq):
            # v2: layer 0 also passes on vt and vf; later layers also read them
            inputs = time_stage.inputs + [n for n in st.inputs if n not in time_stage.outputs]
            outputs = st.outputs + [n for n in time_stage.outputs if n not in st.inputs]
            layer = Stage(time_stage.file.replace("stage_time", "layer").replace(".onnx", ".webgpu.onnx"),
                          None, inputs, outputs)
            compose_chain(tmp_dir, [time_stage, st], [time_stage.file, st.file], shapes, 6, 128,
                          layer.file, layer.inputs, layer.outputs)
            layers.append(layer)
        else:
            layers.append(st)
    # Composed once the stage memory is known (compose_whole): each compose, fold and measurement of the whole
    # graph costs ~4 GB of RAM on top of the converter's own.
    whole = Stage("model.directml.onnx", None, ["spec"], ["spec_out"])
    # Fused into one DirectML operator the whole graph keeps every temporary (over 7.6 GB).
    return Plans([(["directml"], False, [whole]), (["webgpu"], True, layers)], whole=whole)


def compose_whole(tmp_dir, stages, shapes, whole):
    """The whole-model DirectML graph from the R9 time stages and the other stage graphs. Run unfused, DirectML's
    pool holds ~4.5-5x the graph's live memory (the planner's 5x): in-graph chunks shrink until the estimated live
    peak fits WHOLE_LIVE_MAX (v2's value residuals add 0.3 GB at T 1101). Returns the chunk (bands, frames)."""
    whole_rows = next((r for r in WHOLE_CHUNKS if chain_live(stages, shapes, *r) <= WHOLE_LIVE_MAX), WHOLE_CHUNKS[-1])
    compose_chain(tmp_dir, stages, [st.directml_file or st.file for st in stages], shapes, *whole_rows,
                  whole.file, whole.inputs, whole.outputs)
    return whole_rows
