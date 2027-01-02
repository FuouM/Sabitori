"""MSST's BS-Roformer (`bs_roformer`, incl. PoPE attention), BS-Conformer (`bs_conformer`) and Mel-Band Roformer
(`mel_band_roformer`, incl. PoPE) at the pinned MSST commit (`sabiconv.msst.MSST_COMMIT`, vendored as
`models/bs_roformer/bs_roformer_msst.py`, `bs_conformer.py` and `mel_band_roformer_msst.py`).

The stages are the Roformer family's (`families/roformer.py`: embed, per layer a row-sliced time and freq stage,
head; R6, R8, R9, R10); the Conformer blocks (macaron feed-forwards, attention, the depthwise Conv1d k31 + BatchNorm +
GLU + SiLU conv module) run inside the same time/freq stages, along the stage's sequence axis, rows independent.
Rewrites on top of roformer.py's:
  P1  PoPE attention (lucidrains PoPE-pytorch `flash_attn_with_pope`, non-fused path) written out in plain ops:
      Softplus magnitudes, the polar rotation, MatMul, Softmax. q and k are rotated into [cos | sin] halves
      instead of interleaved pairs: the same dot products. The DirectML time stages, and with PoPE the freq
      stages too (see `variants`), store the scores [key, query] as R9 does.
  P2  rotation tables as initializers: PoPE's and rotary_embedding_torch's cos/sin per position are computed once
      (buffers of the converter's Attention modules) instead of per run from positions (Einsum, or Slice of the
      rotary cache, then Cos/Sin). Constant subgraphs inside R10's in-graph chunks are folded once per chunk:
      the PolarFormer export was 7.8 GB with them (a 505 MB WebGPU layer graph), 0.6 GB without.
  Z1  `zero_dc`: the head zeroes the DC bin of every output spectrum, as MSST does before its iSTFT (BS and Mel).
Mel-Band: roformer.py's mel embed (freq_indices gather) and head (R2 mask averaging, no final norm).
WebGPU layer graphs: the time attention scores at MSST's chunk (T 1723: 95 MB per band row) set the in-graph band
chunk so every tensor stays within the EP's 128 MB buffer cache.
"""

import contextlib
import sys

import torch
import torch.nn.functional as F
from einops import rearrange

from sabiconv.stages import Stage, compose_chain, export_stage

from rotary_embedding_torch.rotary_embedding_torch import rotate_half

from models.bs_roformer import (attend_msst, bs_conformer, bs_roformer_msst,  # vendor/msst @ MSST_COMMIT
                                mel_band_roformer_msst)

from . import Plans
from .roformer import (RoformerFreq, RoformerHead, RoformerTime, _attend_keys_first, compose_whole,  # noqa: F401
                       roformer_stages)

GEOMETRY = "roformer"
CPU_STAGE_PASS = False
VERIFY_PLANS = False  # roformer.py: the whole-model graph's ORT CPU run needs more RAM than the watchdog allows
WEBGPU_TENSOR_MAX = 128 << 20  # the WebGPU EP's buffer cache limit
FREQ_ROWS = 128  # frames per in-graph freq chunk of the WebGPU layer graphs (62 bands: tensors of a few 10 MB)
STAGE_PASS_SCORES = 512 << 20  # attention scores per time-stage call in the stage pass (whole: 5.9 GB at T 1723)
# DirectML pool of the unfused whole-model graph per byte of its live memory: the planner's 5x fell short on the
# small Mel-Band Roformers at T 201 (on top of the runtime base and weights, measured: ep_53, dim 64, 83 MB live:
# 5.46x; ep_38, dim 128, 89 MB live: 5.82x; MelBandRoformer.ckpt, dim 384, T 801, 490 MB live: 3.99x)
WHOLE_POOL_FACTOR = 7
# WebGPU pool of one layer graph's run (manifest `webgpuPoolFactor`): the planner's 3.5x fell short on
# model_mel_band_roformer_experimental_ep_48 (n_fft 4096, T 401, 317 MB live per layer run: bound 2.31 GB, peak
# 2.45 GB, ~3.95x); 4 would leave 18 MB of margin
LAYER_WEBGPU_POOL_FACTOR = 5

_keys_first = False  # P1 in the R9 layout, while `attention_keys_first` is active
# bs_roformer.py / mel_band_roformer.py Attention.forward (the same code, each module's own PoPE import)
_attention_forwards = {c: c.forward for c in (bs_roformer_msst.Attention, mel_band_roformer_msst.Attention)}


def _attention_row_chunks(self, x):
    """bs_roformer.py / mel_band_roformer.py Attention.forward on chunks of its batch rows (bands or frames,
    independent): the same values to float rounding, less memory. With PoPE, flash_attn_with_pope's q/k (cos | sin,
    128 wide) and v (64) differ in width, so torch's CPU scaled_dot_product_attention takes its math kernel and holds
    the whole scores (5.9 GB at T 1723, ~15-19 GB with the softmax copies): the converter's CPU torch reference runs it
    in chunks of STAGE_PASS_SCORES."""
    n = x.shape[-2]
    rows = max(1, STAGE_PASS_SCORES // (self.heads * n * n * 4))
    forward = _attention_forwards[type(self)]
    if self.pope_embed is None or torch.jit.is_tracing() or x.shape[0] <= rows:
        return forward(self, x)
    return torch.cat([forward(self, c) for c in x.split(rows)])


def _rotation_tables(attn, n, device):
    """P2: the rotation tables of one Attention module for sequence length n, computed once and kept as its
    buffers (persistent: the exporter turns only state_dict tensors into initializers, the rest into a Constant
    node per use). PoPE: cos/sin of the position angles [n, d] and of the clamped key bias [h, 1, d] (the key
    angles, position + bias, are applied with the angle-sum identity instead of as [h, n, d] tables, 7 MB per
    graph at T 1723). Rotary: cos/sin of rotary_embedding_torch's angles [n, d] (rotate_queries_or_keys)."""
    if n != getattr(attn, "rotation_n", None):
        with torch.no_grad():
            pope = getattr(attn, "pope_embed", None)
            if pope is not None:
                freqs, bias = pope(n)
                bias = bias.unsqueeze(1)
                tables = (freqs.cos(), freqs.sin(), bias.cos(), bias.sin())
            else:
                r = attn.rotary_embed
                freqs = r.forward(r.get_seq_pos(n, device=device, dtype=torch.float32), seq_len=n)
                tables = (freqs.cos(), freqs.sin())
            for i, t in enumerate(tables):
                attn.register_buffer(f"rotation{i}", t.to(device))
        attn.rotation_n, attn.rotation_count = n, len(tables)
    return [getattr(attn, f"rotation{i}") for i in range(attn.rotation_count)]


def _attention_export(self, x):
    """bs_roformer.py / bs_conformer.py Attention.forward with P1 (PoPE: flash_attn_with_pope's non-fused path,
    PoPE-pytorch attention.py apply_pope_to_qk, then scaled_dot_product_attention at `softmax_scale`) and P2
    (rotary: apply_rotary_emb with the whole head rotated at scale 1, t * cos + rotate_half(t) * sin)."""
    pope = getattr(self, "pope_embed", None)  # the constructors set PoPE or rotary, never neither
    x = self.norm(x)
    q, k, v = rearrange(self.to_qkv(x), "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.heads)
    tables = _rotation_tables(self, int(q.shape[-2]), q.device)
    if pope is None:
        cos, sin = tables
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = self.attend(q, k, v)
    else:
        cos, sin, bias_cos, bias_sin = tables
        q, k = F.softplus(q), F.softplus(k)
        q = torch.cat((q * cos, q * sin), dim=-1)
        # k at angle (position + bias): cos(a + b) = cos a cos b - sin a sin b, sin(a + b) = sin a cos b + cos a sin b
        kc, ks = k * bias_cos, k * bias_sin
        k = torch.cat((kc * cos - ks * sin, ks * cos + kc * sin), dim=-1)
        if _keys_first:
            attn = (torch.matmul(k, q.transpose(-1, -2)) * self.scale).softmax(dim=-2)
            out = torch.matmul(v.transpose(-1, -2), attn).transpose(-1, -2)
        else:
            attn = (torch.matmul(q, k.transpose(-1, -2)) * self.scale).softmax(dim=-1)
            out = torch.matmul(attn, v)
    gates = self.to_gates(x)
    out = out * rearrange(gates, "b n h -> b h n 1").sigmoid()
    return self.to_out(rearrange(out, "b h n d -> b n (h d)"))


@contextlib.contextmanager
def rewrites():
    """P1 and P2 while tracing and exporting."""
    classes = (bs_roformer_msst.Attention, bs_conformer.Attention, mel_band_roformer_msst.Attention)
    saved = [c.forward for c in classes]
    for c in classes:
        c.forward = _attention_export
    try:
        yield
    finally:
        for c, f in zip(classes, saved):
            c.forward = f


@contextlib.contextmanager
def attention_keys_first():
    """R9 on attend_msst's Attend (rotary attention, BS-Conformer) and on P1."""
    global _keys_first
    saved = attend_msst.Attend.forward
    attend_msst.Attend.forward, _keys_first = _attend_keys_first, True
    try:
        yield
    finally:
        attend_msst.Attend.forward, _keys_first = saved, False


def build_msst(info):
    """utils/settings.py get_model_from_config: BSRoformer / BSConformer / MelBandRoformer(**config.model). `sage_attention` left
    MSST before the pinned commit; `false` (the plain Attend path that remains) is dropped, as the golden does."""
    kwargs = dict(info.cfg.model)
    if kwargs.pop("sage_attention", False):
        raise SystemExit(f"{info.name}: sage_attention is true; MSST {info.model_type} no longer has it")
    cls = {"bs_roformer": bs_roformer_msst.BSRoformer, "bs_conformer": bs_conformer.BSConformer,
           "mel_band_roformer": mel_band_roformer_msst.MelBandRoformer}[info.model_type]
    for c in _attention_forwards:
        c.forward = _attention_row_chunks  # memory only, for the CPU torch reference
    # Attend prints its CUDA kernel choice; the converter's stdout is its JSON report
    with contextlib.redirect_stdout(sys.stderr):
        return cls(**kwargs)


class ChunkedTime(RoformerTime):
    """roformer.py's time stage; the stage pass (not a trace) runs it on band chunks whose attention scores stay
    within STAGE_PASS_SCORES (bands are independent: the same values)."""

    def __init__(self, model, i, rows):
        super().__init__(model, i)
        self.rows = rows

    def forward(self, x):
        if torch.jit.is_tracing() or x.shape[0] <= self.rows:
            return super().forward(x)
        return torch.cat([super(ChunkedTime, self).forward(c) for c in x.split(self.rows)])


class MsstHead(RoformerHead):
    """roformer.py's head (BS: final norm, mask estimators, complex multiply; Mel: mask averaging) plus Z1:
    `stft_repr[:, 0] = 0.` (bs_roformer.py / bs_conformer.py / mel_band_roformer.py forward, `zero_dc`) on
    spec_out [1, N, S, F, T, 2]."""

    def forward(self, x, spec):
        out = super().forward(x, spec)
        if self.m.zero_dc:
            out = torch.cat((torch.zeros_like(out[:, :, :, :1]), out[:, :, :, 1:]), dim=3)
        return out


def build_stages(info, model, audio, spec):
    frames = spec.shape[3]
    heads = next(m.heads for m in model.modules() if hasattr(m, "to_gates"))
    rows = max(1, STAGE_PASS_SCORES // (heads * frames * frames * 4))
    mel = info.model_type == "mel_band_roformer"
    stages = roformer_stages(model, mel, len(model.band_split.to_features), frames)
    for st in stages:
        if isinstance(st.module, RoformerTime):
            st.module = ChunkedTime(model, int(st.file[len("stage_time"):-len(".onnx")]), rows)
    stages[-1].module = MsstHead(model, mel)
    return stages


def variants(tmp_dir, stages, trace_args, shapes):
    """R9 time-stage graphs (DirectML). The freq stages run unfused on DirectML (`directml_unfused`): fused, DirectML
    hangs the GPU on them (device hung, driver TDR; PoPE, keys-first PoPE scores and MelBandRoformer.ckpt's rotary
    stage_freq00 at 8 rows all hung), unfused they run in ~1.5 ms at 8 rows. The R10
    plans: the whole model on DirectML (compose_whole, from the DirectML variants, unfused), one graph per layer on
    WebGPU with in-graph band chunks small enough for the time attention scores."""
    for st, args in zip(stages, trace_args):
        if isinstance(st.module, RoformerTime):
            st.directml_file = st.file.replace(".onnx", ".directml.onnx")
            with attention_keys_first():
                export_stage(tmp_dir, st.module, args, st.directml_file, st.inputs, st.outputs, st.rows)
        elif isinstance(st.module, RoformerFreq):
            st.directml_unfused = True
    heads = next(m.heads for m in stages[0].module.m.modules() if hasattr(m, "to_gates"))
    frames = shapes["x0"][1]
    time_rows = max(1, WEBGPU_TENSOR_MAX // (heads * frames * frames * 4))
    layers, time_stage = [], None
    for st in stages:
        if isinstance(st.module, RoformerTime):
            time_stage = st
        elif isinstance(st.module, RoformerFreq):
            layer = Stage(time_stage.file.replace("stage_time", "layer").replace(".onnx", ".webgpu.onnx"),
                          None, time_stage.inputs, st.outputs)
            compose_chain(tmp_dir, [time_stage, st], [time_stage.file, st.file], shapes, time_rows, FREQ_ROWS,
                          layer.file, layer.inputs, layer.outputs)
            layer.webgpu_pool_factor = LAYER_WEBGPU_POOL_FACTOR
            layers.append(layer)
        else:
            layers.append(st)
    whole = Stage("model.directml.onnx", None, ["spec"], ["spec_out"])
    return Plans([(["directml"], False, [whole]), (["webgpu"], True, layers)], pool_factor=WHOLE_POOL_FACTOR,
                 whole=whole)
