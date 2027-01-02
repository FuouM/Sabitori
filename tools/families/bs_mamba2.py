"""BS-Mamba2 (MSST model_type `bs_mamba2`, models/bs_mamba2_code/bs_mamba2.py @ MSST 3e6b5011d1): BS-Roformer's band
split, axial layers and mask estimators with bidirectional Mamba2 blocks in place of the transformers.

mamba_ssm (CUDA/Triton) is replaced by the pure-PyTorch stand-in `models/bs_mamba2_code/mamba_ssm_ref.py` (its
scan is mamba_ssm's reference `ssd_minimal_discrete`); that is the torch forward every export is verified against
and the golden runs (tools/golden/mamba_ssm). The model's attributes are BS-Roformer's (`band_split`, `layers` of
[time, freq] modules, `final_norm`, `mask_estimators`) and so is its forward around them, so the stages are the
Roformer family's (R3, R6, R8: per layer a time stage sliced along bands and a freq stage sliced along frames).
Rewrites (the math is the torch forward's):
  M1  Mamba2's scan as MatMul/Mul chains instead of 3- and 4-operand einsums (ONNX Einsum), in the layout
      [rows, (heads chunks), chunk, ...]: DirectML rejects MatMuls over 4 dimensions (session init "parameter is
      incorrect"). B and C are shared by all heads (one group): C B^T is computed once per chunk and tiled.
      segsum's masked_fill(0) / masked_fill(-inf) + exp as products with 0/1 triangular constants (the same values:
      exp of the masked cumsum, zero above the diagonal). A sequence no longer than one chunk (the freq stages: 62
      bands, chunk 256) runs as one chunk of its own length: the reference's zero padding only adds exact zeros.
      The inter-chunk recurrence drops the zero initial state, which the reference only multiplies and adds as 0.
  M2  Mamba2.forward's 5-way split of in_proj (two empty gated-MLP parts when d_ssm = d_inner) as Slices of the
      parts that exist: no zero-size tensors in the graph; sequence shapes as constants (no If/shape arithmetic).
  M3  dt's softplus written with log1p's precision (`_softplus_log1p`): the Softplus op on WebGPU left the whole
      separation at 98.6 dB against the golden.
  M4  MambaBlock.linear (ConvTranspose1d, kernel 1) as a MatMul.
  M5  DirectML hang candidate (stage_freq00 hung the device on its first run, DXGI_ERROR_DEVICE_HUNG, where
      stage_time00 ran in 42 ms): the freq graphs differ by one 62-long chunk, so they now carry no CumSum
      (segsums up to SEGSUM_MATMUL_MAX long as MatMuls), no Tile (C B^T broadcasts over the heads), and neither
      stage a negative-step Slice (the sequence flip as a Gather). Unproven on DirectML.
  R10 coarse plans as the Roformers': WebGPU one graph per layer (time + freq, in-graph chunks keeping every tensor
      under the EP's 128 MB buffer cache: 6 band rows of the time scan's [heads, chunks, 256, 256] decay matrices
      are 101 MB), DirectML the whole model unfused.
"""

import contextlib

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sabiconv.stages import Stage, compose_chain

from models.bs_mamba2_code import mamba_ssm_ref  # vendor/msst
from models.bs_mamba2_code.bs_mamba2 import BSMamba2Model, MambaBlock

from . import Plans
from .roformer import compose_whole, roformer_stages

CPU_STAGE_PASS = False
VERIFY_PLANS = False  # as the Roformers: the whole-model graph's ORT CPU run holds a layer's activations
WEBGPU_CHUNKS = (6, 128)  # (bands, frames) per in-graph chunk of the WebGPU layer graphs
# DirectML's pool on the unfused whole graph (manifest `poolFactor`): measured 5.9x its live peak (clip20: vramPeak
# 4.53 GB = 0.79 GB base and weights + 5.9 x 634 MB), over the planner's unfused 4.5x.
WHOLE_POOL_FACTOR = 7


def GEOMETRY(model, chunk):
    """bs_mamba2.py forward: torch.stft with stft_kwargs and a periodic Hann of 2048 (stft_window_fn), center."""
    if model.stft_win_length != 2048 or model.stft_n_fft < 2048:
        raise ValueError(f"bs_mamba2: window 2048 with win_length {model.stft_win_length}, n_fft {model.stft_n_fft}")
    return {"n_fft": model.stft_n_fft, "hop": model.stft_hop_length, "win": model.stft_win_length,
            "normalized": model.stft_normalized, "window": "hann", "pad_right": 0}


def build_msst(info):
    """utils/settings.py get_model_from_config, model_type 'bs_mamba2'."""
    return BSMamba2Model(**dict(info.cfg.model))


def _tri(n, diagonal, like):
    """0/1 lower-triangular constant (np.tri: a graph Constant, not ConstantOfShape + Trilu)."""
    return torch.from_numpy(np.tri(n, n, diagonal, dtype=np.float32)).to(like.device)


SEGSUM_MATMUL_MAX = 64  # M5: segsums this short sum by MatMul instead of CumSum


def _exp_segsum(a):
    """M1: exp(segsum(a)) of ssd_minimal.py for a [..., T]: out[i, j] = exp(a[j+1] + ... + a[i]), 0 above the
    diagonal; the cumsum runs over the same masked values. M5: up to SEGSUM_MATMUL_MAX long, the cumsum along
    axis -2 is a MatMul with the lower-triangular ones (the same terms; T^3 work, negligible there)."""
    T = int(a.shape[-1])
    masked = a.unsqueeze(-1) * _tri(T, -1, a)
    s = torch.matmul(_tri(T, 0, a), masked) if T <= SEGSUM_MATMUL_MAX else torch.cumsum(masked, dim=-2)
    return torch.exp(s) * _tri(T, 0, a)


def _ssd_matmul(self, x, dt, A, B, C):
    """M1: Mamba2.ssd (ssd_minimal_discrete on X*dt, A*dt) as MatMuls. x [rows, l, h, p], dt [rows, l, h],
    A [h], B and C [rows, l, 1, n] -> [rows, l, h, p]."""
    if self.ngroups != 1:
        raise ValueError(f"Mamba2 with ngroups {self.ngroups}: the export shares B and C over all heads")
    seqlen, h, p, n = (int(s) for s in (*x.shape[1:], B.shape[-1]))  # static: no shape arithmetic in the graph
    q = min(self.chunk_size, seqlen)
    pad = (-seqlen) % q
    c = (seqlen + pad) // q
    X, dA, B, C = x * dt.unsqueeze(-1), A * dt, B.reshape(-1, seqlen, n), C.reshape(-1, seqlen, n)
    if pad:
        X, dA, B, C = [F.pad(t, (0, 0) * (t.dim() - 2) + (0, pad)) for t in (X, dA, B, C)]
    # heads and chunks share one axis, (h c): DirectML rejects MatMuls over 4 dimensions
    X = X.reshape(-1, c, q, h, p).permute(0, 3, 1, 2, 4).reshape(-1, h * c, q, p)
    dA = dA.reshape(-1, c, q, h).permute(0, 3, 1, 2).reshape(-1, h * c, q)
    B = B.reshape(-1, c, q, n)
    C = C.reshape(-1, c, q, n)
    # 1. intra-chunk: (C B^T * L) X, C B^T once per chunk, tiled over the heads (one chunk: broadcast, M5)
    G = torch.matmul(C, B.transpose(-1, -2))
    Y = torch.matmul((G.repeat(1, h, 1, 1) if c > 1 else G) * _exp_segsum(dA), X)  # rows (h c) q p
    if c > 1:
        A_cumsum = torch.cumsum(dA, dim=-1)
        B, C = B.repeat(1, h, 1, 1), C.repeat(1, h, 1, 1)
        # 2. state at each chunk's end: (X * decay)^T B
        decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)
        states = torch.matmul((X * decay_states.unsqueeze(-1)).transpose(-1, -2), B)  # rows (h c) p n
        # 3. state entering each chunk: decay_chunk[z, c'] for c' >= 1 (the zero initial state dropped)
        ends = F.pad(A_cumsum[..., -1].reshape(-1, h, c), (1, 0))
        decay_chunk = _exp_segsum(ends)[..., :c, 1:]  # rows h c c
        prev = torch.matmul(decay_chunk, states.reshape(-1, h, c, p * n)).reshape(-1, h * c, p, n)
        # 4. state -> output
        Y = Y + torch.matmul(C, prev.transpose(-1, -2)) * torch.exp(A_cumsum).unsqueeze(-1)
    return Y.reshape(-1, h, c, q, p).permute(0, 2, 3, 1, 4).reshape(-1, c * q, h, p)[:, :seqlen]


def _softplus_log1p(x):
    """M3: softplus(x) = relu(x) + log1p(exp(-|x|)), log1p(u) = 2 atanh(u / (2 + u)) as its odd series (s <= 1/3:
    nine terms reach 4e-9 relative). The Softplus op's log(1 + exp(x)) loses log1p's precision where exp(x) is
    small (fp32: 6e-8 / dt relative; this model's dt is 0.004-0.13), and GPU logs near 1 carry ~2^-21 absolute
    error on top."""
    u = torch.exp(-x.abs())
    s = u / (u + 2)
    t = s * s
    acc = 1.0 / 17
    for k in range(7, -1, -1):
        acc = acc * t + 1.0 / (2 * k + 1)
    return torch.relu(x) + 2 * s * acc


def _mamba2_forward_sliced(self, u, seqlen=None, seq_idx=None, cu_seqlens=None, inference_params=None):
    """M2: mamba_ssm_ref.Mamba2.forward with the in_proj parts taken by narrow (no empty gated-MLP parts)."""
    if seqlen is not None or seq_idx is not None or cu_seqlens is not None or inference_params is not None:
        raise NotImplementedError("Mamba2 export: only the plain (batch, seqlen, dim) forward")
    length = int(u.shape[1])  # static: no shape arithmetic in the graph
    zxbcdt = self.in_proj(u)
    A = -torch.exp(self.A_log.float())
    d_mlp = (zxbcdt.shape[-1] - 2 * self.d_ssm - 2 * self.ngroups * self.d_state - self.nheads) // 2
    gn = self.ngroups * self.d_state
    off = 2 * d_mlp
    z = zxbcdt.narrow(-1, off, self.d_ssm)
    xBC = zxbcdt.narrow(-1, off + self.d_ssm, self.d_ssm + 2 * gn)
    dt = zxbcdt.narrow(-1, off + 2 * self.d_ssm + 2 * gn, self.nheads)
    xBC = self.act(self.conv1d(xBC.transpose(1, 2)).transpose(1, 2)[:, :length])
    x = xBC.narrow(-1, 0, self.d_ssm).reshape(-1, length, self.nheads, self.headdim)
    B = xBC.narrow(-1, self.d_ssm, gn).reshape(-1, length, self.ngroups, self.d_state)
    C = xBC.narrow(-1, self.d_ssm + gn, gn).reshape(-1, length, self.ngroups, self.d_state)
    dt = _softplus_log1p(dt + self.dt_bias)
    if self.dt_limit != (0.0, float("inf")):
        dt = dt.clamp(min=self.dt_limit[0], max=self.dt_limit[1])
    y = self.ssd(x, dt, A, B, C)
    D = self.D.reshape(self.nheads, self.headdim) if self.D_has_hdim else self.D.unsqueeze(-1)
    y = (y + x * D).reshape(-1, length, self.d_ssm)
    y = self.norm(y, z) if self.rmsnorm else y * F.silu(z)
    if d_mlp > 0:
        y = torch.cat([F.silu(zxbcdt.narrow(-1, 0, d_mlp)) * zxbcdt.narrow(-1, d_mlp, d_mlp), y], dim=-1)
    return self.out_proj(y)


def _mamba_block_forward(self, input):
    """M5: bs_mamba2.py MambaBlock.forward with torch.flip along the sequence as a Gather of the reversed indices
    (no negative-step Slice)."""
    rev = torch.arange(int(input.shape[1]) - 1, -1, -1)
    for_residual = None
    forward_f = input
    for block in self.forward_blocks:
        forward_f, for_residual = block(forward_f, for_residual, inference_params=None)
    residual = (forward_f + for_residual) if for_residual is not None else forward_f
    if self.backward_blocks is not None:
        back_residual = None
        backward_f = input.index_select(1, rev)
        for block in self.backward_blocks:
            backward_f, back_residual = block(backward_f, back_residual, inference_params=None)
        back_residual = (backward_f + back_residual) if back_residual is not None else backward_f
        residual = torch.cat([residual, back_residual.index_select(1, rev)], -1)
    residual = self.linear(residual.transpose(1, 2)).transpose(1, 2).contiguous()
    return residual + input


_conv_transpose1d = nn.ConvTranspose1d.forward


def _conv_transpose1d_pointwise(self, x, output_size=None):
    """M4: MambaBlock.linear, a ConvTranspose1d with kernel 1, as the MatMul it is: [N, Cin, L] -> W^T x + b."""
    if self.kernel_size != (1,) or self.stride != (1,) or self.padding != (0,) or self.output_padding != (0,) \
            or self.groups != 1 or output_size is not None:
        return _conv_transpose1d(self, x, output_size)
    y = torch.matmul(self.weight[:, :, 0].t(), x)
    return y if self.bias is None else y + self.bias.unsqueeze(-1)


@contextlib.contextmanager
def rewrites():
    """M1-M5 on the stand-in's Mamba2, MambaBlock and the pointwise ConvTranspose1d."""
    cls = mamba_ssm_ref.Mamba2
    saved = (cls.ssd, cls.forward, MambaBlock.forward, nn.ConvTranspose1d.forward)
    cls.ssd, cls.forward = _ssd_matmul, _mamba2_forward_sliced
    MambaBlock.forward = _mamba_block_forward
    nn.ConvTranspose1d.forward = _conv_transpose1d_pointwise
    try:
        yield
    finally:
        cls.ssd, cls.forward, MambaBlock.forward, nn.ConvTranspose1d.forward = saved


def build_stages(info, model, audio, spec):
    return roformer_stages(model, False, len(model.band_split.to_features), spec.shape[3])


def variants(tmp_dir, stages, trace_args, shapes):
    """R10: WebGPU one graph per layer, DirectML the whole model (composed by `compose_whole`, the Roformers',
    unfused). The freq stages run unfused on DirectML (`directml_unfused`): fused, DirectML hangs the GPU on them
    (device hung, driver TDR; bisected to the fused graph with its closing Transpose back to the row axis 1: the
    graph without it, or with rows on axis 0, runs), unfused they run in ~3.4 ms at 8 rows."""
    layers, time_stage = [], None
    for st in stages:
        if st.chunk == "time":
            time_stage = st
        elif st.chunk == "freq":
            st.directml_unfused = True
            layer = Stage(time_stage.file.replace("stage_time", "layer").replace(".onnx", ".webgpu.onnx"), None,
                          time_stage.inputs, st.outputs)
            compose_chain(tmp_dir, [time_stage, st], [time_stage.file, st.file], shapes, *WEBGPU_CHUNKS,
                          layer.file, layer.inputs, layer.outputs)
            layers.append(layer)
        else:
            layers.append(st)
    whole = Stage("model.directml.onnx", None, ["spec"], ["spec_out"])
    return Plans([(["directml"], False, [whole]), (["webgpu"], True, layers)], whole=whole, pool_factor=WHOLE_POOL_FACTOR)
