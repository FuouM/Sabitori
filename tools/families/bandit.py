"""Bandit v1 (MSST@9fbe4b6b69 models/bandit) as row-sliced stages, rows = channels (the model treats each channel
as a mono item): band split, one stage per residual GRU (time and band axes alternate), mask heads.

STFT: torchaudio's Spectrogram (manifest `stft.padMode` "constant": zero pad; `normalization` "window":
1/sqrt(sum w^2)). Rewrites (the math is the torch forward's):
  R2  the overlapping in-place `masks[..., fstart:fend] += mask * freq_weights` as a sum of index_select Gathers.
  R3  complex mask multiply written out on the (re, im) axis.
  R6  band split and mask heads as Concat trees at most 8 wide.
  R7  GRU stages, second graph `stage_rnnNN.webgpu.onnx` (manifest `onnxWebgpu`) with the GRUs unrolled.
  R10 DirectML and CPU run the GRU stages composed into one graph `rnn.onnx` (manifest `plans`).
"""

import contextlib
import os

import numpy as np
import torch
from torch import nn

from sabiconv.graph import unroll_rnn_graph
from sabiconv.rewrites import cat_tree
from sabiconv.stages import Stage, compose_chain

from . import Plans

GEOMETRY = "bandit"
CPU_STAGE_PASS = False
VERIFY_PLANS = True  # the composed graph's ORT CPU run takes ~15-25 s

rewrites = contextlib.nullcontext


class BanditEmbed(nn.Module):
    """MultiMaskBandSplitCoreBase.forward (MSST@9fbe4b6b69 core.py:24-30) to the band features. Every channel is a
    mono item (`reshape(x, (-1, 1, F, T))`), so channels are the row axis. BandSplitModule.forward (bandsplit.py:111)
    with its in-place `z[:, i] = ...` writes into a zeros tensor as a Concat tree (R6):
    spec [1, rows, F, T, 2] -> z [rows, bands, T, emb]."""

    def __init__(self, model):
        super().__init__()
        self.bs = model.bsrnn.band_split

    def forward(self, spec):
        xr = spec[0].permute(0, 2, 3, 1)  # [rows, T, (re, im), F]: view_as_real + permute(0, 3, 1, 4, 2), in_chan 1
        rows, T = xr.shape[0], xr.shape[1]
        z = [nfm(xr[..., fs:fe].reshape(rows, T, 1, -1)).unsqueeze(1)  # NormFC on [re(bw); im(bw)]
             for (fs, fe), nfm in zip(self.bs.band_specs, self.bs.norm_fc_modules)]
        return cat_tree(z, 1)


class BanditRnn(nn.Module):
    """SeqBandModellingModule.forward (tfmodel.py:145-158) step i: ResidualRNN i (LayerNorm, bidirectional GRU along
    axis 2, Linear, residual), then the transpose that swaps the band and time axes for the next step.
    [rows, a, b, emb] -> [rows, b, a, emb]; rows (channels) are independent."""

    def __init__(self, model, i):
        super().__init__()
        self.rnn = model.bsrnn.tf_model.seqband[i]

    def forward(self, z):
        return self.rnn(z).transpose(1, 2)


class BanditHead(nn.Module):
    """Per stem (ModuleDict order) OverlappingMaskEstimationModule.forward (maskestim.py:262-304) and the mask
    multiply (bsrnn/__init__.py `x * m`): q [rows, bands, T, emb], spec [1, rows, F, T, 2] -> spec_out
    [1, N, rows, F, T, 2]. The band masks' interleaved (re, im) output stays a trailing axis of 2 (R3). The
    overlapping in-place `masks[:, :, fstart:fend] += mask * freq_weights` becomes, like R2, the band masks
    concatenated along frequency (Concats at most 8 wide, R6), scaled by the concatenated weights (float64 buffers,
    rounded to float32), and a sum of Gathers: slot j of bin f reads the j-th band covering f in ascending band order
    (the `+=` order) or a zero pad row."""

    def __init__(self, model):
        super().__init__()
        core = model.bsrnn
        self.estims = nn.ModuleList(core.mask_estim.values())  # registered: tracing needs their weights as parameters
        from models.bandit.core.model.bsrnn.maskestim import OverlappingMaskEstimationModule

        if any(type(e) is not OverlappingMaskEstimationModule for e in self.estims):
            raise ValueError("only OverlappingMaskEstimationModule (overlapping band specs) is exported")
        specs = self.estims[0].band_specs
        n_freq = self.estims[0].n_freq
        starts = np.cumsum([0] + [fe - fs for fs, fe in specs])
        K = int(starts[-1])
        slots = [[] for _ in range(n_freq)]
        for b, (fs, fe) in enumerate(specs):
            for f in range(fs, fe):
                slots[f].append(int(starts[b]) + f - fs)
        g = torch.full((max(len(s) for s in slots), n_freq), K, dtype=torch.long)
        for f, ks in enumerate(slots):
            for j, k in enumerate(ks):
                g[j, f] = k
        self.register_buffer("gather_idx", g, persistent=False)
        for s, e in enumerate(self.estims):
            if e.use_freq_weights:
                fw = torch.cat([e.get_buffer(f"freq_weights/{b}") for b in range(len(specs))]).float()
                self.register_buffer(f"fw{s}", fw[:, None, None], persistent=False)

    def forward(self, q, spec):
        rows, _, T, _ = q.shape
        x = spec[0]  # [rows, F, T, 2]
        xr, xi = x[..., 0], x[..., 1]
        outs = []
        for s, e in enumerate(self.estims):
            parts = []
            for b, nmlp in enumerate(e.norm_mlp):
                mb = nmlp.output(nmlp.hidden(nmlp.norm(q[:, b])))  # [rows, T, bw * 2], (re, im) interleaved
                parts.append(mb.reshape(rows, T, nmlp.bandwidth, 2).transpose(1, 2))  # [rows, bw, T, 2]
            m = cat_tree(parts, 1)  # [rows, K, T, 2]
            if e.use_freq_weights:
                m = m * self.get_buffer(f"fw{s}")
            m = torch.cat([m, torch.zeros_like(m[:, :1])], dim=1)  # pad row K
            mask = m.index_select(1, self.gather_idx[0])
            for j in range(1, self.gather_idx.shape[0]):
                mask = mask + m.index_select(1, self.gather_idx[j])
            mr, mi = mask[..., 0], mask[..., 1]
            outs.append(torch.stack((xr * mr - xi * mi, xr * mi + xi * mr), dim=-1))  # R3
        return torch.stack(outs, dim=0).unsqueeze(0)


def bandit_stages(model):
    """Bandit as row-sliced stages (rows = channels, each a mono item in the model): the band split, one stage per
    ResidualRNN (16 for n_sqm_modules 8; GRU along time, then along bands, alternating), the mask heads with the mask
    multiply. One channel's widest tensor is a GRU output, bands x frames x 2 x rnn_dim (68 MB at 517 frames), within
    the WebGPU EP's 128 MB buffer cache."""
    seq = model.bsrnn.tf_model
    if seq.parallel_mode:
        raise ValueError("parallel_mode SeqBandModellingModule is not exported")
    n = len(seq.seqband)
    stages = [Stage("stage_embed.onnx", BanditEmbed(model), ["spec"], ["z0"], rows=(2, {"spec": 1, "z0": 0}))]
    for i in range(n):
        stages.append(Stage(f"stage_rnn{i:02d}.onnx", BanditRnn(model, i), [f"z{i}"], [f"z{i + 1}"],
                            rows=(2, {f"z{i}": 0, f"z{i + 1}": 0})))
    if n % 2:
        raise ValueError("odd number of ResidualRNNs: the mask heads would get [time, bands]")
    stages.append(Stage("stage_head.onnx", BanditHead(model), [f"z{n}", "spec"], ["spec_out"],
                        rows=(2, {f"z{n}": 0, "spec": 1, "spec_out": 2})))
    return stages


def build_stages(info, model, audio, spec):
    # The geometry Rust runs against the model's own torchaudio Spectrogram.
    own = torch.view_as_real(model.stft(audio))
    if own.shape != spec.shape or not torch.allclose(own, spec, rtol=1e-6, atol=1e-7):
        raise RuntimeError(f"Bandit STFT geometry differs from torchaudio's: max {float((own - spec).abs().max())}")
    return bandit_stages(model)


def variants(tmp_dir, stages, trace_args, shapes):
    """R7 GRU graphs. DirectML and CPU: the 16 GRU stages composed into one graph at full height (both channels),
    one session and pool instead of 16 and no host round trip between them; band split and mask heads stay the
    staged graphs. The whole model as one DirectML graph peaked at 4.0 GB (3.4 GB unfused): its heads and GRUs
    together hold far more than either alone (GRUs 1.6 GB, heads 1.3 GB at 2 rows). WebGPU keeps every stage (sync
    points)."""
    for st in stages:
        if isinstance(st.module, BanditRnn):  # R7: the WebGPU EP crashes on GRU nodes too
            st.webgpu_file = st.file.replace(".onnx", ".webgpu.onnx")
            unroll_rnn_graph(os.path.join(tmp_dir, st.file), os.path.join(tmp_dir, st.webgpu_file))
    gru = [st for st in stages if isinstance(st.module, BanditRnn)]
    rnn = Stage("rnn.onnx", None, gru[0].inputs, gru[-1].outputs)
    compose_chain(tmp_dir, gru, [st.file for st in gru], shapes, None, None, rnn.file, rnn.inputs, rnn.outputs)
    # Measured on DirectML (probe, 2 rows): the composed GRUs hold 4.6x their peak-live memory (1.39 GB), the mask
    # heads 6.7x (1.09 GB); the planner's default 3x bounded the 60 s run at 2.2 GB for a 3.13 GB peak.
    return Plans([(["directml", "cpu"], True, [stages[0], rnn, stages[-1]])], pool_factor=7)
