"""DTTNet (MSST@3e6b5011d1 models/DTTNet.py, `DPTDFNet`) as stages: encoder (first conv, TFC-TDF encoder blocks and
downsampling, the first bottleneck block), one stage per BandSequence RNN (per layer one across time, one across
frequency), decoder (upsampling, skip products, decoder blocks, final conv). The skips are held between stages.

The STFT is the model's own (torch.stft, periodic Hann, unnormalized, reflect pad); the graph takes the full F =
n_fft/2+1 bins, crops them to `dim_f` as DTTNet's STFT does, and zero-pads the rest back as its inverse does.

The BandSequence RNN stages are row-independent (GroupNorm and LSTM run per row): the across-time RNN per
frequency row, the across-frequency RNN per frame. Each takes the layout the previous one leaves, so no transposes
are added: across time [heads, F', T', C'] -> [heads, T', F', C'], across frequency the reverse.

Rewrites (the math is the torch forward's):
  R7  RNN stages, second graph `stage_rnnN.webgpu.onnx` (manifest `onnxWebgpu`) with the LSTMs unrolled.
  R10 DirectML and CPU run `model.onnx`, the stages composed into one graph with the LSTM op (manifest `plans`).
"""

import contextlib
import os

import torch.nn.functional as F
from torch import nn

from sabiconv.graph import unroll_rnn_graph
from sabiconv.stages import Stage, compose_chain

from models.DTTNet import DPTDFNet  # vendor/msst, on sys.path via sabiconv

from . import Plans

CPU_STAGE_PASS = False
VERIFY_PLANS = True

rewrites = contextlib.nullcontext


def GEOMETRY(model, chunk):
    """DTTNet.py STFT: torch.stft(n_fft, hop_length, periodic Hann window of n_fft, center, reflect), unnormalized."""
    s = model.stft
    if s.length != chunk:
        raise ValueError(f"DTTNet's iSTFT length {s.length} != chunk {chunk}")
    return {"n_fft": s.n_fft, "hop": s.hop_length, "win": s.n_fft, "normalized": False, "window": "hann",
            "pad_right": 0, "pad_mode": "reflect"}


def build_msst(info):
    """utils/settings.py get_model_from_config, model_type 'dttnet'."""
    return DPTDFNet(info.cfg)


class DttEncoder(nn.Module):
    """DPTDFNet.forward from the STFT through bottleneck_block1, then BandSequenceModelModule's
    head split and permute (its forward): x [heads, F', T', C'] and the encoder skips."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec):
        m = self.m
        _, S, _, T, _ = spec.shape
        # STFT.__call__ channel order (c, re/im), cropped to dim_f
        x = spec.permute(0, 1, 4, 2, 3).reshape(1, S * 2, -1, T)[:, :, : m.stft.dim_f, :]
        x = m.first_conv(x).transpose(-1, -2)
        skips = []
        for i in range(m.n):
            x = m.encoding_blocks[i](x)
            skips.append(x)
            x = m.ds[i](x)
        x = m.bottleneck_block1(x)
        bs = m.bottleneck_block2
        b, c, t, f = x.shape
        x = x.reshape(b * bs.n_heads, c // bs.n_heads, t, f).permute(0, 3, 2, 1).contiguous()
        return (x, *skips)


class DttRnn(nn.Module):
    """One RNNModule of BandSequenceModelModule: rows on axis 1 in, on axis 2 out."""

    def __init__(self, rnn):
        super().__init__()
        self.rnn = rnn

    def forward(self, x):
        return self.rnn(x)


class DttDecoder(nn.Module):
    """BandSequenceModelModule's head merge, then DPTDFNet.forward to the
    model output before the iSTFT, its Nyquist-side bins zero-padded back (STFT.inverse)."""

    def __init__(self, model, Fr):
        super().__init__()
        self.m, self.Fr = model, Fr

    def forward(self, x, *skips):
        m = self.m
        h, f, t, c = x.shape
        x = x.permute(0, 3, 2, 1).reshape(1, h * c, t, f)
        for i in range(m.n):
            x = m.us[i](x)
            x = x * skips[-i - 1]
            x = m.decoding_blocks[i](x)
        x = m.final_conv(x.transpose(-1, -2))
        _, _, fd, T = x.shape
        x = x.reshape(1, m.num_target_instruments, 2, 2, fd, T)  # (instrument, (c, re/im)) as STFT.inverse
        x = F.pad(x, (0, 0, 0, self.Fr - fd))
        return x.permute(0, 1, 2, 4, 5, 3)


def build_stages(info, model, audio, spec):
    _, _, Fr, T, _ = spec.shape
    m = model
    fb = m.stft.dim_f >> m.n  # bottleneck bins and frames
    tb = T >> m.n
    if fb << m.n != m.stft.dim_f or tb << m.n != T:
        raise ValueError(f"dim_f {m.stft.dim_f} / frames {T} do not halve {m.n} times")
    skips = [f"skip{i}" for i in range(m.n)]
    stages = [Stage("stage_encoder.onnx", DttEncoder(m), ["spec"], ["h0", *skips])]
    k = 0
    for layer in m.bottleneck_block2.bsrnn:
        across_t, across_f = layer
        stages.append(Stage(f"stage_rnn{k}.onnx", DttRnn(across_t), [f"h{k}"], [f"h{k + 1}"],
                            rows=(fb, {f"h{k}": 1, f"h{k + 1}": 2})))
        k += 1
        stages.append(Stage(f"stage_rnn{k}.onnx", DttRnn(across_f), [f"h{k}"], [f"h{k + 1}"],
                            rows=(tb, {f"h{k}": 1, f"h{k + 1}": 2})))
        k += 1
    stages.append(Stage("stage_decoder.onnx", DttDecoder(m, Fr), [f"h{k}", *skips], ["spec_out"]))
    return stages


def variants(tmp_dir, stages, trace_args, shapes):
    """R7 RNN graphs for WebGPU; DirectML and CPU run the stages composed into one graph."""
    for st in stages:
        if isinstance(st.module, DttRnn):  # R7
            st.webgpu_file = st.file.replace(".onnx", ".webgpu.onnx")
            unroll_rnn_graph(os.path.join(tmp_dir, st.file), os.path.join(tmp_dir, st.webgpu_file))
    whole = Stage("model.onnx", None, ["spec"], ["spec_out"])
    compose_chain(tmp_dir, stages, [st.file for st in stages], shapes, None, None, whole.file, whole.inputs, whole.outputs)
    return Plans([(["directml", "cpu"], True, [whole])])
