"""SubRoformer (MSST@3e6b5011d1a1cd827bd755e87604b11e1d659d5c models/sub_roformer, model_type `sub_roformer`): a
RoFormer on a waveform-subband frontend, as stages. Only the configuration the released checkpoints use is ported:
`frontend_type: waveform_subband` with the `dsp` filter bank (`InferenceSubbandFilter`, level 3), `analysis_type:
stft` with torch's STFT, `mask_mode: features`, several stems, a GEGLU/SiLU fusion.

Frontend (GEOMETRY "subband", manifest `subband`): the host computes each chunk's analytic signal
(`analytic.py` real_to_analytic) and hands it over split into its `factor` polyphase components
([1, 2 channels, 2 re/im, factor, chunk / factor], `spec`); the graphs return every stem's waveform
([stems * 2, chunk], stem-major, `spec_out`). Everything between runs in the graphs:

  analysis  the band filters (inference_optimized.py analysis: per band the sum over phases of the full convolution
            of each phase with its flipped filter phase, cropped) as one Conv1d with the unflipped phases [bands,
            factor, taps / factor] (pads taps/factor/2 and taps/factor/2 - 1) on re and im; the demodulation
            (`shift_frequency`) as a complex multiply with its table, computed by the vendored `shift_frequency`
            itself (its float32 phase `omega * t` rounds differently from any other formula); torch.stft
            (n_fft 32, hop 8, centred reflect pad, periodic Hann, `normalized`, two-sided, complex input) as a
            Conv1d with the windowed DFT; the features `b (c f ri) t k`.
  pre       pad_tensor and the pre blocks (time mix along frames, frequency attention along bands).
  down, blockN, up  the patch conv, the RoFormer blocks, the transposed patch conv.
  post      fusion, post blocks, per-stem mask heads, crop, the complex product of features and mask
            ([stems * 2, bands, 32 bins * re/im, frames]).
  R10       DirectML and CPU run the stages composed into one graph (`model.onnx`, DirectML unfused), the synthesis in
            in-graph chunks of SYNTH_ROWS rows: as stages, each session keeps its own pool and the 18 pools' bound
            did not fit 8 GB. WebGPU runs the stages.
  synth     rows = stem x channel: torch.istft (two-sided, complex, `normalized`) as a ConvTranspose1d with the
            windowed inverse DFT divided by the overlap-added squared window; the synthesis (inference_optimized.py
            synthesis: polyphase upsampling of every band, modulation, sum over bands, real part) as one Conv1d per
            phase of the flipped upsampling filter, the modulation tables (again `shift_frequency`'s) laid out
            [band, phase, frame], only the real part.
"""

import contextlib
import math

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from sabiconv.stages import Stage, compose_chain

from models.sub_roformer import sub_roformer as sbr_mod  # vendor/msst, on sys.path via sabiconv
from models.sub_roformer.frontend.subband.dsp.utils import shift_frequency

from . import Plans

CPU_STAGE_PASS = False
VERIFY_PLANS = True  # the whole-model graph's ORT CPU run takes seconds
SYNTH_ROWS = 2  # stem x channel rows per in-graph chunk of the synthesis in the whole-model graph (~400 MB live each)
# DirectML's pool on the unfused whole graph (manifest `poolFactor`): measured 4.9x its live peak (clip20_48,
# subroformer_base_4stem_1400000_ema: vramPeak 3.22 GB = 0.54 GB base + 0.51 GB weights + 4.9 x 447 MB), at the edge
# of the planner's 5x.
WHOLE_POOL_FACTOR = 6


def GEOMETRY(model, chunk):
    """The frontend the host runs (convert.py Geometry "subband" fields) and the subband STFT the graph runs."""
    if chunk % model.sb_factor:
        raise ValueError(f"chunk {chunk} is not a multiple of the subband factor {model.sb_factor}")
    sub = chunk // model.sb_factor
    return {"subband": model.sb_factor, "n_fft": model.n_fft, "hop": model.stft_hop_length, "win": model.n_fft,
            "normalized": True, "window": "hann", "pad_right": 0, "dim_t": 1 + sub // model.stft_hop_length}


def build_msst(info):
    """utils/settings.py get_model_from_config, model_type 'sub_roformer': SBRoformer(**config.model), checked for
    the configuration these stages port."""
    m = sbr_mod.SBRoformer(**dict(info.cfg.model))
    want = {"frontend_type": "waveform_subband", "dsp_backend": "dsp", "analysis_type": "stft", "stft_backend": "torch",
            "mask_mode": "features", "attn_backend": "torch", "analysis_centered": False}
    got = {k: getattr(m, k) for k in want}
    if got != want:
        raise ValueError(f"SubRoformer configuration {got} is not ported (stages port {want})")
    if m.fusion_type not in ("geglu", "silu") or m.num_stems < 2:
        raise ValueError(f"SubRoformer fusion {m.fusion_type!r} / {m.num_stems} stems is not ported")
    return m


@contextlib.contextmanager
def rewrites():
    yield


def _modulation(f, sr, length, stride):
    """`shift_frequency(x, f, sr, stride)`'s table exp(1j * omega * t), [bands, length] complex64, on CPU."""
    return shift_frequency(torch.ones(1, f.shape[0], length, dtype=torch.complex64), f.cpu(), sr, stride)[0]


class Analysis(nn.Module):
    """spec [1, 2, 2, factor, L] -> features [1, 2 * n_fft * 2, frames, bands]."""

    def __init__(self, m):
        super().__init__()
        sb = m.sb_filter
        K, taps, P = sb.w.shape[0], sb.w.shape[1], sb.factor
        self.n = taps // P  # taps per phase
        if self.n % 2:
            raise ValueError("odd filter phase length")
        self.register_buffer("w", rearrange(sb.w.float(), "k (n1 n2) -> k n2 n1", n2=P).contiguous())
        self.K, self.n_fft, self.hop = K, m.n_fft, m.stft_hop_length
        self.sr, self.P = sb.sr, P
        self.register_buffer("f_center", sb.f_center.float().clone())
        # torch.stft: periodic Hann, normalized by 1/sqrt(n_fft), two-sided DFT of (re + j im) frames
        N = self.n_fft
        n = torch.arange(N, dtype=torch.float64)
        theta = 2 * math.pi * torch.outer(torch.arange(N, dtype=torch.float64), n) / N  # [f, n]
        win = torch.hann_window(N, dtype=torch.float64)
        c, s = torch.cos(theta) * win / math.sqrt(N), torch.sin(theta) * win / math.sqrt(N)
        # out channel (f, ri), in channel (re, im): Re X = sum w (xr cos + xi sin), Im X = sum w (xi cos - xr sin)
        dft = torch.stack([torch.stack([c, s], 1), torch.stack([-s, c], 1)], 1)  # [f, ri, in, n]
        self.register_buffer("dft", dft.reshape(N * 2, 2, N).float())

    def setup(self, length):
        a = _modulation(-self.f_center, self.sr, length, self.P)
        self.register_buffer("dem_re", a.real.contiguous())
        self.register_buffer("dem_im", a.imag.contiguous())

    def forward(self, spec):
        _, C, _, P, L = spec.shape
        x = spec.reshape(C * 2, P, L)
        y = F.conv1d(F.pad(x, (self.n // 2, self.n // 2 - 1)), self.w).reshape(C, 2, self.K, L)
        yr, yi = y[:, 0], y[:, 1]
        zr = yr * self.dem_re - yi * self.dem_im
        zi = yr * self.dem_im + yi * self.dem_re
        z = torch.stack([zr, zi], 2).reshape(C * self.K, 2, L)  # (c k), ri, l
        h = self.n_fft // 2
        z = F.pad(z, (h, h), mode="reflect")
        X = F.conv1d(z, self.dft, stride=self.hop)  # (c k), (f ri), t
        T = X.shape[-1]
        X = X.reshape(C, self.K, self.n_fft * 2, T).permute(0, 2, 3, 1)  # c, (f ri), t, k
        return X.reshape(1, C * self.n_fft * 2, T, self.K)


class Pre(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, feat):
        x = self.m.pad_tensor(feat)
        for block in self.m.pre_blocks:
            x = block(x, rope=self.m.rope)
        return x


class Down(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.down = m.down

    def forward(self, h):
        return self.down(h)


class Block(nn.Module):
    def __init__(self, m, block):
        super().__init__()
        self.block, self.rope = block, m.rope

    def forward(self, x):
        return self.block(x, rope=self.rope)


class Post(nn.Module):
    """up, fusion, post blocks, heads, crop, features x mask (complex): [stems * channels, bands, n_fft * 2, frames]."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, h, feat):
        m = self.m
        T, K = feat.shape[2], feat.shape[3]
        x = m.up(x)
        x = m.fusion(x, h)
        for block in m.post_blocks:
            x = block(x, rope=m.rope)
        mask = torch.stack([head(x)[:, :, :T, :K] for head in m.stem_mask_heads], dim=1)  # 1, s, (c f ri), t, k
        C, Nf = m.audio_channels, m.stft_bins
        f = feat.reshape(1, 1, C, Nf, 2, T, K)
        mk = mask.reshape(1, m.num_stems, C, Nf, 2, T, K)
        fr, fi, mr, mi = f[:, :, :, :, 0], f[:, :, :, :, 1], mk[:, :, :, :, 0], mk[:, :, :, :, 1]
        out = torch.stack([fr * mr - fi * mi, fr * mi + fi * mr], 4)  # 1, s, c, f, ri, t, k
        out = out.permute(0, 1, 2, 6, 3, 4, 5)  # 1, s, c, k, f, ri, t
        return out.reshape(m.num_stems * C, K, Nf * 2, T)


class Synth(nn.Module):
    """masked [rows, bands, n_fft * 2, frames] -> waveforms [rows, chunk]."""

    def __init__(self, m):
        super().__init__()
        sb = m.sb_filter
        N, self.hop = m.n_fft, m.stft_hop_length
        self.n_fft, self.P, self.sr = N, sb.factor, sb.sr
        n = torch.arange(N, dtype=torch.float64)
        theta = 2 * math.pi * torch.outer(n, n) / N  # [f, n]
        win = torch.hann_window(N, dtype=torch.float64)
        c, s = torch.cos(theta) * win / math.sqrt(N), torch.sin(theta) * win / math.sqrt(N)
        # in channel (f, ri), out channel (re, im): re = sum (Xr cos - Xi sin) w, im = sum (Xr sin + Xi cos) w
        idft = torch.stack([torch.stack([c, s], 1), torch.stack([-s, c], 1)], 1)  # [f, ri(in), out, n]
        self.register_buffer("idft", idft.reshape(N * 2, 2, N).float())
        up = sb.up.float()
        self.taps = up.shape[0] // self.P
        if self.taps % 2:
            raise ValueError("odd upsampling filter phase length")
        # phase p, tap i: up[P * (taps - 1 - i) + p] (the flipped phase as a cross-correlation)
        self.register_buffer("up", torch.flip(rearrange(up, "(n1 n2) -> n2 1 n1", n2=self.P), dims=[2]).contiguous())
        self.register_buffer("f_center", sb.f_center.float().clone())

    def setup(self, frames, length):
        N, hop = self.n_fft, self.hop
        total = N + hop * (frames - 1)
        w2 = torch.hann_window(N).pow(2)
        env = F.fold(w2[None, :, None].expand(1, N, frames), output_size=(1, total), kernel_size=(1, N),
                     stride=(1, hop)).reshape(total)
        self.register_buffer("env", env[N // 2 : N // 2 + length].contiguous())
        self.length = length
        a = _modulation(self.f_center, self.sr, length * self.P, 1)  # [bands, length * P], n = q * P + p
        self.register_buffer("mod_re", rearrange(a.real, "k (q p) -> k p q", p=self.P).contiguous())
        self.register_buffer("mod_im", rearrange(a.imag, "k (q p) -> k p q", p=self.P).contiguous())

    def forward(self, x):
        R, K, _, T = x.shape
        N, L = self.n_fft, self.length
        y = F.conv_transpose1d(x.reshape(R * K, N * 2, T), self.idft, stride=self.hop)  # (r k), ri, total
        y = y[:, :, N // 2 : N // 2 + L] / self.env
        y = (y * self.P).reshape(R * K * 2, 1, L)
        z = F.conv1d(F.pad(y, (self.taps // 2 - 1, self.taps // 2)), self.up)  # (r k ri), p, q
        z = z.reshape(R, K, 2, self.P, L)
        out = (z[:, :, 0] * self.mod_re - z[:, :, 1] * self.mod_im).sum(1)  # r, p, q
        return out.transpose(1, 2).reshape(R, L * self.P)


def build_stages(info, model, audio, spec):
    m = model
    L = spec.shape[-1]
    analysis = Analysis(m)
    analysis.setup(L)
    stages = [Stage("stage_analysis.onnx", analysis, ["spec"], ["feat"]),
              Stage("stage_pre.onnx", Pre(m), ["feat"], ["h"]),
              Stage("stage_down.onnx", Down(m), ["h"], ["x0"])]
    for i, block in enumerate(m.blocks):
        stages.append(Stage(f"stage_block{i}.onnx", Block(m, block), [f"x{i}"], [f"x{i + 1}"]))
    n = len(m.blocks)
    stages.append(Stage("stage_post.onnx", Post(m), [f"x{n}", "h", "feat"], ["masked"]))
    synth = Synth(m)
    frames = 1 + L // m.stft_hop_length
    synth.setup(frames, L)
    rows = m.num_stems * m.audio_channels
    stages.append(Stage("stage_synth.onnx", synth, ["masked"], ["spec_out"], rows=(rows, {"masked": 0, "spec_out": 0}),
                        chunk="time"))
    return stages


def variants(tmp_dir, stages, trace_args, shapes):
    whole = Stage("model.onnx", None, ["spec"], ["spec_out"])
    compose_chain(tmp_dir, stages, [st.file for st in stages], shapes, SYNTH_ROWS, None, whole.file, whole.inputs,
                  whole.outputs)
    return Plans([(["directml", "cpu"], False, [whole])], pool_factor=WHOLE_POOL_FACTOR)
