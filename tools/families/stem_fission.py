"""Stem Fission (Meta, facebookresearch/stem-fission, vendored in `tools/vendor/stem_fission`; `convert.py --stem-fission`)
as stages. An audio encoder reads the chunk's waveform; its features condition one separator per checkpoint, which masks
the chunk's spectrogram. v1-Large's separators refine their estimate in several passes over the same graphs.

    encoderN          whole: waveform -> resampling, log-mel, patches, a group of transformer blocks; every block's
                      features `featN` [steps, layers, 1024]
    per separator (`<sep>` names its stems)
      <sep>_cond      whole: features -> the residual each layer adds, `rI` [frames at that layer, dim]
      frames          rows = freqs: the separator's input spectra, each frame with its 2 neighbours on either side
      <sep>_in        rows = frames: SpectralEncoder -> band tokens
      <sep>_timeI     rows = bands: the layer's change of frame rate (v1-Small), its attention along time
      <sep>_bandI     rows = frames: its attention across bands, the next residual
      <sep>_out0      rows = frames: SpectralDecoder's first convolution
      shift           rows = bands: that convolution's sum over neighbouring frames
      <sep>_out1      rows = frames: the attention back to frequency bins, the last convolution
      mask            rows = freqs: that convolution's sum, the masked spectra
      project         whole, between passes: iSTFT and STFT of the estimate
    residual          rows = freqs, v1-Large with every stem: Other = the mix minus the separated stems

Band tokens pass between stages as one tensor [bands, frames, dim] (v1-Large: 420 MB, v1-Small: 157 MB at the full
frame rate), which the time stages cut on axis 0 and the band stages on axis 1. Stages without weights are one graph for
every separator and pass, and a pass repeats its separator's graphs on other tensors (`Stage.again`).

Rewrites (the math is the torch forward's; upstream's fp32 path, it runs bf16 on CUDA):
  R1/R6  shared ones: F.glu as two Slices, Concat trees.
  F1  attention scores in chunks of queries (SCORES_MAX bytes per row, ENCODER_SCORES_MAX in the encoder, whose 1600
      tokens cannot be cut into rows). Each query's softmax is its own.
  F2  rotary embeddings on the real and imaginary parts (ONNX has no complex type).
  F3  RMSNorm written out.
  F4  STFT, iSTFT, the mel spectrogram's STFT and the resampling as MatMuls with their bases on frames cut from blocks
      of one hop; overlap-add as a sum of shifted blocks. No Conv with a 2048 kernel, no scatter.
  F5  3x3 convolutions over (frames, bins) in stages cut along frames. `in`: rows carry their neighbours (`frames`), and
      the first convolution's rows outside the chunk are zeroed (`on`), as the second one's padding is. `out0`, `out1`:
      the kernel's three frame columns as three outputs, which `shift` and `mask` add up one frame apart.
  F6  the encoder's features interpolated, normalized and weighted per group of blocks, not all 33 layers at once.
  R9  second graph `*.directml.onnx` of every time stage: scores stored [key, query] (families/roformer.py).

DirectML runs the band stages unfused (`directmlUnfused`): fused, transformers of the same form (cut on an inner axis,
ending in a Transpose back to it) hung the GPU (families/deformer.py).

No coarse plan (R10): not measured on a GPU yet.
"""

import contextlib
import functools
import math

import torch
import torch.nn.functional as F
from torch import nn

from sabiconv.rewrites import cat_tree
from sabiconv.stages import Stage, export_stage

from stem_fission import encoder as enc_mod  # vendor/stem_fission, on sys.path via sabiconv
from stem_fission import separator as sep_mod
from torchaudio.functional import functional as ta_functional
from torchaudio.functional import melscale_fbanks

from . import Plans

CPU_STAGE_PASS = True  # one chunk's stage tensors plus 4 GB of weights leave no room on smaller GPUs
PASS_ROWS = 4  # untraced (the stage pass), row-sliced stages run on this many rows only
VERIFY_PLANS = False
SCORES_MAX = 9 << 20  # F1: attention scores of one query chunk, bytes per row
ENCODER_SCORES_MAX = 32 << 20  # F1, the encoder's
ENCODER_GRAPH_BYTES = 1_200_000_000  # weights of one encoder graph at most (protobuf's limit is 2 GB)

N_FFT, HOP, N_FREQS = sep_mod.N_FFT, sep_mod.HOP_LENGTH, sep_mod.N_FREQS

_keys_first = False  # R9, set while the DirectML graphs are exported
_scores_max = SCORES_MAX  # F1


def GEOMETRY(model, chunk):
    """Separator._estimate: torch.stft (centred, reflect, periodic Hann); the encoder reads the waveform."""
    return {"n_fft": N_FFT, "hop": HOP, "win": N_FFT, "normalized": False, "window": "hann", "pad_right": 0,
            "wave_input": True}


# ---------------------------------------------------------------- rewrites


def _rotary_embedding(angles):
    """F2: rotary.rotary_embedding as (cos, sin)."""
    return angles.cos(), angles.sin()


def _apply_rotary(x, rotary):
    """F2: rotary.apply_rotary, (a + jb)(cos + j sin) on pairs of adjacent channels."""
    cos, sin = rotary
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def _rms_norm(self, x):
    """F3: nn.RMSNorm.forward over the last axis."""
    return x / (x.square().mean(-1, keepdim=True) + self.eps).sqrt() * self.weight


def _glu(x, dim=-1):
    """R1 for F.glu."""
    n = x.shape[dim] // 2
    return x.narrow(dim, 0, n) * torch.sigmoid(x.narrow(dim, n, n))


_torch_attention = F.scaled_dot_product_attention


def _attention(q, k, v, attn_mask=None):
    """F1, R9: scaled_dot_product_attention [.., heads, queries, dim]. Untraced (the stage pass) torch's own."""
    if not torch.jit.is_tracing():
        return _torch_attention(q, k, v, attn_mask=attn_mask)
    heads, queries, keys = int(q.shape[-3]), int(q.shape[-2]), int(k.shape[-2])
    s = q.shape[-1] ** -0.25
    q, k = q * s, k * s
    step = max(1, _scores_max // (4 * heads * keys))
    k, v = (k, v.transpose(-1, -2)) if _keys_first else (k.transpose(-1, -2), v)
    outs = []
    for i in range(0, queries, step):
        n = min(step, queries - i)
        part = q.narrow(-2, i, n)
        scores = k @ part.transpose(-1, -2) if _keys_first else part @ k
        if attn_mask is not None:
            mask = attn_mask.narrow(-2, i, n)
            scores = scores + (mask.transpose(-1, -2) if _keys_first else mask)
        outs.append(v @ scores.softmax(-2) if _keys_first else scores.softmax(-1) @ v)
    return cat_tree(outs, -1).transpose(-1, -2) if _keys_first else cat_tree(outs, -2)


@contextlib.contextmanager
def rewrites():
    patches = [(enc_mod, "apply_rotary", _apply_rotary), (enc_mod, "rotary_embedding", _rotary_embedding),
               (sep_mod, "apply_rotary", _apply_rotary), (sep_mod, "rotary_embedding", _rotary_embedding),
               (nn.RMSNorm, "forward", _rms_norm), (F, "glu", _glu), (F, "scaled_dot_product_attention", _attention)]
    saved = [getattr(o, name) for o, name, _ in patches]
    for o, name, f in patches:
        setattr(o, name, f)
    try:
        yield
    finally:
        for (o, name, _), f in zip(patches, saved):
            setattr(o, name, f)


@contextlib.contextmanager
def _setting(name, value):
    saved = globals()[name]
    globals()[name] = value
    try:
        yield
    finally:
        globals()[name] = saved


# ---------------------------------------------------------------- F4: framed transforms


def _frames(x, size, hop):
    """x [B, samples] -> every whole frame of `size` samples, `hop` apart: [B, frames, size]."""
    B, L = int(x.shape[0]), int(x.shape[1])
    count, blocks = 1 + (L - size) // hop, -(-size // hop)
    x = F.pad(x, (0, max(0, (count - 1 + blocks) * hop - L)))[:, : (count - 1 + blocks) * hop]
    x = x.reshape(B, count - 1 + blocks, hop)
    return torch.cat([x[:, i : i + count] for i in range(blocks)], dim=-1)[..., :size]


def _overlap_add(frames, hop):
    """[B, frames, size] -> [B, (frames - 1) * hop + size rounded up to whole hops]."""
    B, count, size = (int(n) for n in frames.shape)
    blocks = -(-size // hop)
    x = F.pad(frames, (0, blocks * hop - size)).reshape(B, count, blocks, hop)
    total = None
    for i in range(blocks):
        part = F.pad(x[:, :, i], (0, 0, i, blocks - 1 - i))
        total = part if total is None else total + part
    return total.flatten(1)


def _reflect(x, n):
    """F.pad(x [B, samples], (n, n), mode="reflect") as Gathers."""
    L = int(x.shape[1])
    left, right = torch.arange(n, 0, -1), torch.arange(L - 2, L - 2 - n, -1)
    return torch.cat((x.index_select(1, left), x, x.index_select(1, right)), dim=1)


def _dft(n_fft):
    """torch.stft's windowed basis: [n_fft, 2 * bins], cosines then minus sines (float64, then float32)."""
    n, k = torch.arange(n_fft, dtype=torch.float64), torch.arange(n_fft // 2 + 1)
    angle = 2 * math.pi * ((n[:, None] * k) % n_fft) / n_fft
    window = torch.hann_window(n_fft, dtype=torch.float64)[:, None]
    return (torch.cat((angle.cos(), -angle.sin()), dim=1) * window).float()


def _idft(n_fft):
    """torch.istft's windowed inverse basis: [2 * bins, n_fft]; the DC and Nyquist sines are zero, as irfft reads them."""
    n, k = torch.arange(n_fft, dtype=torch.float64), torch.arange(n_fft // 2 + 1)
    angle = 2 * math.pi * ((k[:, None] * n) % n_fft) / n_fft
    scale = torch.full((n_fft // 2 + 1, 1), 2.0 / n_fft, dtype=torch.float64)
    scale[0] = scale[-1] = 1.0 / n_fft
    sines = -angle.sin()
    sines[0] = sines[-1] = 0
    window = torch.hann_window(n_fft, dtype=torch.float64)
    return (torch.cat((angle.cos() * scale, sines * scale)) * window).float()


# ---------------------------------------------------------------- the audio encoder


class LogMel(nn.Module):
    """AudioEncoder.forward up to the log-mel spectrogram, on the whole chunk: [1, 2, samples] -> [1, frames, mels]."""

    def __init__(self, config, samples):
        super().__init__()
        self.loudest = config.loudest_channel
        rate, target = sep_mod.SAMPLE_RATE, enc_mod.SAMPLE_RATE
        g = math.gcd(rate, target)
        self.source, self.target = rate // g, target // g
        # torchaudio's resample: a kernel per output phase, applied every `source` samples of the padded signal
        kernel, self.width = ta_functional._get_sinc_resample_kernel(rate, target, g, dtype=torch.float32)
        self.register_buffer("kernel", kernel[:, 0].T.contiguous(), persistent=False)  # [taps, phases]
        self.length = -(-self.target * samples // self.source)
        self.register_buffer("dft", _dft(enc_mod.N_FFT), persistent=False)
        mels = melscale_fbanks(enc_mod.N_FFT // 2 + 1, 0.0, target / 2, enc_mod.N_MELS, target, "slaney", "slaney")
        self.register_buffer("mels", mels, persistent=False)

    def forward(self, mix):
        if self.loudest:  # argmax over the channels' energies: the first of equal ones
            energy = mix.square().sum(-1)
            right = (energy[:, 1:] > energy[:, :1]).float()
            mono = mix[:, 0] * (1 - right) + mix[:, 1] * right
        else:
            mono = mix.mean(1)
        mono = F.pad(mono, (self.width, self.width + self.source))
        audio = (_frames(mono, self.kernel.shape[0], self.source) @ self.kernel).flatten(1)[:, : self.length]
        audio = _reflect(audio, (enc_mod.N_FFT - enc_mod.HOP_LENGTH) // 2)
        spectrum = _frames(audio, enc_mod.N_FFT, enc_mod.HOP_LENGTH) @ self.dft
        bins = enc_mod.N_FFT // 2 + 1
        magnitude = (spectrum[..., :bins].square() + spectrum[..., bins:].square() + 1e-9).sqrt()
        return ((magnitude @ self.mels).clamp(min=1e-5).log() - enc_mod.MEL_MEAN) / enc_mod.MEL_STD


class EncoderGroup(nn.Module):
    """Blocks `first`..`last` of AudioEncoder._encode on tokens [1, steps * patches, dim]; the first group starts from
    the waveform. Returns the tokens (not the last group) and the pooled features [steps, layers, FEATURE_DIM] of its
    blocks (the first group's: of the patches too)."""

    def __init__(self, encoder, first, last, samples):
        super().__init__()
        self.blocks = encoder.blocks[first:last]
        self.is_first, self.is_last = first == 0, last == len(encoder.blocks)
        steps = -(-enc_mod.SAMPLE_RATE * samples // sep_mod.SAMPLE_RATE) // enc_mod.STEP_LENGTH
        self.rotary = _rotary_of_grid(encoder, steps)
        self.pool = functools.partial(enc_mod.AudioEncoder._pool, None)
        if self.is_first:
            self.mel, self.patch_embedding, self.patch_norm = LogMel(encoder.config, samples), encoder.patch_embedding, encoder.patch_norm
        if self.is_last:
            self.norm = encoder.norm

    def forward(self, x):
        features = []
        if self.is_first:
            x = self.patch_embedding(self.mel(x).unsqueeze(1)).permute(0, 2, 3, 1)
            x = self.patch_norm(x.flatten(1, 2))
            features.append(self.pool(x))
        with _setting("_scores_max", ENCODER_SCORES_MAX):
            for i, block in enumerate(self.blocks):
                x = block(x, self.rotary)
                if self.is_last and i == len(self.blocks) - 1:
                    x = self.norm(x)
                features.append(self.pool(x))
        features = cat_tree([f.transpose(0, 1) for f in features], 1)  # [1, steps, dim] each -> [steps, layers, dim]
        return features if self.is_last else (x, features)


class EncoderFirst(EncoderGroup):
    """The first group: its own kind for the stage memory measurement (sabiconv.memory.Measured)."""


def _rotary_of_grid(encoder, steps):
    """AudioEncoder._rotary with F2's rotary_embedding."""
    saved = enc_mod.rotary_embedding
    enc_mod.rotary_embedding = _rotary_embedding
    try:
        return encoder._rotary(steps, torch.device("cpu"))
    finally:
        enc_mod.rotary_embedding = saved


# ---------------------------------------------------------------- the separator


class Rows(nn.Module):
    """A row-sliced stage: `run` on rows of any height. Untraced, on the first PASS_ROWS rows, repeated to the full
    height: the stage pass only gives later stages something of the right shape to be traced on, and a pass of v1-Large
    takes minutes on CPU."""

    def __init__(self, in_axes, out_axis):
        super().__init__()
        self.in_axes, self.out_axis = in_axes, out_axis

    def forward(self, *xs):
        rows = xs[0].shape[self.in_axes[0]]
        if torch.jit.is_tracing() or rows <= PASS_ROWS:
            return self.run(*xs)
        y = self.run(*(x.narrow(axis, 0, PASS_ROWS) for x, axis in zip(xs, self.in_axes)))
        return y.index_select(self.out_axis, torch.arange(rows) % PASS_ROWS)


class Condition(nn.Module):
    """F6: AudioEncoder._interpolate, its layer norm and the separator's adapters. From the encoder's features
    [steps, layers, FEATURE_DIM] per group of blocks to `on` [frames, 3] (1 where frame t - 1, t, t + 1 is in the
    chunk), the residual before the layers, once per pass with that pass's embedding, and the one after each layer:
    [frames at its rate, dim], zero past the frames that start within the audio, as `_add_residual` pads them."""

    def __init__(self, separator, groups, steps, samples, passes):
        super().__init__()
        self.adapters, self.passes, self.groups = separator.adapters, passes, groups
        self.pass_embedding = separator.pass_embedding
        self.strides = (1, *separator.config.strides)
        frames = math.ceil(samples / HOP)
        self.frames = 1 + samples // HOP
        # AudioEncoder._interpolate
        seconds = torch.arange(frames) * (HOP / sep_mod.SAMPLE_RATE)
        position = (seconds * enc_mod.SAMPLE_RATE - (enc_mod.STEP_LENGTH - 1) / 2) / enc_mod.STEP_LENGTH
        position = position.clamp(0, steps - 1)
        left = position.long()
        self.register_buffer("left", left, persistent=False)
        self.register_buffer("right", (left + 1).clamp(max=steps - 1), persistent=False)
        self.register_buffer("weight", (position - left)[:, None, None], persistent=False)
        self.register_buffer("on", F.pad(torch.ones(self.frames), (1, 1)).unfold(0, 3, 1).contiguous(), persistent=False)

    def forward(self, *features):
        sums, layer = [None] * len(self.adapters), 0
        for f, count in zip(features, self.groups):
            a, b = f.index_select(0, self.left), f.index_select(0, self.right)
            f = F.layer_norm(a + (b - a) * self.weight, (enc_mod.FEATURE_DIM,))
            for i, (adapter, stride) in enumerate(zip(self.adapters, self.strides)):
                part = (f[::stride] * adapter.layer_weight[layer : layer + count]).sum(1)
                sums[i] = part if sums[i] is None else sums[i] + part
            layer += count
        # `on` reads an input: a graph output that is a constant is not portable. The zeros at its full shape: DirectML's
        # fusion refuses the broadcast forms (80070057 when the session loads)
        zeros = 0 * features[0][:1, :1, :3].reshape(1, 3).expand(self.frames, 3)
        outs, length = [self.on + zeros], self.frames
        for i, (adapter, x) in enumerate(zip(self.adapters, sums)):
            x = adapter.proj_out(F.gelu(adapter.proj_in(x + adapter.layer_bias)))
            x = adapter.conv(x.T.unsqueeze(0))[0].T
            x = F.pad(x, (0, 0, 0, -(-length // self.strides[i]) - x.shape[0]))
            if i == 0 and self.pass_embedding is not None:
                last = len(self.pass_embedding) - 1
                outs += [x + self.pass_embedding[min(p, last)] for p in range(self.passes)]
            else:
                outs.append(x)
        return tuple(outs)


class Frames(Rows):
    """F5: the separator's input channels with each frame's neighbours, [frames, channels, 5, rows] from spectra
    [1, 2, rows, frames, 2]. An iterative separator reads the estimate and the rest of the mixture: equal shares of the
    mixture in the first pass (`share`), afterwards `estimate` and the mixture minus it."""

    def __init__(self, share=None, estimate=False):
        super().__init__((2, 2) if estimate else (2,), 3)
        self.share, self.estimate = share, estimate

    def run(self, spec, *estimate):
        spec = spec[0].permute(2, 0, 3, 1)  # [frames, 2 channels, re/im, rows]
        if self.estimate:
            e = estimate[0][0].permute(2, 0, 3, 1)
            x = torch.cat((e, spec - e), dim=1)
        elif self.share:
            x = torch.cat([spec / self.share] * self.share, dim=1)
        else:
            x = spec
        x = x.flatten(1, 2)
        frames = int(x.shape[0])
        x = F.pad(x, (0, 0, 0, 0, 2, 2))
        return torch.stack([x[i : i + frames] for i in range(5)], dim=2)


class SpectralIn(Rows):
    """F5: SpectralEncoder on [rows, channels, 5, freqs], plus the first residual -> [bands, rows, dim]."""

    def __init__(self, encoder):
        super().__init__((0, 0, 0), 1)
        self.e = encoder

    def run(self, x, on, residual):
        e = self.e
        x = F.conv2d(x, e.conv_in.weight, e.conv_in.bias, padding=(0, 1))  # frames t - 1, t, t + 1
        x = e.attention(e.norm_in(x.permute(0, 2, 3, 1)))  # [rows, 3, bands, spectral dim]
        x = (x * on[:, :, None, None]).permute(0, 3, 1, 2)
        x = F.conv2d(x, e.conv_out.weight, e.conv_out.bias, padding=(0, 1))[:, :, 0]
        return (e.norm_out(x.transpose(1, 2)) + residual.unsqueeze(1)).transpose(0, 1)


class Time(Rows):
    """AxialLayer.time on [rows, frames, dim], after the layer's change of frame rate, if any."""

    def __init__(self, layer, frames, up=None):
        super().__init__((0,) if up is None else (0, 0), 0)
        self.block, self.up = layer.time, up
        self.rotary = _separator_rotary(frames)

    def resample(self, x, *skip):
        return self.up(x, *skip) if self.up is not None else x

    def run(self, x, *skip):
        return self.block(self.resample(x, *skip), self.rotary)


class TimeDown(Time):
    """A layer that halves the frame rate first."""

    def __init__(self, layer, frames, down):
        super().__init__(layer, frames)
        self.down = down

    def resample(self, x):
        return self.down(x.unsqueeze(2))[:, :, 0]


class Band(Rows):
    """AxialLayer.band on [bands, rows, dim], and the residual after the layer."""

    def __init__(self, layer, bands):
        super().__init__((1, 0), 1)
        self.block, self.rotary = layer.band, _separator_rotary(bands)

    def run(self, x, residual):
        return self.block(x.transpose(0, 1), self.rotary).transpose(0, 1) + residual


def _separator_rotary(length):
    """separator._rotary with F2's rotary_embedding."""
    saved = sep_mod.rotary_embedding
    sep_mod.rotary_embedding = _rotary_embedding
    try:
        return sep_mod._rotary(length, torch.device("cpu"))
    finally:
        sep_mod.rotary_embedding = saved


def _split_conv(conv, x):
    """F5: a 3x3 Conv2d's three frame columns applied to every row of x [rows, channels, bins] on its own:
    [rows, 3, out channels, bins]; output frame t is part 0 of frame t - 1, part 1 of t and part 2 of t + 1 added up."""
    w = conv.weight
    n = w.shape[0]
    y = F.conv1d(x, cat_tree([w[:, :, k] for k in range(3)], 0),
                 torch.cat((torch.zeros_like(conv.bias), conv.bias, torch.zeros_like(conv.bias))), padding=1)
    return y.unflatten(1, (3, n))


def _add_shifted(x):
    """F5: [frames, 3, ..] -> [frames, ..], the parts of `_split_conv` added up."""
    pad = (0, 0) * (x.ndim - 2)
    return F.pad(x[:-1, 0], (*pad, 1, 0)) + x[:, 1] + F.pad(x[1:, 2], (*pad, 0, 1))


class SpectralOut0(Rows):
    """SpectralDecoder.conv_in on [bands, rows, dim] -> [rows, 3, spectral dim, bands]."""

    def __init__(self, decoder):
        super().__init__((1,), 0)
        self.conv = decoder.conv_in

    def run(self, x):
        return _split_conv(self.conv, x.permute(1, 2, 0))


class Shift(Rows):
    """[frames, 3, channels, rows] -> [frames, channels, rows]."""

    def __init__(self):
        super().__init__((3,), 2)

    def run(self, x):
        return _add_shifted(x)


class SpectralOut1(Rows):
    """SpectralDecoder's attention and conv_out on [rows, spectral dim, bands] -> [rows, 3, mask channels, freqs]."""

    def __init__(self, decoder):
        super().__init__((0,), 0)
        self.attention, self.conv = decoder.attention, decoder.conv_out

    def run(self, x):
        x = self.attention(x.transpose(1, 2).unsqueeze(1))[:, 0]
        return _split_conv(self.conv, x.transpose(1, 2))


class Mask(Rows):
    """Separator._estimate from the masks (`_split_conv` parts) [frames, 3, channels, rows] to the masked spectra
    [1, stems, 2, rows, frames, 2]. An iterative separator also hands each estimate its share of what they miss of the
    mixture (Separator.forward) and returns only the stem (the rest of the mixture is the mixture minus it)."""

    def __init__(self, stems, share=None, estimate=False):
        super().__init__((3, 2, 2) if estimate else (3, 2), 3)
        self.stems, self.share, self.estimate = stems, share, estimate

    def run(self, masks, spec, *estimate):
        inputs, outputs = self.share or 1, self.share or self.stems
        m = _add_shifted(masks).unflatten(1, (2, outputs, inputs, 2)).permute(1, 2, 3, 4, 5, 0)
        mr, mi = m[0], m[1]  # [outputs, inputs, 2 channels, rows, frames]
        if self.estimate:
            sources = torch.cat((estimate[0], spec - estimate[0]))
        else:
            sources = torch.cat([spec / inputs] * inputs) if self.share else spec
        sr, si = sources[..., 0], sources[..., 1]
        y = torch.stack(((mr * sr - mi * si).sum(1), (mr * si + mi * sr).sum(1)), dim=-1)
        if self.share:
            y = y[:1] + (spec - y.sum(0, keepdim=True)) / self.share
        return y.unsqueeze(0)


class Project(nn.Module):
    """Between two passes: torch.istft (length = the chunk) and torch.stft of the estimate, [1, 1, 2, freqs, frames, 2]
    -> [1, 2, freqs, frames, 2]."""

    def __init__(self, samples):
        super().__init__()
        self.samples = samples
        self.register_buffer("dft", _dft(N_FFT), persistent=False)
        self.register_buffer("idft", _idft(N_FFT), persistent=False)
        window = torch.hann_window(N_FFT, dtype=torch.float64).square()
        envelope = _overlap_add(window.expand(1, 1 + samples // HOP, -1), HOP)[:, N_FFT // 2 :][:, :samples]
        self.register_buffer("envelope", envelope.float(), persistent=False)

    def forward(self, x):
        x = x[0, 0].permute(0, 2, 3, 1).flatten(2)  # [2, frames, re.. im..]
        y = _overlap_add(x @ self.idft, HOP)[:, N_FFT // 2 : N_FFT // 2 + self.samples] / self.envelope
        z = _frames(_reflect(y, N_FFT // 2), N_FFT, HOP) @ self.dft
        return z.unflatten(2, (2, N_FREQS)).permute(0, 3, 1, 2).unsqueeze(0)


class Residual(Rows):
    """The separated stems and the mixture minus them: [1, stems + 1, 2, rows, frames, 2]."""

    def __init__(self, stems):
        super().__init__((*(3,) * stems, 2), 3)

    def run(self, *xs):
        *stems, spec = xs
        x = torch.cat(stems, dim=1)
        return torch.cat((x, spec.unsqueeze(1) - x.sum(1, keepdim=True)), dim=1)


# ---------------------------------------------------------------- the chain


class Chain:
    """Stages in run order. A module without weights is exported once per `key` and repeated after that."""

    def __init__(self):
        self.stages, self.first = [], {}

    def add(self, file, build, inputs, outputs, rows=None, key=None):
        """`rows`: (size, the axis in each input, the axis in the output)."""
        if key in self.first:
            stage = self.first[key].again(inputs, outputs)
        else:
            axes = None if rows is None else (rows[0], dict(zip([*inputs, *outputs], [*rows[1], rows[2]])))
            stage = Stage(f"stage_{file}.onnx", build(), inputs, outputs, rows=axes)
            if key is not None:
                self.first[key] = stage
        self.stages.append(stage)
        return stage

    def add_rows(self, file, size, build, inputs, output, key=None):
        if key in self.first:
            return self.add(file, build, inputs, [output], key=key)
        module = build()
        return self.add(file, lambda: module, inputs, [output], (size, module.in_axes, module.out_axis), key)


def build_stages(info, model, audio, spec):
    chain, samples = Chain(), audio.shape[-1]
    encoder, passes = model.encoder, model.passes
    # the encoder in groups of equal size
    blocks, block_bytes = len(encoder.blocks), 4 * sum(p.numel() for p in encoder.blocks[0].parameters())
    size = -(-blocks // -(-blocks * block_bytes // ENCODER_GRAPH_BYTES))
    groups, x = [], "mix"
    for g, first in enumerate(range(0, blocks, size)):
        last = min(first + size, blocks)
        outputs = [f"feat{g}"] if last == blocks else [f"e{g}", f"feat{g}"]
        kind = EncoderFirst if g == 0 else EncoderGroup
        chain.add(f"encoder{g}", lambda: kind(encoder, first, last, samples), [x], outputs)
        groups.append(last - first + (g == 0))
        x = f"e{g}"
    steps = len(chain.stages[0].module.rotary[0]) // enc_mod.PATCHES_PER_STEP
    estimates = []
    for name, separator in model.separators.items():
        estimates.append(_separator_stages(chain, name, separator, groups, steps, samples, spec.shape[3], passes,
                                           last_output="spec_out" if len(model.separators) == 1 else f"{name}_est"))
    if len(estimates) > 1:
        chain.add_rows("residual", N_FREQS, lambda: Residual(len(estimates)), [*estimates, "spec"], "spec_out")
    return chain.stages


def _separator_stages(chain, name, separator, groups, steps, samples, T, passes, last_output):
    cfg, iterative = separator.config, separator.pass_embedding is not None
    passes = passes if iterative else 1
    share = separator.outputs if iterative else None
    if iterative and (cfg.stems, separator.outputs) != (1, 2):
        raise ValueError("an iterative separator with more than one stem")
    starts = [f"{name}_r0_{p}" for p in range(passes)]
    residuals = [f"{name}_r{i + 1}" for i in range(len(cfg.strides))]
    chain.add(f"{name}_cond", lambda: Condition(separator, groups, steps, samples, passes),
              [f"feat{g}" for g in range(len(groups))], [f"{name}_on", *starts, *residuals])
    estimate = None
    for p in range(passes):
        last, t = p == passes - 1, f"{name}{p}_"  # this pass's tensors
        k = (lambda what: (name, what)) if passes > 1 else (lambda what: None)  # noqa: E731  a pass repeats its graphs
        if estimate is None:
            chain.add_rows("frames", N_FREQS, lambda: Frames(share), ["spec"], f"{t}w", key="frames")
        else:
            chain.add_rows("frames_next", N_FREQS, lambda: Frames(share, True), ["spec", estimate], f"{t}w", key="frames_next")
        chain.add_rows(f"{name}_in", T, lambda: SpectralIn(separator.encoder), [f"{t}w", f"{name}_on", starts[p]],
                       f"{t}x0", key=k("in"))
        x, stride, skips = f"{t}x0", 1, []
        for i, (layer, next_stride) in enumerate(zip(separator.layers, cfg.strides)):  # Separator._transform
            frames, inputs = -(-T // next_stride), [x]
            if next_stride > stride:
                skips.append(x)
                down = separator.downsample[len(skips) - 1]
                build = lambda: TimeDown(layer, frames, down)  # noqa: E731
            elif next_stride < stride:
                inputs.append(skips.pop())
                up = separator.upsample[len(skips)]
                build = lambda: Time(layer, frames, up)  # noqa: E731
            else:
                build = lambda: Time(layer, frames)  # noqa: E731
            stride = next_stride
            chain.add_rows(f"{name}_time{i}", cfg.bands, build, inputs, f"{t}h{i}", key=k(f"time{i}"))
            band = chain.add_rows(f"{name}_band{i}", frames, lambda: Band(layer, cfg.bands), [f"{t}h{i}", residuals[i]],
                                  f"{t}x{i + 1}", key=k(f"band{i}"))
            band.directml_unfused = True
            x = f"{t}x{i + 1}"
        chain.add_rows(f"{name}_out0", T, lambda: SpectralOut0(separator.decoder), [x], f"{t}c", key=k("out0"))
        chain.add_rows("shift", cfg.bands, Shift, [f"{t}c"], f"{t}d", key="shift")
        chain.add_rows(f"{name}_out1", T, lambda: SpectralOut1(separator.decoder), [f"{t}d"], f"{t}m", key=k("out1"))
        out = last_output if last else f"{t}y"
        if estimate is None:
            chain.add_rows("mask", N_FREQS, lambda: Mask(cfg.stems, share), [f"{t}m", "spec"], out, key="mask")
        else:
            chain.add_rows("mask_next", N_FREQS, lambda: Mask(cfg.stems, share, True), [f"{t}m", "spec", estimate], out,
                           key="mask_next")
        if not last:
            estimate = f"{t}e"
            chain.add("project", lambda: Project(samples), [out], [estimate], key="project")
    return last_output


def variants(tmp_dir, stages, trace_args, shapes):
    """R9 graphs of the time stages."""
    for st, args in zip(stages, trace_args):
        if isinstance(st.module, Time) and not st.repeats:
            st.directml_file = st.file.replace(".onnx", ".directml.onnx")
            with _setting("_keys_first", True):
                export_stage(tmp_dir, st.module, args, st.directml_file, st.inputs, st.outputs, st.rows)
    return Plans()
