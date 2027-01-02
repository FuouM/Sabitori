"""MSST spectrogram U-Nets (MSST @ 3e6b5011d1a1cd827bd755e87604b11e1d659d5c): `segm_models` (models/segm_models.py:
a segmentation_models_pytorch network over the subband spectrogram; the released checkpoint is a Unet on the timm
encoder `tu-maxvit_large_tf_512`) and `swin_upernet` (models/upernet_swin_transformers.py: transformers' UperNet on a
Swin-large backbone). Both wrap the network the same way (tfc_tdf_v3-like STFT cropped to dim_f, cac2cws subbands,
first_conv, the network on (T, F), `x * first_conv_out`, final_conv, cws2cac, zero-padded Nyquist).

Stages (whole convolution planes do not slice into rows): the input head with the encoder stem, one graph per
encoder stage (timm stage / Swin stage), the decoder (one graph per Unet block, the UperNet head whole), and the
output graph (first_conv recomputed from `spec`, the mix product, final_conv, cws2cac), which is pointwise over
frames and runs row-sliced along T.

  S1  nn.AdaptiveAvgPool2d whose output does not divide its input (UperNet's pyramid pooling scales 3 and 6 on the
      16x16 Swin map; the ONNX exporter has no such pooling) as bin sums by two constant 0/1 matrices divided by
      the bin sizes: torch's bins (start floor(i*n/o), end ceil((i+1)*n/o)).
"""

import contextlib
import math

import torch
import torch.nn.functional as F
from torch import nn

from sabiconv.stages import Stage

from . import Plans

CPU_STAGE_PASS = False  # no FFT inside the network: the stage pass runs on --device
VERIFY_PLANS = False  # no coarse plans


def GEOMETRY(model, chunk):
    """models/segm_models.py, upernet_swin_transformers.py STFT: torch.stft defaults (periodic Hann, center,
    reflect), not normalized."""
    s = model.stft
    return {"n_fft": s.n_fft, "hop": s.hop_length, "win": s.n_fft, "normalized": False, "window": "hann", "pad_right": 0}


def build_msst(info):
    """utils/settings.py get_model_from_config at the pinned commit (vendored classes; no download, see their headers)."""
    if info.model_type == "segm_models":
        from models.segm_models import Segm_Models_Net

        return Segm_Models_Net(info.cfg)
    from models.upernet_swin_transformers import Swin_UperNet_Model

    return Swin_UperNet_Model(info.cfg)


# ---------------------------------------------------------------- S1


def _bins(n, o):
    """[o, n] 0/1 matrix of torch's adaptive pooling bins and each bin's size."""
    m = torch.zeros(o, n)
    for i in range(o):
        m[i, (i * n) // o : math.ceil((i + 1) * n / o)] = 1
    return m, m.sum(1)


_adaptive_avg_pool2d = nn.AdaptiveAvgPool2d.forward


def _adaptive_avg_pool2d_bins(self, x):
    """S1: bins summed by H x and x W, divided by the bin areas."""
    oh, ow = (self.output_size, self.output_size) if isinstance(self.output_size, int) else self.output_size
    H, W = x.shape[-2:]
    if H % oh == 0 and W % ow == 0:
        return _adaptive_avg_pool2d(self, x)
    mh, nh = _bins(H, oh)
    mw, nw = _bins(W, ow)
    return mh @ x @ mw.T / (nh[:, None] * nw[None, :])


@contextlib.contextmanager
def rewrites():
    saved = nn.AdaptiveAvgPool2d.forward
    nn.AdaptiveAvgPool2d.forward = _adaptive_avg_pool2d_bins
    try:
        yield
    finally:
        nn.AdaptiveAvgPool2d.forward = saved


# ---------------------------------------------------------------- shared head and tail


def network_input(m, spec):
    """spec [1, S, F, T, 2] -> first_conv_out transposed to (T, F): [1, C, T, F] (the network's input)."""
    _, S, Fr, T, _ = spec.shape
    x = spec.permute(0, 1, 4, 2, 3).reshape(1, S * 2, Fr, T)[:, :, : m.stft.dim_f, :]
    return m.first_conv(m.cac2cws(x)).transpose(-1, -2)


class Output(nn.Module):
    """The network output y [1, C, T, F] and spec [1, S, F, T, 2] -> spec_out [1, N, S, F, T, 2]; pointwise over T
    (rows: frames)."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec, y):
        m = self.m
        _, S, Fr, T, _ = spec.shape
        x = spec.permute(0, 1, 4, 2, 3).reshape(1, S * 2, Fr, -1)[:, :, : m.stft.dim_f, :]
        mix = m.cac2cws(x)
        first_conv_out = m.first_conv(mix)
        x = y.transpose(-1, -2) * first_conv_out
        x = m.cws2cac(m.final_conv(torch.cat([mix, x], 1)))
        N = m.num_target_instruments
        x = x.reshape(1, N, S, 2, m.stft.dim_f, x.shape[-1])
        x = F.pad(x, (0, 0, 0, Fr - m.stft.dim_f))
        return x.permute(0, 1, 2, 4, 5, 3)


def output_stage(model, y, T):
    return Stage("stage_out.onnx", Output(model), ["spec", y], ["spec_out"], rows=(T, {"spec": 3, y: 2, "spec_out": 4}))


# ---------------------------------------------------------------- segm_models (smp Unet, timm features encoder)


class SegmStem(nn.Module):
    def __init__(self, model, stem):
        super().__init__()
        self.m, self.stem = model, stem

    def forward(self, spec):
        return self.stem(network_input(self.m, spec))


class Step(nn.Module):
    """One module applied as is (a timm encoder stage)."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        return self.module(x)


class UnetBlock(nn.Module):
    """smp UnetDecoder block i (decoders/unet/decoder.py UnetDecoder.forward): upsampled to the skip's size (the
    input's for the last block), concatenated with it; the last block also runs the segmentation head."""

    def __init__(self, block, size, head=None):
        super().__init__()
        self.block, self.size, self.head = block, size, head

    def forward(self, x, skip=None):
        x = self.block(x, *self.size, skip_connection=skip)
        return self.head(x) if self.head is not None else x


def segm_stages(model, T):
    unet = model.unet_model
    enc = unet.encoder
    if enc._is_channel_last or enc._is_transformer_style or enc._is_vgg_style:
        raise ValueError(f"segm_models: encoder {model.config.model.encoder_name} has an unported feature layout")
    if type(unet.decoder).__name__ != "UnetDecoder" or not isinstance(unet.decoder.center, nn.Identity):
        raise ValueError("segm_models: only the Unet decoder without a center block is ported")
    if unet.classification_head is not None:
        raise ValueError("segm_models: classification head")
    net = enc.model  # timm FeatureListNet: modules in order, each returns one feature
    names = list(net.return_layers)
    if names != [n for n, _ in net.named_children()]:
        raise ValueError(f"segm_models: encoder feature layers {names} are not its children in order")
    Fd = model.config.audio.dim_f // model.num_subbands
    sizes = [(T, Fd)]
    for _ in names:
        sizes.append((sizes[-1][0] // 2, sizes[-1][1] // 2))
    feats = [f"f{i}" for i in range(1, len(names) + 1)]
    stages = [Stage("stage_stem.onnx", SegmStem(model, getattr(net, names[0])), ["spec"], [feats[0]])]
    for i, n in enumerate(names[1:], 1):
        stages.append(Stage(f"stage_enc{i}.onnx", Step(getattr(net, n)), [feats[i - 1]], [feats[i]]))
    # decoder: head = deepest feature, skips = the others deepest first, the last block without a skip at input size
    blocks = unet.decoder.blocks
    skips = feats[-2::-1]
    x = feats[-1]
    for i, block in enumerate(blocks):
        size = sizes[len(names) - 1 - i]
        last = i == len(blocks) - 1
        out = "y" if last else f"d{i}"
        ins = [x, skips[i]] if i < len(skips) else [x]
        stages.append(Stage(f"stage_dec{i}.onnx", UnetBlock(block, size, unet.segmentation_head if last else None), ins, [out]))
        x = out
    if len(skips) != len(blocks) - 1:
        raise ValueError(f"segm_models: {len(blocks)} decoder blocks for {len(skips)} skips")
    stages.append(output_stage(model, "y", T))
    return stages


# ---------------------------------------------------------------- swin_upernet (transformers UperNet + Swin)


class SwinEmbed(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec):
        h, _ = self.m.swin_upernet_model.backbone.embeddings(network_input(self.m, spec))
        return h


class SwinLayer(nn.Module):
    """SwinEncoder.forward's layer i (always_partition, as SwinBackbone runs it) on [1, H*W, C], and the
    backbone's feature map of it (SwinBackbone.forward: the stage's hidden_states_norms over its states before
    downsampling, as [1, C, H, W])."""

    def __init__(self, backbone, i, size):
        super().__init__()
        self.layer, self.norm, self.size = backbone.encoder.layers[i], backbone.hidden_states_norms[f"stage{i + 1}"], size

    def forward(self, h):
        out, before, _ = self.layer(h, self.size, None, False, True)[:3]
        H, W = self.size
        feat = self.norm(before).view(1, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return (feat, out) if self.layer.downsample is not None else feat


class UperHead(nn.Module):
    """UperNetForSemanticSegmentation.forward after the backbone: decode_head, bilinear resize to the input size
    (the auxiliary head's logits are not returned)."""

    def __init__(self, upernet, size):
        super().__init__()
        self.head, self.size = upernet.decode_head, size

    def forward(self, *feats):
        logits = self.head(list(feats))
        return F.interpolate(logits, size=self.size, mode="bilinear", align_corners=False)


def swin_stages(model, T):
    upernet = model.swin_upernet_model
    backbone = upernet.backbone
    if list(backbone.out_features) != [f"stage{i + 1}" for i in range(len(backbone.encoder.layers))]:
        raise ValueError(f"swin_upernet: backbone out_features {backbone.out_features}")
    Fd = model.config.audio.dim_f // model.num_subbands
    p = backbone.config.patch_size
    if T % p or Fd % p:
        raise ValueError("swin_upernet: the (T, F) plane does not divide into patches")
    size = (T // p, Fd // p)
    stages = [Stage("stage_embed.onnx", SwinEmbed(model), ["spec"], ["h0"])]
    feats = []
    n = len(backbone.encoder.layers)
    for i in range(n):
        feats.append(f"f{i + 1}")
        outs = [feats[-1], f"h{i + 1}"] if i < n - 1 else [feats[-1]]
        stages.append(Stage(f"stage_swin{i + 1}.onnx", SwinLayer(backbone, i, size), [f"h{i}"], outs))
        size = ((size[0] + 1) // 2, (size[1] + 1) // 2)
    stages.append(Stage("stage_head.onnx", UperHead(upernet, (T, Fd)), feats, ["y"]))
    stages.append(output_stage(model, "y", T))
    return stages


def build_stages(info, model, audio, spec):
    T = spec.shape[3]
    return segm_stages(model, T) if info.model_type == "segm_models" else swin_stages(model, T)


def variants(tmp_dir, stages, trace_args, shapes):
    """Staged graphs only: no variants, no coarse plans."""
    return Plans()
