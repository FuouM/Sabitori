"""MDX23C (ultimatevocalremovergui@9ffd8f2ec6 lib_v5/tfc_tdf_v3; MSST model_type 'mdx23c': the vendored MSST
models/mdx23c_tfc_tdf_v3.py, the same modules) as one stage: convolutions over the whole (time, frequency) plane do
not slice into rows. Every conv's Cin is a multiple of 4 (R11 not needed)."""

import contextlib

import torch
import torch.nn.functional as F
from torch import nn

from sabiconv.stages import Stage

from . import Plans

GEOMETRY = "mdx23c"
CPU_STAGE_PASS = False
VERIFY_PLANS = False  # no coarse plans

rewrites = contextlib.nullcontext


def build_msst(info):
    """utils/settings.py get_model_from_config, model_type 'mdx23c': TFC_TDF_net(config)."""
    from models.mdx23c_tfc_tdf_v3 import TFC_TDF_net  # vendor/msst @ MSST_COMMIT

    return TFC_TDF_net(info.cfg)


class Mdx23cCore(nn.Module):
    """TFC_TDF_net.forward (tfc_tdf_v3.py) between its STFT and iSTFT: spec [1, S, F, T, 2] -> spec_out
    [1, N, S, F, T, 2]. Its STFT's channels are (s, re/im) cropped to dim_f bins; its iSTFT zero-pads the bins back."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec):
        m = self.m
        _, S, Fr, T, _ = spec.shape
        x = spec.permute(0, 1, 4, 2, 3).reshape(1, S * 2, Fr, T)[:, :, : m.stft.dim_f, :]
        mix = x = m.cac2cws(x)
        first_conv_out = x = m.first_conv(x)
        x = x.transpose(-1, -2)
        encoder_outputs = []
        for block in m.encoder_blocks:
            x = block.tfc_tdf(x)
            encoder_outputs.append(x)
            x = block.downscale(x)
        x = m.bottleneck_block(x)
        for block in m.decoder_blocks:
            x = block.upscale(x)
            x = torch.cat([x, encoder_outputs.pop()], 1)
            x = block.tfc_tdf(x)
        x = x.transpose(-1, -2)
        x = x * first_conv_out
        x = m.cws2cac(m.final_conv(torch.cat([mix, x], 1)))
        N = m.num_target_instruments
        x = x.reshape(1, N, S, 2, m.stft.dim_f, T)
        x = F.pad(x, (0, 0, 0, Fr - m.stft.dim_f))
        return x.permute(0, 1, 2, 4, 5, 3)


def build_stages(info, model, audio, spec):
    return [Stage("model.onnx", Mdx23cCore(model), ["spec"], ["spec_out"])]


def variants(tmp_dir, stages, trace_args, shapes):
    """The single stage is the whole model: no variants, no coarse plans."""
    return Plans()
