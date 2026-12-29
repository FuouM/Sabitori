"""UVR's MDX-C model resolution, as the installed UVR (5.6.x roformer build) does it.

Shared by `convert.py` (ONNX export) and `golden/mdxc_reference.py` (torch demix reference).
Reference: `.references/uvr-installed/FINDINGS.md` (decompiled UVR.py / separate.py).

- Model hash: md5 of the last 10000*1024 bytes of the file (whole file if smaller) (UVR.py get_model_hash).
- Hash data: `model_data/<hash>.json` if it exists, else the first `model_data.json` key that contains
  the hash (UVR.py get_model_data). The model is MDX-C when the data has `config_yaml`; the config is
  `model_data/mdx_c_configs/<config_yaml>`, loaded with `yaml.load(FullLoader)` (UVR.py get_yaml_data).
- Class (separate.py:867-892): `model_type` string first; without a known string, `is_roformer` picks
  MelBandRoformer (`num_bands` in cfg.model) or BSRoformer (`freqs_per_bands`); otherwise TFC_TDF_net.
- Checkpoint (separate.py:895-898): `torch.load(map_location='cpu')`, strict `load_state_dict`, eval.
"""

import contextlib
import os
from dataclasses import dataclass

import torch
import yaml

from .uvr import model_data, model_hash

SAMPLE_RATE = 44100  # UVR never resamples MDX-C (prepare_mix loads at 44100)


@contextlib.contextmanager
def cpu_istft():
    """`torch.istft` on CPU (pocketfft) whatever device its input is on. The Roformers' masked spectra carry
    nonzero imaginary parts at DC and Nyquist (up to 56 at DC on becruily_guitar); pocketfft, as UVR's CPU and
    DirectML runs and Sabitori's iSTFT, drops them, while cuFFT's C2R keeps them: the same network output
    inverted on CUDA sits 33 dB from CPU (135 dB with those parts zeroed). The network stays on CUDA."""
    original = torch.istft

    def istft(input, *args, window=None, **kwargs):  # noqa: A002  (torchaudio passes `input=` by keyword)
        out = original(input.cpu(), *args, window=None if window is None else window.cpu(), **kwargs)
        return out.to(input.device)

    torch.istft = istft
    try:
        yield
    finally:
        torch.istft = original


BS = "BS-Roformer"
BS2 = "BS-Roformer v2"
MEL = "MelBand-Roformer"
SCNET = "SCNet"
MDX23C = "MDX23C"
BANDIT = "Bandit"
SUPPORTED = (BS, BS2, MEL, SCNET, MDX23C, BANDIT)
MODEL_SOURCE = {BS: "MSST@2b6f12dfdb", BS2: "lucidrains BS-RoFormer@87576b9096", MEL: "MSST@2b6f12dfdb",
                SCNET: "MSST@7c4d8f908b", MDX23C: "ultimatevocalremovergui@9ffd8f2ec6 lib_v5/tfc_tdf_v3",
                BANDIT: "MSST@9fbe4b6b69 models/bandit"}


class AttrDict(dict):
    """ml_collections.ConfigDict's attribute access, which UVR's TFC_TDF_net reads its config through."""

    def __getattr__(self, name):
        try:
            value = self[name]
        except KeyError as e:
            raise AttributeError(name) from e
        return AttrDict(value) if isinstance(value, dict) else value


# gui_data/constants.py:216-224, classes this repo has not ported.
UNPORTED = {
    "MelBand-Roformer v2": "lucidrains MelBandRoformer @c05f497215 not ported",
    "MelBand-Roformer New": "lucidrains MelBandRoformer @c05f497215 not ported",
    "Bandit v2": "Bandit v2 (MSST bandit_v2 @4918d9810e) not ported",
    "Bandit 2": "Bandit v2 (MSST bandit_v2 @4918d9810e) not ported",
}


def mdx_models_dir(uvr):
    return os.path.join(uvr, "models", "MDX_Net_Models")


def find_hop_size(cfg):
    """separate.py:835 find_hop_size. ml_collections ConfigDict.items() iterates keys sorted."""

    def _find_hop(c):
        if isinstance(c, dict):
            for key in sorted(c):
                value = c[key]
                if key in ("hop_size", "hop_length"):
                    return value
                if isinstance(value, dict):
                    r = _find_hop(value)
                    if r is not None:
                        return r
        return None

    set_chunk = cfg["audio"]["chunk_size"]
    dim_t_c = cfg["inference"].get("dim_t", 256) - 1
    hop = _find_hop(cfg)
    if hop and hop * dim_t_c == set_chunk:
        return hop
    return set_chunk // dim_t_c


def chunk_size(cfg, segment=None):
    """separate.py:901-906: segment 'Default' (or is_mdx_c_seg_def) -> cfg.audio.chunk_size;
    otherwise find_hop_size(cfg) * (segment - 1)."""
    if segment is None:
        return cfg["audio"]["chunk_size"]
    return find_hop_size(cfg) * (segment - 1)


@dataclass
class ModelInfo:
    path: str
    name: str
    hash: str
    data: dict | None
    config_name: str | None = None
    cfg: dict | None = None
    model_type: str | None = None  # effective UVR class (BS, BS2, MEL, SCNET, MDX23C, BANDIT; None if unsupported)
    reason: str | None = None  # why unsupported
    kind: str = "uvr"  # "uvr": the UVR install's model data and YAML; "msst": an MSST checkpoint (sabiconv.msst);
    # "deformer": a DeFormer release checkpoint (sabiconv.deformer); "stemFission": a Stem Fission model
    # (sabiconv.stem_fission)
    msst_config: dict | None = None  # kind "msst": the YAML as MSST ships it (`cfg` spells the stems as UVR does)

    @property
    def supported(self):
        return self.reason is None

    @property
    def target(self):
        return self.cfg["training"].get("target_instrument")

    @property
    def instruments(self):
        return list(self.cfg["training"]["instruments"])

    @property
    def stems(self):
        """Model output order: [target] for single-target models, else training.instruments."""
        return [self.target] if self.target else self.instruments


def resolve(path):
    models_dir = os.path.dirname(os.path.abspath(path))
    h = model_hash(path)
    info = ModelInfo(path=path, name=os.path.basename(path), hash=h, data=model_data(models_dir, h))
    if info.data is None:
        info.reason = "no UVR model data for this hash (UVR would ask for parameters)"
        return info
    if "config_yaml" not in info.data:
        info.reason = "model data has no config_yaml: not an MDX-C model"
        return info
    info.config_name = info.data["config_yaml"]
    cfg_path = os.path.join(models_dir, "model_data", "mdx_c_configs", info.config_name)
    if not os.path.isfile(cfg_path):
        info.reason = f"config {info.config_name} missing"
        return info
    with open(cfg_path) as f:
        info.cfg = yaml.load(f, Loader=yaml.FullLoader)
    mtype = info.data.get("model_type")
    if mtype in SUPPORTED:
        info.model_type = mtype
    elif mtype == "BS-Roformer New":  # constants.py:218, the same class as "BS-Roformer v2"
        info.model_type = BS2
    elif mtype in UNPORTED:
        info.reason = f"{mtype}: {UNPORTED[mtype]}"
    elif info.data.get("is_roformer"):
        mcfg = info.cfg["model"]
        if "num_bands" in mcfg:
            info.model_type = MEL
        elif "freqs_per_bands" in mcfg:
            info.model_type = BS
        else:
            info.reason = "is_roformer without num_bands/freqs_per_bands (UVR: 'Unknown model type in the configuration.')"
    else:
        # separate.py SeperateMDXC.demix: neither Roformer nor a listed class -> TFC_TDF_net (MDX23C)
        info.model_type = MDX23C
    if info.supported:
        info.reason = _check_shape_rules(info)
        if info.reason:
            info.model_type = None
    return info


def _check_shape_rules(info):
    m = info.cfg["model"]
    if info.model_type == SCNET:
        if m.get("audio_channels", 2) != 2:
            return "mono SCNet (UVR feeds stereo)"
        if m.get("win_size", 4096) != m.get("nfft", 4096):
            return "SCNet win_size != nfft is not representable in the manifest"
        n_out = len(m.get("sources", ["drums", "bass", "other", "vocals"]))
    elif info.model_type == MDX23C:
        if info.cfg["audio"].get("num_channels", 2) != 2:
            return "mono MDX23C (UVR feeds stereo)"
        n_out = len(info.stems)  # TFC_TDF_net: 1 output for a target instrument, else one per instrument
    elif info.model_type == BANDIT:
        # MultiMaskBandSplitCoreBase.forward folds the channels into the batch: each runs as a mono item
        if m.get("in_channel", 1) != 1:
            return "Bandit with in_channel != 1 (the export runs each channel as a mono row)"
        if m.get("win_length", 2048) != m.get("n_fft", 2048) or m.get("window_fn", "hann_window") != "hann_window":
            return "Bandit STFT other than a full-length Hann window is not representable in the manifest"
        if not m.get("center", True) or not m.get("onesided", True) or m.get("power") is not None:
            return "Bandit STFT without center/onesided or with power is not representable in the manifest"
        if m.get("mult_add_mask", False) or m.get("cond_dim", 0):
            return "Bandit mult_add_mask / cond_dim not exported"
        n_out = len(m["stems"])
    else:
        if not m.get("stereo", False):
            return "mono roformer (UVR feeds stereo)"
        if m.get("stft_win_length", 2048) != m.get("stft_n_fft", 2048):
            return "stft_win_length != stft_n_fft is not representable in the manifest"
        n_out = m.get("num_stems", 1)
    if n_out != len(info.stems):
        return f"model has {n_out} outputs but UVR maps {len(info.stems)} stems ({info.stems})"
    return None


def build_model(info):
    """The torch module UVR builds for this model (vendored MSST / UVR class), weights loaded strictly, eval."""
    if info.model_type == MDX23C:
        from lib_v5.tfc_tdf_v3 import TFC_TDF_net

        model = TFC_TDF_net(AttrDict(info.cfg), device="cpu")
    elif info.model_type == BANDIT:
        from models.bandit.core.model import MultiMaskMultiSourceBandSplitRNNSimple

        model = MultiMaskMultiSourceBandSplitRNNSimple(**info.cfg["model"])
    elif info.model_type == SCNET:
        from models.scnet.scnet import SCNet

        model = SCNet(**info.cfg["model"])
    elif info.model_type == MEL:
        from models.bs_roformer.mel_band_roformer import MelBandRoformer

        model = MelBandRoformer(**info.cfg["model"])
    elif info.model_type == BS:
        from models.bs_roformer.bs_roformer import BSRoformer

        model = BSRoformer(**info.cfg["model"])
    elif info.model_type == BS2:
        from bs_roformer.bs_roformer import BSRoformer  # lucidrains, value residual

        model = BSRoformer(**info.cfg["model"])
    else:
        raise ValueError(f"{info.name}: unsupported ({info.reason})")
    ckpt = torch.load(info.path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt)
    return model.eval()


def scan(uvr):
    d = mdx_models_dir(uvr)
    return [resolve(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.lower().endswith(".ckpt")]
