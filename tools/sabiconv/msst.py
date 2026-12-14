"""MSST (ZFTurbo/Music-Source-Separation-Training) checkpoints that UVR does not list, as MSST's own inference runs them.

A checkpoint is an entry of `tools/hf/models.json` (the publishing credits: file name, tail hash, author, license)
with an `msst` block:

    "msst": {"modelType": "<MSST model_type>", "config": "<YAML URL>", "weights": "<checkpoint URL>"}

`scan()` downloads every such checkpoint and its YAML into `<repo>/.references/msst-weights/` (once; the
checkpoint's tail hash must match the entry), and resolves it into the `ModelInfo` the MDX-C converter takes:
no UVR model data (`data` = {}), the YAML loaded as MSST's `load_config` does (attribute access through `AttrDict`),
`model_type` = the MSST key, the chunk MSST's `demix` uses (`inference.chunk_size`, else `audio.chunk_size`).
`build_model` builds MSST's class through the family's `build_msst(info)` (as `utils/settings.py`
get_model_from_config does, vendored sources in `tools/vendor/msst`) and loads the weights as
`load_start_checkpoint` does for inference (strict).
"""

import copy
import json
import os
import shutil
import urllib.request

import torch
import yaml

from . import TOOLS
from .mdxc_uvr import AttrDict, ModelInfo
from .uvr import model_hash

MSST_COMMIT = "3e6b5011d1"  # ZFTurbo/Music-Source-Separation-Training sources vendored for the MSST-only families
MODELS_JSON = os.path.join(TOOLS, "hf", "models.json")
WEIGHTS_DIR = os.path.join(os.path.dirname(TOOLS), ".references", "msst-weights")
SAMPLE_RATE = 44100
# model types whose export runs at the config's audio.sample_rate (manifest `sampleRate`; the engine resamples the mix
# to it and writes the stems at it, as MSST's inference loads at the config's rate and writes at it)
OWN_RATE_TYPES = ("sub_roformer",)


def entries():
    """{file: credit entry} of every models.json entry with an `msst` block."""
    with open(MODELS_JSON, encoding="utf-8") as f:
        models = json.load(f)["models"]
    return {name: e for name, e in models.items() if "msst" in e}


def _download(url, path):
    if os.path.isfile(path):
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".partial"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, path)
    return path


def stem_name(s):
    return s[:1].upper() + s[1:]


def chunk_size(cfg, model_type):
    """utils/model_utils.py demix: in demucs mode (model_type htdemucs) training.samplerate * training.segment; in
    generic mode inference.chunk_size when the config has it, else audio.chunk_size."""
    if model_type == "htdemucs":
        size = cfg["training"]["samplerate"] * cfg["training"]["segment"]
        if size != int(size):
            raise SystemExit(f"demucs chunk samplerate * segment = {size} is not a whole number of samples")
        return int(size)
    inference = cfg.get("inference") or {}
    return inference["chunk_size"] if "chunk_size" in inference else cfg["audio"]["chunk_size"]


def sample_rate(cfg):
    """inference.py:63: the rate MSST loads the mix at (and writes the stems at)."""
    return int(cfg["audio"].get("sample_rate", SAMPLE_RATE))


def normalize(cfg):
    """inference.py:105-107: `inference.normalize: true` runs the model on the track normalised by its mono mix's
    mean and std (manifest `normalize`)."""
    return (cfg.get("inference") or {}).get("normalize") is True


def resolve(name, entry, ported):
    """`ported(model_type)`: the converter has a family for it (None: no check, for the golden harness)."""
    m = entry["msst"]
    path = _download(m["weights"], os.path.join(WEIGHTS_DIR, name))
    h = model_hash(path)
    if h != entry["hash"]:
        raise SystemExit(f"{name}: downloaded checkpoint has tail hash {h}, models.json says {entry['hash']}")
    config_name = os.path.basename(m["config"].split("?")[0])
    cfg_path = _download(m["config"], os.path.join(WEIGHTS_DIR, config_name))
    with open(cfg_path, encoding="utf-8") as f:
        cfg = AttrDict(yaml.load(f, Loader=yaml.FullLoader))
    # Stem names as UVR's own MDX-C configs spell MSST's ("vocals" -> "Vocals", "hh" -> "Hh"): the app pairs and
    # labels stems by these names. The manifest keeps the YAML verbatim (`msst.config`).
    verbatim = copy.deepcopy(dict(cfg))
    t = cfg["training"]
    t["instruments"] = [stem_name(s) for s in t["instruments"]]
    if t.get("target_instrument"):
        t["target_instrument"] = stem_name(t["target_instrument"])
    # inference.py:213-215: a `training.model_type` in the config replaces the one asked for
    model_type = cfg["training"]["model_type"] if "model_type" in cfg["training"] else m["modelType"]
    info = ModelInfo(path=path, name=name, hash=h, data={}, config_name=config_name, cfg=cfg, kind="msst",
                     msst_config=verbatim)
    if ported is None or ported(model_type):
        info.model_type = model_type
    else:
        info.reason = f"MSST model_type {model_type!r} is not ported"
    if info.supported and sample_rate(cfg) != SAMPLE_RATE and model_type not in OWN_RATE_TYPES:
        info.reason, info.model_type = f"sample rate {cfg['audio']['sample_rate']} (Sabitori runs MDX-C at 44.1 kHz)", None
    return info


def scan(names, ported):
    """The entries `names` asks for (file names, with or without extension), in that order; all when it is empty.
    Only those are downloaded."""
    known = entries()
    if not names:
        return [resolve(name, e, ported) for name, e in sorted(known.items())]
    by_stem = {os.path.splitext(n)[0]: n for n in known}
    missing = [n for n in names if n not in known and n not in by_stem]
    if missing:
        raise SystemExit(f"not an MSST entry of {MODELS_JSON}: {', '.join(missing)}")
    return [resolve(n if n in known else by_stem[n], known[n if n in known else by_stem[n]], ported) for n in names]


def build_model(info, build):
    """MSST's module for `info` (`build(info)`: the family's constructor call), weights loaded strictly as
    load_start_checkpoint (inference) does, in fp32 (some checkpoints are stored in fp16), eval."""
    model = build(info)
    model.load_state_dict(state_dict(info.path))
    return model.float().eval()


def state_dict(path):
    """The checkpoint's weights as load_start_checkpoint (inference) loads them; a `.safetensors` checkpoint
    (SubRoformer, which MSST's torch.load cannot read) is its tensors, loaded with safetensors."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        ckpt = load_file(path)
    else:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        for key in ("state", "state_dict", "model_state_dict"):
            if key in ckpt:
                ckpt = ckpt[key]
    return {k.replace("_orig_mod.", ""): v for k, v in ckpt.items()}  # strip_compile_prefix
