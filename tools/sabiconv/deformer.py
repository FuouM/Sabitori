"""Meta's DeFormer (facebookresearch/DeFormer, 12 stems) checkpoints and code, as its own `Separator` runs them.

A checkpoint is an entry of `tools/hf/models.json` with a `deformer` block:

    "deformer": {"repo": "<Hugging Face repo>", "sha256": "<of the file, from the repo's checksums.sha256>"}

Upstream's code and weights are CC-BY-NC 4.0, which Sabitori's AGPL cannot include: nothing of either is in this
repo. `source()` downloads upstream's code at DEFORMER_COMMIT into `<repo>/.references/deformer-src` and puts it on
`sys.path`; `scan()` takes the checkpoints from `<repo>/.references/deformer-weights`, downloading missing ones. The
Hugging Face repo is gated: accept its form in a browser once, then set `HF_TOKEN` or run `huggingface-cli login`
(or put the .pt file into the folder by hand; it is checked the same way).
"""

import dataclasses
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile

from . import TOOLS
from .mdxc_uvr import AttrDict, ModelInfo
from .msst import MODELS_JSON
from .uvr import model_hash

DEFORMER_COMMIT = "479901744958475bca09d0c1e52ae088752fb056"
REFERENCES = os.path.join(os.path.dirname(TOOLS), ".references")
SOURCE_DIR = os.path.join(REFERENCES, "deformer-src")
WEIGHTS_DIR = os.path.join(REFERENCES, "deformer-weights")
MODEL_TYPE = "deformer"
# Upstream slot -> stem name in the style of UVR's ("Wind Inst"); the other slots are capitalised.
STEM_NAMES = {"ac_guitar": "Acoustic Guitar", "e_guitar": "Electric Guitar", "pitched_perc": "Pitched Percussion",
              "sfx": "SFX"}


def stem_name(slot):
    return STEM_NAMES.get(slot, slot[:1].upper() + slot[1:])


def source():
    """Upstream's `deformer` package at DEFORMER_COMMIT, importable."""
    root = os.path.join(SOURCE_DIR, f"DeFormer-{DEFORMER_COMMIT}")
    if not os.path.isdir(root):
        url = f"https://codeload.github.com/facebookresearch/DeFormer/zip/{DEFORMER_COMMIT}"
        with urllib.request.urlopen(url) as r:
            archive = zipfile.ZipFile(io.BytesIO(r.read()))
        partial = SOURCE_DIR + ".partial"
        shutil.rmtree(partial, ignore_errors=True)
        archive.extractall(partial)
        os.makedirs(SOURCE_DIR, exist_ok=True)
        os.replace(os.path.join(partial, os.path.basename(root)), root)
        shutil.rmtree(partial, ignore_errors=True)
    if root not in sys.path:
        sys.path.insert(0, root)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _weights(name, block):
    """The checkpoint's path, downloaded when missing; its sha256 must match. A match is remembered next to the file."""
    path = os.path.join(WEIGHTS_DIR, name)
    if not os.path.isfile(path):
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

        try:
            hf_hub_download(block["repo"], name, local_dir=WEIGHTS_DIR)
        except (GatedRepoError, RepositoryNotFoundError) as e:
            raise SystemExit(f"{name}: https://huggingface.co/{block['repo']} is gated: accept its form while logged in, "
                             f"then set HF_TOKEN or run huggingface-cli login (or put {name} into {WEIGHTS_DIR}). "
                             f"{type(e).__name__}") from e
    stat = os.stat(path)
    stamp, done = f"{block['sha256']} {stat.st_size} {stat.st_mtime_ns}", path + ".checked"
    if os.path.isfile(done):
        with open(done, encoding="utf-8") as f:
            if f.read() == stamp:
                return path
    if (got := _sha256(path)) != block["sha256"]:
        raise SystemExit(f"{path}: sha256 {got}, models.json says {block['sha256']}")
    with open(done, "w", encoding="utf-8") as f:
        f.write(stamp)
    return path


def model_info(path, name):
    """The converter's ModelInfo of a release checkpoint; the config is the one stored in it."""
    source()
    import torch
    from deformer.model import DeFormerConfig

    config = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["config"]
    c = DeFormerConfig(**config)  # validated and completed with upstream's defaults
    if c.sample_rate != 44100 or c.audio_channels != 2:
        raise SystemExit(f"{name}: {c.sample_rate} Hz, {c.audio_channels} channels (Sabitori runs it at 44.1 kHz stereo)")
    cfg = AttrDict(audio={"chunk_size": c.segment_samples, "sample_rate": c.sample_rate},
                   training={"instruments": [stem_name(s) for s in c.sources], "target_instrument": None},
                   model=dataclasses.asdict(c))
    return ModelInfo(path=path, name=name, hash=model_hash(path), data={}, config_name=MODEL_TYPE, cfg=cfg,
                     kind="deformer", model_type=MODEL_TYPE)


def scan(names):
    """The `deformer` entries of models.json that `names` asks for (with or without .pt); all when it is empty."""
    with open(MODELS_JSON, encoding="utf-8") as f:
        known = {n: e for n, e in json.load(f)["models"].items() if "deformer" in e}
    by_stem = {os.path.splitext(n)[0]: n for n in known}
    files = [by_stem.get(n, n) for n in names] or sorted(known)
    if missing := [n for n in files if n not in known]:
        raise SystemExit(f"not a DeFormer entry of {MODELS_JSON}: {', '.join(missing)}")
    infos = []
    for name in files:
        info = model_info(_weights(name, known[name]["deformer"]), name)
        want = known[name]["hash"]
        if want is None:  # the tail hash is only known once someone holds the gated file
            print(f"{name}: models.json has no tail hash yet; set \"hash\": \"{info.hash}\" before publishing", file=sys.stderr)
        elif want != info.hash:
            raise SystemExit(f"{name}: tail hash {info.hash}, models.json says {want}")
        infos.append(info)
    return infos


def _in_chunks(f, x, n):
    """f(x) on `n` rows of axis 0 at a time, written into one output."""
    import torch

    if x.shape[0] <= n or torch.jit.is_tracing():
        return f(x)
    out = torch.empty_like(x)
    for i in range(0, x.shape[0], n):
        out[i : i + n] = f(x[i : i + n])
    return out


def _run_in_row_chunks():
    """Memory only: upstream's attention, MLP and fusion layers on chunks of their batch rows. Rows are independent
    and each runs the same ops, so the values are the same to float rounding. Whole, the MLP of the top fusion level
    alone holds a 10 GB hidden tensor (12 slots x 616 rows x 348 tokens x 1024)."""
    import torch
    from deformer.model import blocks, layers

    attention, mlp, fuse = layers.ResidualAttention.forward, layers.ResidualMLP.forward, blocks.JointFusionLayer._fuse
    if hasattr(attention, "sabitori"):
        return

    def chunked_attention(self, x):
        return _in_chunks(lambda c: attention(self, c), x, 16)

    def chunked_mlp(self, x):
        flat = x.reshape(-1, *x.shape[-2:])
        return _in_chunks(lambda c: mlp(self, c), flat, 64).view(x.shape)

    def fuse_per_slot(self, x, skip):
        out = torch.empty_like(x)
        for k in range(x.shape[0]):
            out[k : k + 1] = fuse(self, x[k : k + 1], skip[k : k + 1])
        return out

    chunked_attention.sabitori = True
    layers.ResidualAttention.forward, layers.ResidualMLP.forward = chunked_attention, chunked_mlp
    blocks.JointFusionLayer._fuse = fuse_per_slot


def build_model(info):
    """Upstream's module with the checkpoint's weights, fp32, eval."""
    source()
    from deformer import load_model

    _run_in_row_chunks()
    return load_model(info.path)
