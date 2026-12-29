"""Meta's Stem Fission (facebookresearch/stem-fission) models, as its own `StemSeparator` runs them.

A model is an entry of `tools/hf/models.json` with a `stemFission` block:

    "stemFission": {"model": "<key of upstream's MODELS>", "stems": [...], "passes": N}

`stems` (optional) keeps only the separators of those stems: v1-Large has one network per stem. `passes` (optional):
v1-Large's refinement passes, 3 as upstream's `high` and `highest` quality unless given. Upstream's code and weights are
MIT (the audio encoders' weights derive from PupuM2D, MIT): the code is vendored, unmodified, in
`tools/vendor/stem_fission`. A model's weights are several files, an audio encoder and its separators. `scan()` downloads
missing ones into `<repo>/.references/stem-fission-weights` and checks them against the sha256 prefix upstream puts into
their names; `<entry>.json` there lists the files of an entry and remembers that they matched.
"""

import dataclasses
import hashlib
import json
import os
import sys

from . import TOOLS
from .mdxc_uvr import AttrDict, ModelInfo
from .msst import MODELS_JSON, _download
from .uvr import model_hash

STEM_FISSION_COMMIT = "68b464ecb92f6d6b60747e52a46279b77e401db5"
WEIGHTS_DIR = os.path.join(os.path.dirname(TOOLS), ".references", "stem-fission-weights")
MODEL_TYPE = "stem_fission"
DEFAULT_PASSES = 3


def stem_name(s):
    return s[:1].upper() + s[1:]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def select(block):
    """(upstream's Model, {stems: weights file} of the separators to run, passes) of a `stemFission` block."""
    from stem_fission import MODELS

    spec = MODELS[block["model"]]
    wanted = block.get("stems")
    separators = {names: f for names, f in spec.separator_weights.items() if wanted is None or set(names) & set(wanted)}
    if wanted is not None and sorted(wanted) != sorted(s for names in separators for s in names):
        raise SystemExit(f"{block['model']}: no separators for exactly the stems {wanted}")
    passes = block.get("passes", DEFAULT_PASSES) if spec.separator.refinement_passes else 1
    return spec, separators, passes


def _weights(name, files):
    """The entry's weights in WEIGHTS_DIR, downloaded when missing, checked; returns (the entry's list file, tail hash:
    UVR's hash of the only file, or the md5 of every file's in order)."""
    from stem_fission.models import WEIGHTS_URL

    listing, seen = os.path.join(WEIGHTS_DIR, f"{name}.json"), {}
    if os.path.isfile(listing):
        with open(listing, encoding="utf-8") as f:
            seen = json.load(f)["files"]
    checked = {}
    for file in files:
        path = _download(f"{WEIGHTS_URL}/{file}", os.path.join(WEIGHTS_DIR, file))
        stat = os.stat(path)
        entry = {"size": stat.st_size, "mtime": stat.st_mtime_ns}
        if seen.get(file) != entry:
            prefix, got = os.path.splitext(file)[0].rsplit("-", 1)[1], _sha256(path)
            if not got.startswith(prefix):
                raise SystemExit(f"{path}: sha256 {got}, expected {prefix}... (delete it to download it again)")
        checked[file] = entry
    if checked != seen:
        with open(listing, "w", encoding="utf-8") as f:
            json.dump({"files": checked}, f, indent=2)
    hashes = [model_hash(os.path.join(WEIGHTS_DIR, file)) for file in files]
    return listing, hashes[0] if len(hashes) == 1 else hashlib.md5("".join(hashes).encode()).hexdigest()


def model_info(name, block, path=None, tail_hash=""):
    """The converter's ModelInfo of an entry. Stems as Sabitori names them: every separated stem and v1-Large's
    `other`, which the export computes; a single stem is the target, and the engine writes the mix minus it beside it
    (upstream's `residual`): Vocals and Instrumental, No Reverb and Reverb."""
    from stem_fission.pipeline import CHUNK_LENGTH
    from stem_fission.separator import SAMPLE_RATE

    spec, separators, passes = select(block)
    stems = [s for names in separators for s in names]
    if spec.residual == "reverb":
        instruments, target = ["No Reverb", "Reverb"], "No Reverb"
    elif len(stems) == 1:
        instruments = [stem_name(stems[0]), "Instrumental" if stems == ["vocals"] else f"No {stem_name(stems[0])}"]
        target = instruments[0]
    else:
        instruments, target = [stem_name(s) for s in stems], None
        if spec.residual:
            instruments.append(stem_name(spec.residual))
    cfg = AttrDict(audio={"chunk_size": CHUNK_LENGTH, "sample_rate": SAMPLE_RATE},
                   training={"instruments": instruments, "target_instrument": target},
                   model={**dataclasses.asdict(spec.separator), "passes": passes, "block": dict(block)})
    return ModelInfo(path=path, name=name, hash=tail_hash, data={}, config_name=block["model"], cfg=cfg,
                     kind="stemFission", model_type=MODEL_TYPE)


def scan(names):
    """The `stemFission` entries of models.json that `names` asks for; all when it is empty."""
    with open(MODELS_JSON, encoding="utf-8") as f:
        known = {n: e for n, e in json.load(f)["models"].items() if "stemFission" in e}
    if missing := [n for n in names if n not in known]:
        raise SystemExit(f"not a Stem Fission entry of {MODELS_JSON}: {', '.join(missing)} (there are: {', '.join(known)})")
    infos = []
    for name in names or sorted(known):
        block = known[name]["stemFission"]
        spec, separators, _ = select(block)
        path, tail_hash = _weights(name, [spec.encoder_weights, *separators.values()])
        want = known[name]["hash"]
        if want is None:  # only known once someone holds the files
            print(f"{name}: models.json has no tail hash yet; set \"hash\": \"{tail_hash}\" before publishing", file=sys.stderr)
        elif want != tail_hash:
            raise SystemExit(f"{name}: tail hash {tail_hash}, models.json says {want}")
        infos.append(model_info(name, block, path, tail_hash))
    return infos


def chunk_mode(info):
    """The manifest's `chunking`: StemSeparator._separate_song with or without `extend_edges`."""
    return "stemFission" if select(info.cfg.model.block)[0].extend_edges else "stemFissionFlush"


def _network(module, config, file):
    """models.load_pretrained in fp32 from the checked file; its pages are read from disk as they are used, so a second
    copy of the model (the converter's reference) costs no memory."""
    import torch

    state = torch.load(os.path.join(WEIGHTS_DIR, file), map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        network = module(config)
    network.load_state_dict({k: v.to(torch.float32) for k, v in state.items()}, assign=True)
    return network.eval().requires_grad_(False)


def build_model(info):
    """The entry's networks as one module: chunk [1, 2, samples] -> [1, stems, 2, samples] in the manifest's order, by
    upstream's own forwards (StemSeparator._separate_chunk)."""
    from stem_fission.encoder import AudioEncoder
    from stem_fission.separator import Separator

    _run_in_row_chunks()
    spec, separators, passes = select(info.cfg.model.block)
    encoder = _network(AudioEncoder, spec.encoder, spec.encoder_weights)
    networks = {"_".join(names) if len(names) == 1 else "stems": _network(Separator, spec.separator, f)
                for names, f in separators.items()}
    return model_of(encoder, networks, passes, residual=len(networks) > 1)


def model_of(encoder, separators, passes, residual):
    import torch
    from torch import nn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.separators = encoder, nn.ModuleDict(separators)
            self.passes, self.residual = passes, residual

        def forward(self, chunk):
            features = self.encoder(chunk)
            stems = torch.cat([s(chunk, features, self.passes) for s in self.separators.values()], dim=1)
            return torch.cat((stems, chunk.unsqueeze(1) - stems.sum(1, keepdim=True)), dim=1) if self.residual else stems

    return Model()


def _run_in_row_chunks(rows=32):
    """Memory only: the separator's transformer blocks and spectral attention on chunks of their batch rows. Rows are
    independent and each runs the same ops, so the values are the same to float rounding. Whole, one feed-forward
    hidden tensor of v1-Large takes 1.7 GB."""
    import torch
    from stem_fission import separator

    block, spectral = separator.TransformerBlock.forward, separator.SpectralAttention.forward
    if hasattr(block, "sabitori"):
        return

    def chunked_block(self, x, rotary):
        if torch.jit.is_tracing() or len(x) <= rows:
            return block(self, x, rotary)
        out = torch.empty_like(x)
        for i in range(0, len(x), rows):
            out[i : i + rows] = block(self, x[i : i + rows], rotary)
        return out

    def chunked_spectral(self, x):
        if torch.jit.is_tracing() or x.shape[1] <= rows:
            return spectral(self, x)
        return torch.cat([spectral(self, x[:, i : i + rows]) for i in range(0, x.shape[1], rows)], dim=1)

    chunked_block.sabitori = True
    separator.TransformerBlock.forward, separator.SpectralAttention.forward = chunked_block, chunked_spectral
