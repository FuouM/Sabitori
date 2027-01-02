"""Sabitori's converter toolkit: what every model converter (`convert.py`, `convert_vr.py`, `convert_apollo.py`)
shares. The converters build the torch model and define its stages; this package exports, rewrites, measures,
verifies and writes them.

    uvr          UVR install, model hash and model data (`uvr_dir`, `model_hash`, `model_data`, `secondary_stem`)
    mdxc_uvr     MDX-C model resolution and torch build, as the installed UVR does it
    vr_uvr       VR Architecture resolution and UVR's VR pipeline (golden harness and exporter)
    deformer     DeFormer checkpoints and upstream code (both downloaded, neither in this repo)
    stem_fission Stem Fission models (weights downloaded, upstream's code vendored)
    apollo_uvr   Apollo resolution and UVR's restore loop
    guard        RAM watchdog, reference torch device (VRAM capped)
    rewrites     source rewrites on torch modules: R1 GLU, R5 GroupNorm, R6 Concat trees
    graph        ONNX graph rewrites: R7 `unroll_rnn_graph`, R11 `pad_conv_channels`; `fold_graph`
    memory       `stage_memory`: activation memory bound of one graph
    stages       `Stage`, the stage trace pass and export, R10 `compose_chain` / `chain_live`
    verify       verification audio, ORT CPU sessions and chain runs, SDR
    manifest     manifest entries, publishing an export folder
    cli          logging, models dir, the converters' per-model job loop

Importing the package puts the vendored model sources (`tools/vendor`) and the golden helpers (`tools/golden`:
resampy 0.2.2, librosa 0.9.2's API) on `sys.path`, as the converters and golden scripts import them. It also makes
torch's CPU allocator return freed memory at once, which only works when it is imported before torch.
"""

import os
import sys

# mimalloc (torch on Windows) keeps freed blocks committed until later allocations purge them: a DeFormer conversion
# held 4 GB of them, enough to trip the RAM watchdog.
os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")

TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _path in (
    os.path.join(TOOLS, "vendor"),  # librosa092_mel
    os.path.join(TOOLS, "vendor", "msst"),  # `models.*` as MSST imports them
    os.path.join(TOOLS, "vendor", "demucs"),  # `demucs.*` (MSST's demucs4ht.py, the Demucs .th checkpoints)
    os.path.join(TOOLS, "vendor", "stem_fission"),  # `stem_fission.*` (Meta's Stem Fission)
    os.path.join(TOOLS, "vendor", "uvr"),  # `lib_v5.*` (MDX23C, VR)
    os.path.join(TOOLS, "vendor", "lucidrains"),  # `bs_roformer.*` (BS-Roformer v2)
    os.path.join(TOOLS, "golden"),  # resampy022, librosa09
):
    if _path not in sys.path:
        sys.path.insert(0, _path)
