"""Manifests: stage entries, the single-file check and publishing an export folder (`<out>.partial` -> `<out>`)."""

import json
import os
import shutil

# MDX-C/Apollo manifest formats Sabitori reads: 3, and 4 for an export that needs what format-3 readers (Sabitori
# 0.1.1) do not know and would silently ignore: the `msst` block, a stage's `directmlUnfused` (ignored, the GPU
# hangs), a stage's `webgpuPoolFactor` or the top-level `stagesPoolFactor` (ignored, the bound falls short of the
# peak), the STFT's
# `center`/`padLeft`/`dropNyquist`/`layout`/window `hannInterior`, a repeated stage's `graphInputs`/`graphOutputs`, or
# the `chunking`/`waveInput`/`waveOutput` of the Demucs hybrids, DeFormer and Stem Fission (ignored, wrong audio).
# Readers before Stem Fission refuse its exports by their `chunking`. Exports that
# need none of it stay format 3, byte-identical.
MDXC_FORMATS = (3, 4)


def mdxc_format(m):
    """The manifest format `m` (a manifest dict) needs: 4 when it uses a format-4 field, else 3."""
    stft = m.get("stft", {})
    new = ("msst" in m or m.get("normalize")
           or any(k in m for k in ("chunking", "waveInput", "waveOutput", "subband", "stagesPoolFactor"))
           or any(s.get("directmlUnfused") or "webgpuPoolFactor" in s or "graphInputs" in s for p in [m, *m.get("plans", [])] for s in p.get("stages", []))
           or any(k in stft for k in ("center", "padLeft", "dropNyquist", "layout")) or stft.get("window") == "hannInterior")
    return 4 if new else 3


def stage_entry(out_dir, st):
    """Manifest entry of one stage."""
    e = {"onnx": st.file}
    if st.webgpu_file:
        e["onnxWebgpu"] = st.webgpu_file
    if st.directml_file:
        e["onnxDirectml"] = st.directml_file
    if st.directml_unfused:
        e["directmlUnfused"] = True
    if st.webgpu_pool_factor:
        e["webgpuPoolFactor"] = st.webgpu_pool_factor
    e["inputs"], e["outputs"] = st.inputs, st.outputs
    if st.repeats:
        e["graphInputs"], e["graphOutputs"] = st.graph_inputs, st.graph_outputs
    if st.rows:
        e["rows"] = {"size": st.rows[0], "axes": st.rows[1]}
    e["memory"], e["weights"] = st.memory, os.path.getsize(os.path.join(out_dir, st.file))
    if st.webgpu_file:
        e["webgpuMemory"] = st.webgpu_memory
        e["webgpuWeights"] = os.path.getsize(os.path.join(out_dir, st.webgpu_file))
    return e


def plan_entries(out_dir, plans, pool_factor=None):
    """Manifest `plans`: per (backends, DirectML graph fusion, stage chain) its stage entries; `pool_factor` (a
    measured DirectML/CPU pool factor replacing the planner's default) on every plan when given."""
    return [{"backends": backends, "dmlGraphFusion": fusion, **({"poolFactor": pool_factor} if pool_factor else {}),
             "stages": [stage_entry(out_dir, st) for st in chain]} for backends, fusion, chain in plans]


def check_single_file(tmp_dir, files):
    """Fails when the export wrote anything besides `files` (external data: the manifest needs single-file graphs)."""
    extra = sorted(set(os.listdir(tmp_dir)) - set(files))
    if extra:
        raise RuntimeError(f"export wrote external data {extra}; the manifest needs single-file graphs")


def publish(tmp_dir, out_dir, manifest):
    """Writes `manifest.json` into the finished export and moves it from `<out>.partial` to `<out>`."""
    with open(os.path.join(tmp_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp_dir, out_dir)
