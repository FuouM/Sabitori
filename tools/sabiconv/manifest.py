"""Manifests: stage entries, the single-file check and publishing an export folder (`<out>.partial` -> `<out>`)."""

import json
import os
import shutil


def stage_entry(out_dir, st):
    """Manifest entry of one stage."""
    e = {"onnx": st.file}
    if st.webgpu_file:
        e["onnxWebgpu"] = st.webgpu_file
    if st.directml_file:
        e["onnxDirectml"] = st.directml_file
    e["inputs"], e["outputs"] = st.inputs, st.outputs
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
