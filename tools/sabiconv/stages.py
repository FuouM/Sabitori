"""Stages: a model's body as named graphs that pass tensors between session runs, their trace pass and export
(TorchScript exporter, opset 17), and R10 coarse graphs composed from the stage graphs:

  R10 coarser graphs the runtime uses when their memory bound fits (manifest `plans`), so fewer tensors pass
      through the host. Each coarse graph is the stage graphs copied into one graph (`compose_chain`), row-chunked
      stages once per in-graph row chunk, weights shared between chunks; `chain_live` estimates its live peak.
"""

import math
import os
import warnings

import numpy as np
import torch

from .rewrites import CAT_WIDTH

TRACE_ROWS = 3  # row height stages are traced at: the row axis is free, so the graph is the same at any height


class Stage:
    """One exported graph of a model: `inputs` and `outputs` are tensor names shared between stages.

    `rows = (size, {tensor: axis})`: the stage is independent along one axis of size `size`, at `axis` of each
    named input and output; its graph leaves those axes free (dimension `rows`) and the runtime feeds it slices
    of any height. `chunk`: which in-graph chunk height `compose_chain` / `chain_live` apply to a row-sliced
    stage: "time" (a time transformer, rows = bands: `time_rows`), "freq" (a frequency transformer, rows = frames:
    `freq_rows`), or None (composed whole)."""

    def __init__(self, file, module, inputs, outputs, rows=None, chunk=None):
        self.file, self.module, self.inputs, self.outputs, self.rows = file, module, inputs, outputs, rows
        self.chunk = chunk
        self.webgpu_file = None  # R7: a second graph of this stage for the WebGPU backend
        self.directml_file = None  # R9: a second graph of this stage for the DirectML backend
        # DirectML runs this stage unfused (manifest `directmlUnfused`): fused, PolarFormer's and BS-Mamba2's freq
        # transformers hang the GPU
        self.directml_unfused = False
        # a measured WebGPU pool factor for this stage's run (manifest `webgpuPoolFactor`), when the planner's 3.5x
        # is too low
        self.webgpu_pool_factor = None
        self.repeats = None  # the stage whose graph this one runs again (`again`)

    def again(self, inputs, outputs):
        """This stage's graph run once more, on other tensors (Stem Fission's refinement passes): `inputs` and `outputs`
        stand for this stage's, in order. Nothing is exported or measured twice, and the runtime loads one session for
        all runs (manifest `graphInputs` / `graphOutputs`)."""
        names = dict(zip([*self.inputs, *self.outputs], [*inputs, *outputs]))
        rows = (self.rows[0], {names[n]: axis for n, axis in self.rows[1].items()}) if self.rows else None
        st = Stage(self.file, self.module, inputs, outputs, rows, self.chunk)
        st.repeats = self
        return st

    @property
    def graph_inputs(self):
        """The graph's own names of `inputs`."""
        return self.repeats.inputs if self.repeats else self.inputs

    @property
    def graph_outputs(self):
        return self.repeats.outputs if self.repeats else self.outputs

    def copy_graph(self):
        """Takes over what became known of the repeated stage's graph since `again`: variants, flags, memory."""
        if self.repeats:
            for k in ("webgpu_file", "directml_file", "directml_unfused", "webgpu_pool_factor", "memory", "webgpu_memory"):
                if hasattr(self.repeats, k):
                    setattr(self, k, getattr(self.repeats, k))


def live_after(chain, i):
    """Tensor names a stage after stage i of `chain` reads, plus the model's inputs and outputs: the spectrogram in
    and out, and the Demucs hybrids' waveform in and out (`mix`, `wave_out`)."""
    return {n for st in chain[i + 1 :] for n in st.inputs} | {"spec", "spec_out", "mix", "wave_out"}


def trace_pass(stages, feeds, device):
    """Each stage's trace inputs: the activations before it (from `feeds`, {name: tensor}: the model's inputs), from
    the stages' torch forward on `device`; sliced stages are traced on TRACE_ROWS rows of them (tracing runs the
    forward on CPU: at full height the exports took minutes). A repeated stage (`Stage.again`) does not run: nothing is
    traced from it, and zeros of its outputs' shapes stand in for what later stages are traced on. Returns (trace args
    per stage, None for a repeated one; full shape of every chain tensor)."""
    for st in stages:
        st.module.to(device)
    env = {n: v.to(device) for n, v in feeds.items()}
    shapes, trace_args = {n: list(v.shape) for n, v in feeds.items()}, []
    for i, st in enumerate(stages):
        if st.repeats:
            trace_args.append(None)
            for n, first in zip(st.outputs, st.repeats.outputs):
                shapes[n] = shapes[first]
                env[n] = torch.zeros(shapes[n], device=device)
            env = {k: v for k, v in env.items() if k in live_after(stages, i)}
            continue
        full = [env[n] for n in st.inputs]
        small = [v.narrow(st.rows[1][n], 0, min(TRACE_ROWS, st.rows[0])) for n, v in zip(st.inputs, full)] if st.rows else full
        trace_args.append([v.cpu().clone() for v in small])  # SCNet's fusion layers add in place
        outs = st.module(*full)
        for n, v in zip(st.outputs, outs if isinstance(outs, tuple) else (outs,)):
            env[n], shapes[n] = v, list(v.shape)
        env = {k: v for k, v in env.items() if k in live_after(stages, i)}
    env = full = small = outs = None
    for st in stages:
        st.module.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return trace_args, shapes


def export_stage(tmp_dir, module, args, file, inputs, outputs, rows=None):
    """One graph, static shapes except the row axis (`rows` as Stage.rows: dimension `rows`)."""
    dynamic = {n: {rows[1][n]: "rows"} for n in inputs + outputs} if rows else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(module.eval(), tuple(args), os.path.join(tmp_dir, file), input_names=inputs,
                          output_names=outputs, dynamic_axes=dynamic, opset_version=17,
                          do_constant_folding=True, dynamo=False)


def compose_chain(tmp_dir, chain, files, shapes, time_rows, freq_rows, out_file, inputs, outputs):
    """R10: the chain's stage graphs (`files`, row axis free) copied into one static-shape graph: transformer
    stages once per row chunk (every input sliced along its row axis, every output concatenated, Concats at most
    CAT_WIDTH wide, weights shared between chunks), so the attention scores and feed-forward hidden of a whole
    layer (1.3 GB and 0.4 GB) never exist at once.
    The same graph tracing the chained modules gives, without tracing them again (the whole BS-Roformer
    graph's trace ran a full chunk on CPU and took minutes). `shapes`: full shape of every chain tensor."""
    import onnx
    from onnx import helper, numpy_helper

    nodes, inits = [], []

    def const(name, vals):
        inits.append(numpy_helper.from_array(np.array(vals, dtype=np.int64), name))
        return name

    for si, (st, f) in enumerate(zip(chain, files)):
        g = onnx.load(os.path.join(tmp_dir, f)).graph
        tag = f"s{si}"
        weights = {i.name for i in g.initializer}
        for i in g.initializer:
            i.name = f"{tag}/{i.name}"
            inits.append(i)
        if any(attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for n in g.node for attr in n.attribute):
            raise RuntimeError(f"{f}: control-flow subgraphs are not composable")

        def instance(prefix, rename):
            def name(x):
                if not x or x in rename:
                    return rename.get(x, x)
                return f"{tag}/{x}" if x in weights else f"{prefix}/{x}"

            for n in g.node:
                m = onnx.NodeProto()
                m.CopyFrom(n)
                m.name = f"{prefix}/{n.name}"
                m.input[:] = [name(x) for x in n.input]
                m.output[:] = [name(x) for x in n.output]
                nodes.append(m)

        rows = {"time": time_rows, "freq": freq_rows}.get(st.chunk)
        if rows is None:
            instance(tag, {n: n for n in st.inputs + st.outputs})
            continue
        size, axes = st.rows
        parts = {y: [] for y in st.outputs}
        for k, r in enumerate(range(0, size, rows)):
            p = f"{tag}c{k}"
            rename = {}
            for j, x in enumerate(st.inputs):
                nodes.append(helper.make_node("Slice", [x, const(f"{p}/starts{j}", [r]), const(f"{p}/ends{j}", [min(r + rows, size)]),
                                                        const(f"{p}/axes{j}", [axes[x]])], [f"{p}/in{j}"], name=f"{p}/slice{j}"))
                rename[x] = f"{p}/in{j}"
            for j, y in enumerate(st.outputs):
                rename[y] = f"{p}/out{j}"
                parts[y].append(rename[y])
            instance(p, rename)
        for j, y in enumerate(st.outputs):
            outs, level = parts[y], 0
            while len(outs) > 1:
                groups = [outs[i : i + CAT_WIDTH] for i in range(0, len(outs), CAT_WIDTH)]
                last = len(groups) == 1
                nxt = []
                for g_i, grp in enumerate(groups):
                    if len(grp) == 1:
                        nxt.append(grp[0])
                        continue
                    out = y if last else f"{tag}/o{j}cat{level}_{g_i}"
                    nodes.append(helper.make_node("Concat", grp, [out], name=f"{tag}/o{j}concat{level}_{g_i}", axis=axes[y]))
                    nxt.append(out)
                outs, level = nxt, level + 1
            if outs[0] != y:
                nodes.append(helper.make_node("Identity", outs, [y], name=f"{tag}/o{j}identity"))

    float32 = onnx.TensorProto.FLOAT
    graph = helper.make_graph(nodes, os.path.splitext(out_file)[0], [helper.make_tensor_value_info(n, float32, shapes[n]) for n in inputs],
                              [helper.make_tensor_value_info(n, float32, shapes[n]) for n in outputs], inits)
    first = onnx.load(os.path.join(tmp_dir, files[0]), load_external_data=False)
    model = helper.make_model(graph, opset_imports=first.opset_import, producer_name="sabitori-convert")
    model.ir_version = first.ir_version  # make_model writes the onnx package's newest IR, newer than ORT reads
    onnx.save(model, os.path.join(tmp_dir, out_file))


def chain_live(chain, shapes, time_rows, freq_rows):
    """Estimated live peak of `chain` composed with in-graph chunks of `time_rows` bands / `freq_rows` frames
    (`compose_chain`), from the stages' measured memory: per stage its live memory at the chunk height (whole
    for the other stages), plus at full size its own inputs and outputs and every tensor already produced that a
    later stage reads. Picks the chunk size only (the manifest gets the measured peak); BS-Roformer v2 at T 1101
    measured 8-11% above it."""
    nbytes = lambda n: 4 * math.prod(shapes[n])  # noqa: E731
    peak, produced = 0, {n for st in chain for n in st.inputs} - {n for st in chain for n in st.outputs}
    for i, st in enumerate(chain):
        produced |= set(st.outputs)
        rows = {"time": time_rows, "freq": freq_rows}.get(st.chunk)
        size = st.rows[0] if st.rows else 0
        live = st.memory["fixed"] + st.memory["perRow"] * (min(rows, size) if rows else size)
        held = (produced & {n for later in chain[i + 1 :] for n in later.inputs}) | set(st.inputs) | set(st.outputs)
        peak = max(peak, live + sum(nbytes(n) for n in held))
    return peak
