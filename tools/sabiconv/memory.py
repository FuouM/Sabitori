"""Activation memory bounds of exported graphs, which the manifest carries and the runtime plans against."""

import math
import os


def stage_memory(path, sliced, dim="rows"):
    """Peak activation memory of one run: the graph walked in node order, each output allocated when its node
    runs and freed after its last reader (what ORT's allocation planner and the EPs' pools hold). fp32 sizes from
    shape inference on an ORT-folded copy; a tensor without a static shape counts as large as the largest one.
    Row-sliced stages (free dimension `dim`): bytes per row and the row-independent rest, from the peaks at 1 and 2
    rows; likewise for the widest single tensor (`widest*`; the WebGPU EP caches buffers only up to ~160 MB).
    Weights are not included (the manifest's `weights`)."""
    import onnx
    import onnxruntime as ort
    from onnx import shape_inference

    def peak(rows):
        # Shape inference alone cannot follow the transformers' computed Reshapes; ORT's basic optimization
        # (constant folding with `rows` pinned) leaves a graph whose shapes are all static.
        folded = path + f".rows{rows}.tmp"
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.enable_cpu_mem_arena = False
        if rows is not None:
            so.add_free_dimension_override_by_name(dim, rows)
        so.optimized_model_filepath = folded
        ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        try:
            model = shape_inference.infer_shapes(onnx.load(folded))
        finally:
            os.remove(folded)
        g = model.graph
        infos = {vi.name: vi for vi in list(g.input) + list(g.value_info) + list(g.output)}
        weights = {i.name for i in g.initializer}

        def size(name):
            tt = infos[name].type.tensor_type if name in infos else None
            if tt is None or not tt.HasField("shape") or any(d.dim_value <= 0 for d in tt.shape.dim):
                return None
            return math.prod(d.dim_value for d in tt.shape.dim) * onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type).itemsize

        known = [s for s in (size(o) for n in g.node for o in n.output if o) if s is not None]
        largest = max(known, default=0)
        nbytes = lambda name: size(name) if size(name) is not None else largest  # noqa: E731
        last = {}
        for i, n in enumerate(g.node):
            for x in n.input:
                last[x] = i
        for o in g.output:
            last[o.name] = len(g.node)
        live = sum(nbytes(i.name) for i in g.input if i.name not in weights)
        top = live
        for i, n in enumerate(g.node):
            outs = [o for o in n.output if o]
            live += sum(nbytes(o) for o in outs)
            top = max(top, live)
            for x in set(n.input) | set(outs):
                if x and x not in weights and last.get(x, i) == i:
                    live -= nbytes(x)
        return top, largest

    if not sliced:
        top, widest = peak(None)
        return {"perRow": 0, "fixed": top, "widestPerRow": 0, "widestFixed": widest}
    (one, w1), (two, w2) = peak(1), peak(2)
    return {"perRow": max(two - one, 0), "fixed": max(one - (two - one), 0),
            "widestPerRow": max(w2 - w1, 0), "widestFixed": max(w1 - (w2 - w1), 0)}


class Measured:
    """`stage_memory` once per graph kind: graphs of one kind (every layer's time stage, freq stage, skip add,
    composed layer) are the same graph with other weights, so the same activation memory (~1 s per graph)."""

    def __init__(self, tmp_dir):
        self.tmp_dir, self.kinds = tmp_dir, {}

    def __call__(self, file, kind, sliced):
        if kind not in self.kinds:
            self.kinds[kind] = stage_memory(os.path.join(self.tmp_dir, file), sliced)
        return self.kinds[kind]

    def stages(self, stages, shapes):
        """Sets `memory` (and `webgpu_memory`) of every stage; kind: module type and input shapes."""
        for st in stages:
            if st.repeats:
                st.copy_graph()
                continue
            kind = (type(st.module).__name__, tuple(tuple(shapes[n]) for n in st.inputs))
            st.memory = self(st.file, kind, st.rows is not None)
            if st.webgpu_file:
                st.webgpu_memory = self(st.webgpu_file, ("webgpu", *kind), st.rows is not None)
