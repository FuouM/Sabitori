"""ONNX graph rewrites on exported graphs, and ORT's basic folding:

  R7  every LSTM / GRU node written out as MatMul/Sigmoid/Tanh time steps (`unroll_rnn_graph`): the WebGPU EP's
      LSTM and GRU kernels crash (any shape, plugin EP 0.5.0).
  R11 k x k Convs whose input channel count is a multiple of 3 but not of 4 read zero-padded inputs
      (`pad_conv_channels`): the WebGPU plugin EP 0.5.0 computes those wrong.
"""

import os
import shutil

import numpy as np

from .rewrites import CAT_WIDTH


def fold_graph(path):
    """Replaces a static-shape graph by its copy after ORT's basic, EP-independent optimizations: the exporter's
    Shape/Gather/Concat chains fold to constants (BS-Roformer whole graph: 33k -> 18k nodes, DirectML load 16 -> 6 s)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.enable_cpu_mem_arena = False
    so.optimized_model_filepath = path + ".folded"
    ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    os.replace(path + ".folded", path)


def unroll_rnn_graph(src, dst):
    """R7: `src` with every ONNX LSTM and GRU node (bidirectional, zero initial state, only `Y` read) written out as
    explicit time steps, per step one batched MatMul of both directions' hidden state (the reverse direction reads
    time step L-1-t). LSTM: the input projection of both directions in one MatMul, ONNX gate order i, o, f, c,
    c = f*c + i*g, h = o*tanh(c). GRU (torch's `linear_before_reset=1`): the input projection one MatMul per
    direction (Bandit's [L, N, 3H] per direction is 101 MB per channel; both at once would pass the WebGPU EP's
    128 MB buffer cache), gate order z, r, h, n = tanh(x_h + r*(h R_h + Rb_h)), h = (1-z)*n + z*h.
    Built on the graph instead of traced: tracing an unrolled module took ~23 s per dual-path module (18k nodes),
    building it takes well under one. Returns (time steps, hidden size) per rewritten node."""
    import onnx
    from onnx import helper, numpy_helper, shape_inference

    shutil.copyfile(src, dst)
    fold_graph(dst)  # initial states (Expand of a zero Constant) become initializers where shapes are static
    model = shape_inference.infer_shapes(onnx.load(dst))
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    shapes = {vi.name: [d.dim_value for d in vi.type.tensor_type.shape.dim] for vi in [*g.input, *g.value_info, *g.output]}
    # With a free batch axis, shape inference loses the LSTM inputs' time length behind computed Reshapes; a copy
    # with every free dimension pinned to 1, folded by ORT, has static shapes (only the time length is read from it).
    free = {d.dim_param for vi in g.input for d in vi.type.tensor_type.shape.dim if d.dim_param}
    if free:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.enable_cpu_mem_arena = False
        for name in free:
            so.add_free_dimension_override_by_name(name, 1)
        so.optimized_model_filepath = dst + ".pinned.tmp"
        ort.InferenceSession(dst, so, providers=["CPUExecutionProvider"])
        try:
            pg = shape_inference.infer_shapes(onnx.load(so.optimized_model_filepath)).graph
        finally:
            os.remove(so.optimized_model_filepath)
        for vi in [*pg.input, *pg.value_info, *pg.output]:
            dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            if dims and dims[0] > 0 and not (shapes.get(vi.name) or [0])[0] > 0:
                shapes[vi.name] = dims[:1] + (shapes.get(vi.name) or dims)[1:]
    read = {x for n in g.node for x in n.input} | {o.name for o in g.output}
    arr = lambda name: numpy_helper.to_array(inits[name])  # noqa: E731
    producer = {o: n for n in g.node for o in n.output}

    def is_zero(name):
        """An all-zero initializer, or zeros expanded to a batch-dependent shape (free batch axis)."""
        if name in inits:
            return not arr(name).any()
        p = producer.get(name)
        if p is None:
            return False
        if p.op_type == "Expand":
            return is_zero(p.input[0])
        if p.op_type in ("Constant", "ConstantOfShape"):
            value = next((helper.get_attribute_value(a) for a in p.attribute if a.name == "value"), None)
            return value is None or not numpy_helper.to_array(value).any()
        return False

    nodes, new_inits, dropped, sizes = [], [], set(), []
    for n in g.node:
        if n.op_type not in ("LSTM", "GRU"):
            nodes.append(n)
            continue
        lstm = n.op_type == "LSTM"
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        X, W, R, B, seq, h0, c0 = (list(n.input) + [""] * 7)[:7]
        if not lstm:
            c0 = ""  # GRU has no cell state input
            if attrs.pop("linear_before_reset", 0) != 1:
                raise RuntimeError(f"R7 handles GRUs with linear_before_reset=1 (torch's GRU): {n.name}")
        defaults = {"layout": 0, "input_forget": 0} if lstm else {"layout": 0}  # ORT's folding writes them out
        if attrs.pop("direction", b"") != b"bidirectional" or any(attrs.pop(k, v) != v for k, v in defaults.items()) \
                or set(attrs) != {"hidden_size"} or seq or any(o in read for o in n.output[1:]) \
                or not all(is_zero(v) for v in (h0, c0) if v):
            raise RuntimeError(f"R7 handles bidirectional {n.op_type}s with default attributes and zero state: {n.name}")
        H = attrs["hidden_size"]
        L = (shapes.get(X) or [0])[0]  # time steps; the batch axis may be free
        if L <= 0:
            raise RuntimeError(f"R7: {n.name}'s time axis has no static length after shape inference")
        sizes.append((L, H))
        p = n.name
        dropped |= {W, R, B, h0, c0}

        def const(name, value, dtype=np.int64):
            new_inits.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), f"{p}/{name}"))
            return f"{p}/{name}"

        def node(op, inputs, name, **kw):
            nodes.append(helper.make_node(op, inputs, [f"{p}/{name}"], name=f"{p}/{name}", **kw))
            return f"{p}/{name}"

        b = arr(B)
        h = c = None
        hs = []
        if lstm:  # (initializers in the original order: LSTM graphs stay byte-identical)
            wt = const("Wt", arr(W).transpose(0, 2, 1)[:, None], np.float32)  # [2, 1, In, 4H]
            rt = const("Rt", arr(R).transpose(0, 2, 1), np.float32)  # [2, H, 4H]
            bias = const("bias", (b[:, : 4 * H] + b[:, 4 * H :])[:, None, None, :], np.float32)  # [2, 1, 1, 4H]
            xp = node("Add", [node("MatMul", [node("Unsqueeze", [X, const("ax0", [0])], "x4"), wt], "xw"), bias], "xp")  # [2, L, N, 4H]
            ax01, ax1, split = const("ax01", [0, 1]), const("ax1", [1]), const("split", [H] * 4)
        else:
            # x_z, x_r carry both biases; Rb_h stays inside r * (h R_h + Rb_h)
            rt = const("Rt", arr(R).transpose(0, 2, 1), np.float32)  # [2, H, 3H]
            xbias = np.concatenate([b[:, : 2 * H] + b[:, 3 * H : 5 * H], b[:, 2 * H : 3 * H]], axis=1)
            xps = [node("Add", [node("MatMul", [X, const(f"Wt{d}", arr(W)[d].T, np.float32)], f"xw{d}"),
                                const(f"bias{d}", xbias[d][None, None, :], np.float32)], f"xp{d}") for d in range(2)]  # [L, N, 3H]
            rbh = const("Rbh", b[:, 5 * H :][:, None, :], np.float32)  # [2, 1, H]
            one = const("one", np.ones(1), np.float32)
            ax0, ax01, ax1 = const("ax0", [0]), const("ax01", [0, 1]), const("ax1", [1])
            split = const("split", [H] * 3)
        for t in range(L):
            if not lstm:
                fwd = node("Slice", [xps[0], const(f"f{t}s", [t]), const(f"f{t}e", [t + 1]), ax0], f"t{t}/xf")
                rev = node("Slice", [xps[1], const(f"r{t}s", [L - 1 - t]), const(f"r{t}e", [L - t]), ax0], f"t{t}/xr")
                x_t = node("Concat", [fwd, rev], f"t{t}/x", axis=0)  # [2, N, 3H]
                xz, xr, xh = (f"{p}/t{t}/x_{k}" for k in "zrh")
                nodes.append(helper.make_node("Split", [x_t, split], [xz, xr, xh], name=f"{p}/t{t}/xsplit", axis=2))
                if h is None:  # h0 = 0: h R = 0
                    z, r, hh = node("Sigmoid", [xz], f"t{t}/z"), node("Sigmoid", [xr], f"t{t}/r"), rbh
                else:
                    hz, hr, hn = (f"{p}/t{t}/h_{k}" for k in "zrh")
                    nodes.append(helper.make_node("Split", [node("MatMul", [h, rt], f"t{t}/hR"), split], [hz, hr, hn],
                                                  name=f"{p}/t{t}/hsplit", axis=2))
                    z = node("Sigmoid", [node("Add", [xz, hz], f"t{t}/gz")], f"t{t}/z")
                    r = node("Sigmoid", [node("Add", [xr, hr], f"t{t}/gr")], f"t{t}/r")
                    hh = node("Add", [hn, rbh], f"t{t}/hb")
                cand = node("Tanh", [node("Add", [xh, node("Mul", [r, hh], f"t{t}/rh")], f"t{t}/gn")], f"t{t}/n")
                keep = node("Mul", [node("Sub", [one, z], f"t{t}/1mz"), cand], f"t{t}/zn")
                h = keep if h is None else node("Add", [keep, node("Mul", [z, h], f"t{t}/zh")], f"t{t}/h")  # [2, N, H]
                hs.append(node("Unsqueeze", [h, const("ax0b", [0]) if t == 0 else f"{p}/ax0b"], f"t{t}/hu"))
                continue
            fwd = node("Slice", [xp, const(f"f{t}s", [0, t]), const(f"f{t}e", [1, t + 1]), ax01], f"t{t}/xf")
            rev = node("Slice", [xp, const(f"r{t}s", [1, L - 1 - t]), const(f"r{t}e", [2, L - t]), ax01], f"t{t}/xr")
            x_t = node("Squeeze", [node("Concat", [fwd, rev], f"t{t}/x2", axis=0), ax1], f"t{t}/x")  # [2, N, 4H]
            gates = x_t if h is None else node("Add", [x_t, node("MatMul", [h, rt], f"t{t}/hr")], f"t{t}/g")
            gi, go, gf, gc = (f"{p}/t{t}/gate_{k}" for k in "iofc")
            nodes.append(helper.make_node("Split", [gates, split], [gi, go, gf, gc], name=f"{p}/t{t}/split", axis=2))
            ig = node("Mul", [node("Sigmoid", [gi], f"t{t}/si"), node("Tanh", [gc], f"t{t}/tc")], f"t{t}/ig")
            c = ig if c is None else node("Add", [node("Mul", [node("Sigmoid", [gf], f"t{t}/sf"), c], f"t{t}/fc"), ig], f"t{t}/c")
            h = node("Mul", [node("Sigmoid", [go], f"t{t}/so"), node("Tanh", [c], f"t{t}/tch")], f"t{t}/h")  # [2, N, H]
            hs.append(node("Unsqueeze", [h, const("ax0b", [0]) if t == 0 else f"{p}/ax0b"], f"t{t}/hu"))
        level = 0
        while len(hs) > 1:  # [L, 2, N, H] in step order, Concats at most CAT_WIDTH wide (R6)
            hs = [node("Concat", hs[i : i + CAT_WIDTH], f"cat{level}_{i}", axis=0) if len(hs[i : i + CAT_WIDTH]) > 1 else hs[i]
                  for i in range(0, len(hs), CAT_WIDTH)]
            level += 1
        yf = node("Slice", [hs[0], const("yfs", [0]), const("yfe", [1]), ax1], "yf")
        yr = node("Slice", [hs[0], const("yrs", [L - 1, 1]), const("yre", [-L - 1, 2]), ax01, const("yrst", [-1, 1])], "yr")
        nodes.append(helper.make_node("Concat", [yf, yr], [n.output[0]], name=f"{p}/y", axis=1))  # [L, 2, N, H]

    # The initial-state chains (Expand of zeros) lost their reader: drop nodes nothing reads.
    outputs = {o.name for o in g.output}
    while True:
        used = {x for m in nodes for x in m.input} | outputs
        live = [m for m in nodes if any(o in used for o in m.output)]
        if len(live) == len(nodes):
            break
        nodes = live
    used = {x for m in nodes for x in m.input}
    keep = [i for i in g.initializer if i.name not in dropped or i.name in used]
    del g.node[:], g.initializer[:], g.value_info[:]
    g.node.extend(nodes)
    g.initializer.extend(keep + new_inits)
    onnx.save(model, dst)
    return sizes


def pad_conv_channels(path):
    """R11 (WebGPU graphs): every k x k Conv (k > 1, one group) whose input channel count is a multiple of 3 but
    not of 4 reads its input zero-padded to the next multiple of 4, with weights zero-padded to match: the same
    sums. The WebGPU plugin EP 0.5.0 computes those convolutions wrong (3x3, Cin 6, 9, 15, 18, ..., 63 at any
    Cout and size: 0-8 dB; 12, 24, 36, ... and the others exact). 0.6.0 computes them right (yojin
    `tests/webgpu_conv.rs`), but published exports also run in Sabitori releases that ship 0.5.0, so the padding
    stays until those are out of use. Rewrites `path` in place; returns the count."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(path)
    g = model.graph
    inits = {i.name: i for i in g.initializer}
    nodes, count = [], 0
    for n in g.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
        w = inits.get(n.input[1]) if n.op_type == "Conv" and len(n.input) > 1 else None
        if w is None or attrs.get("group", 1) != 1 or len(w.dims) != 4 or max(w.dims[2:]) == 1:
            nodes.append(n)
            continue
        cin = w.dims[1]
        if cin <= 3 or cin % 3 or cin % 4 == 0:
            nodes.append(n)
            continue
        extra = 4 - cin % 4
        arr = numpy_helper.to_array(w)
        padded = np.concatenate([arr, np.zeros((arr.shape[0], extra, *arr.shape[2:]), arr.dtype)], axis=1)
        base = f"/r11/{count}"
        name = f"{base}/w"
        g.initializer.append(numpy_helper.from_array(padded, name))
        pads = f"{base}/pads"
        g.initializer.append(numpy_helper.from_array(np.array([0, 0, 0, 0, 0, extra, 0, 0], np.int64), pads))
        x = f"{base}/x"
        nodes.append(helper.make_node("Pad", [n.input[0], pads], [x], name=f"{base}/pad", mode="constant"))
        n.input[0], n.input[1] = x, name
        nodes.append(n)
        count += 1
    if count:
        used = {x for m in nodes for x in m.input}
        keep = [i for i in g.initializer if i.name in used]
        del g.node[:], g.initializer[:]
        g.node.extend(nodes)
        g.initializer.extend(keep)
        onnx.save(model, path)
    return count
