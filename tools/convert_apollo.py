"""Convert UVR's Apollo restoration models (`<uvr>/models/Apollo_Models/*.ckpt|*.bin`) to ONNX for Sabitori.

    convert_apollo.py [--uvr-dir DIR] [--out MODELS_DIR] [--model NAME ...] [--list] [--chunk-size 5 ...]
                      [--verify-audio FILE] [--force] [--threads 6]

Each model resolves as the installed UVR resolves it (`apollo_uvr.ApolloInfo`: tail hash -> model_data/<hash>.json
-> model_configs/<yaml> -> Apollo(sr, win, feature_dim, layer), checkpoint via `from_pretrain`). Apollo's forward
is STFT -> band features -> 6 BSNet layers -> output heads -> iSTFT; the STFT (n_fft = win = 882, hop 441,
periodic Hann, centred reflect pad, unnormalized) and the iSTFT (length = chunk) run in Rust, the body is exported
as MDX-C format-3 stage graphs (the same manifest and runtime planner as `convert.py`):

    input  spec      [1, 2, 442, T, 2]     torch.stft per channel, last axis (re, im)
    output spec_out  [1, 1, 2, 442, T, 2]  the restored spectrogram before the iSTFT

T = chunk_size * 100 + 1 frames: one export per UVR chunk size (`--chunk-size`, seconds; UVR's default 5), folder
`<out>/<name>-c<chunk>`. Channels are independent items of the network (folded into its batch).
Stages (tensors `x<i>` / `b<i>` are [2, 80, 256, T]):
  embed   spec -> x0: per band power normalisation, [re, im, log power], RMSNorm + 1x1 conv (rows = frames)
  bandNN  x<i> -> b<i>: layer i's band Roformer over the 80 band tokens of each frame (rows = frames)
  seqNN   b<i> -> x<i+1>: layer i's ICB along time for each band (rows = bands)
  head    x6 -> spec_out: per band RMSNorm, 1x1 conv, GLU, re/im (rows = frames)
Export rewrites (the math is the torch forward's): R1 GLU as Slices (sabiconv.rewrites.export_rewrites), the
Roformer's `torch.split` / `chunk(2)` as Slices too (A1), band slices and Concats at most 8 wide (R6,
sabiconv.rewrites.cat_tree).
Coarse plans (R10, as convert.py): DirectML runs the whole model in one graph (unfused, in-graph row chunks until
the estimated live peak is at most DML_WHOLE_LIVE_MAX; chunk sizes whose full tensors alone pass it keep DirectML on
the stages); WebGPU runs one graph per layer (band + seq, chunks sized so every tensor stays within the EP's 128 MB
buffer cache). Every graph is verified on ORT CPU against the
unmodified torch forward (CPU, audio domain, one chunk of the verify audio): SDR must exceed 100 dB.
"""

import argparse
import os
import sys
import time

import numpy as np
import sabiconv  # noqa: F401  before torch: it sets torch's CPU allocator
import torch
import torch.nn.functional as F
from torch import nn

from sabiconv import apollo_uvr, guard, uvr as uvr_mod
from sabiconv.cli import (add_common_args, default_models_dir, existing_export, export_dir, log, partial_dir, run_jobs,
                          select_models)
from sabiconv.graph import fold_graph, pad_conv_channels
from sabiconv.manifest import check_single_file, plan_entries, publish, stage_entry
from sabiconv.memory import Measured, stage_memory
from sabiconv.rewrites import cat_tree, export_rewrites
from sabiconv.stages import Stage, chain_live, compose_chain, export_stage, trace_pass
from sabiconv.verify import check_sdr, run_chain, sdr_db, verify_chunk

CONVERTER_VERSION = "0.2.0"
MANIFEST_FORMAT = 3  # MDX-C's
WEBGPU_TENSOR_MAX = 120 << 20  # widest tensor per in-graph chunk of the WebGPU layer graphs (EP cache: 128 MB)
# Live peak of the whole-model DirectML graph (R10). Run unfused, DirectML held 5.6-6.9x the liveness peak of these
# graphs (in-graph chunks bands x frames, 5 s chunk: 5x32 287 MB live -> 1.68 GB VRAM, 10x63 402 MB -> 2.65 GB,
# 20x126 639 MB -> 4.45 GB, 40x251 1.11 GB -> over 7.3 GB), more than the planner's 5x (mdxc::pool_factor); up to
# ~320 MB live the planner's base allowance (512 MB) covers the difference, so its bound stays above the peak.
DML_WHOLE_LIVE_MAX = 320 << 20


def _roformer_forward_sliced(self, input):
    """A1: look2hear Roformer.forward (apollo.py@e574286) with `torch.split(weight, hidden, -1)` and
    `MLP(output).chunk(2, dim=1)` as narrow Slices (R1: DirectML's fused graph computes torch's unsized Split
    wrong) and `.mT` as `transpose(-1, -2)` (the TorchScript exporter has no aten::mT). Same arithmetic."""
    B, _, T = input.shape
    weight = self.weight(self.input_drop(self.input_norm(input))).reshape(B, self.num_head, self.hidden_size * 3, T)
    weight = weight.transpose(-1, -2)
    h = self.hidden_size
    Q, K, V = weight.narrow(-1, 0, h), weight.narrow(-1, h, h), weight.narrow(-1, 2 * h, h)
    Q_rot = self._add_rotary_sequence(Q)
    K_rot = self._add_rotary_sequence(K)
    attention_output = F.scaled_dot_product_attention(Q_rot.contiguous(), K_rot.contiguous(), V.contiguous(),
                                                      dropout_p=self.attention_drop, is_causal=self.causal)
    attention_output = attention_output.transpose(-1, -2).reshape(B, -1, T)
    output = self.output(attention_output) + input
    mlp = self.MLP(output)
    c = mlp.shape[1] // 2
    gate, z = mlp.narrow(1, 0, c), mlp.narrow(1, c, c)
    output = output + self.MLP_output(F.silu(gate) * z)
    return output, (K_rot, V)


class roformer_sliced:
    def __enter__(self):
        from models.look2hear.models import apollo as apollo_mod

        self.mod, self.saved = apollo_mod.Roformer, apollo_mod.Roformer.forward
        self.mod.forward = _roformer_forward_sliced

    def __exit__(self, *exc):
        self.mod.forward = self.saved


class ApolloEmbed(nn.Module):
    """Apollo.feature_extractor after its torch.stft: spec [1, 2, F, rows, 2] -> x0 [2, 80, D, rows]. Per band:
    power = sqrt(sum |X|^2 + eps) (|X| as torch's complex abs), features [re / power, im / power, log power],
    BN[i] (RMSNorm + 1x1 conv); frames are independent."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, spec):
        m = self.m
        re_all, im_all = spec[0, ..., 0], spec[0, ..., 1]  # [2, F, rows]
        feats, off = [], 0
        for i, bw in enumerate(m.band_width):
            re, im = re_all.narrow(1, off, bw), im_all.narrow(1, off, bw)
            power = (torch.sqrt(re * re + im * im).pow(2).sum(1) + m.eps).sqrt().unsqueeze(1)
            feat = torch.cat([re / power, im / power, torch.log(power)], 1)
            feats.append(m.BN[i](feat).unsqueeze(1))
            off += bw
        return cat_tree(feats, 1)


class ApolloBand(nn.Module):
    """BSNet i's band_net on frame rows: [2, 80, D, rows] -> same. Frames are independent (the frequency-axis
    transformer of a frame: in-graph chunks of `freq_rows` frames in `compose_chain`)."""

    def __init__(self, model, i):
        super().__init__()
        self.net = model.net[i].band_net

    def forward(self, x):
        B, nband, N, R = x.shape
        y, _ = self.net(x.permute(0, 3, 2, 1).reshape(B * R, N, nband))
        return y.reshape(B, R, N, nband).permute(0, 3, 2, 1)


class ApolloSeq(nn.Module):
    """BSNet i's seq_net (ICB) on band rows: [2, rows, D, T] -> same. Bands are independent (the time-axis model of
    a band: in-graph chunks of `time_rows` bands in `compose_chain`)."""

    def __init__(self, model, i):
        super().__init__()
        self.net = model.net[i].seq_net

    def forward(self, x):
        B, R, N, T = x.shape
        return self.net(x.reshape(B * R, N, T)).reshape(B, R, N, T)


class ApolloHead(nn.Module):
    """Apollo.forward's output heads before the iSTFT: x [2, 80, D, rows] -> spec_out [1, 1, 2, F, rows, 2].
    `output[i]` (RMSNorm, 1x1 conv, GLU) viewed as (2, bw): (re, im)."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        res, ims = [], []
        for i, bw in enumerate(self.m.band_width):
            ri = self.m.output[i](x.select(1, i))  # [2, 2 bw, rows]
            res.append(ri.narrow(1, 0, bw))
            ims.append(ri.narrow(1, bw, bw))
        out = torch.stack([cat_tree(res, 1), cat_tree(ims, 1)], -1)
        return out.unsqueeze(0).unsqueeze(0)


def apollo_stages(model, frames):
    n = len(model.net)
    nb = model.nband
    stages = [Stage("stage_embed.onnx", ApolloEmbed(model), ["spec"], ["x0"], rows=(frames, {"spec": 3, "x0": 3}))]
    for i in range(n):
        stages.append(Stage(f"stage_band{i:02d}.onnx", ApolloBand(model, i), [f"x{i}"], [f"b{i}"],
                            rows=(frames, {f"x{i}": 3, f"b{i}": 3}), chunk="freq"))
        stages.append(Stage(f"stage_seq{i:02d}.onnx", ApolloSeq(model, i), [f"b{i}"], [f"x{i + 1}"],
                            rows=(nb, {f"b{i}": 1, f"x{i + 1}": 1}), chunk="time"))
    stages.append(Stage("stage_head.onnx", ApolloHead(model), [f"x{n}"], ["spec_out"],
                        rows=(frames, {f"x{n}": 3, "spec_out": 4})))
    return stages


def convert_one(info, chunk_size, a, uvr):
    t_start = time.perf_counter()
    C = chunk_size * apollo_uvr.SAMPLE_RATE
    model = apollo_uvr.build_model(info).eval()
    win, hop = model.win, model.stride
    frames = 1 + C // hop
    if C % hop:
        raise ValueError(f"chunk {C} is not a whole number of hops ({hop})")
    out_dir = export_dir(a.out, info.name, f"c{chunk_size}")
    if skipped := existing_export(out_dir, a.force, info.name, (MANIFEST_FORMAT,)):
        return skipped
    log(f"{info.name}: {info.config_name} {info.params}, chunk {chunk_size} s, T {frames}")

    audio = torch.from_numpy(verify_chunk(a.verify_audio, uvr, C)).unsqueeze(0)  # [1, 2, C]
    window = torch.hann_window(win)
    t0 = time.perf_counter()
    ref = model(audio).numpy()
    t_torch = time.perf_counter() - t0
    spec = torch.view_as_real(torch.stft(audio[0], n_fft=win, hop_length=hop, window=window, return_complex=True)).unsqueeze(0)
    stages = apollo_stages(model, frames)

    tmp_dir = partial_dir(out_dir)
    t0 = time.perf_counter()
    with export_rewrites(), roformer_sliced():
        trace_args, shapes = trace_pass(stages, {"spec": spec}, torch.device("cpu"))
        for st, args in zip(stages, trace_args):
            export_stage(tmp_dir, st.module, args, st.file, st.inputs, st.outputs, st.rows)
    t_export = round(time.perf_counter() - t0, 1)
    Measured(tmp_dir).stages(stages, shapes)

    # R10 coarse plans. WebGPU: a layer's band and seq stages in one graph, chunked so the widest tensor of each
    # in-graph chunk stays cacheable. DirectML: the whole model, chunks shrunk until the estimated live peak fits.
    band_mem, seq_mem = stages[1].memory, stages[2].memory
    gpu_frames = max(1, min(frames, (WEBGPU_TENSOR_MAX - band_mem["widestFixed"]) // max(band_mem["widestPerRow"], 1)))
    gpu_bands = max(1, min(model.nband, (WEBGPU_TENSOR_MAX - seq_mem["widestFixed"]) // max(seq_mem["widestPerRow"], 1)))
    layers, n = [], len(model.net)
    for i in range(n):
        band, seq = stages[1 + 2 * i], stages[2 + 2 * i]
        layer = Stage(f"layer{i:02d}.webgpu.onnx", None, band.inputs, seq.outputs)
        compose_chain(tmp_dir, [band, seq], [band.file, seq.file], shapes, gpu_bands, gpu_frames,
                      layer.file, layer.inputs, layer.outputs)
        layers.append(layer)
    webgpu_chain = [stages[0], *layers, stages[-1]]
    # In-graph chunks of the whole DirectML graph: whole stages, then halved until the estimated live peak fits. Long
    # chunks whose full-size tensors alone pass the limit get no whole graph: DirectML then runs the row-sliced stages.
    candidates = [(-(-model.nband // k), -(-frames // k)) for k in (1, 2, 4, 8, 16, 32, 64)]
    whole_rows = next((r for r in candidates if chain_live(stages, shapes, *r) <= DML_WHOLE_LIVE_MAX), None)
    # (backends, DirectML graph fusion, stages); the whole graph runs unfused (fused into one DirectML operator it
    # would keep every temporary).
    plans = []
    if whole_rows is not None:
        whole = Stage("model.directml.onnx", None, ["spec"], ["spec_out"])
        compose_chain(tmp_dir, stages, [st.file for st in stages], shapes, *whole_rows, whole.file,
                      whole.inputs, whole.outputs)
        fold_graph(os.path.join(tmp_dir, whole.file))
        whole.memory = stage_memory(os.path.join(tmp_dir, whole.file), False)
        plans.append((["directml"], False, [whole]))
    plans.append((["webgpu"], True, webgpu_chain))
    for st in layers:
        fold_graph(os.path.join(tmp_dir, st.file))
    layer_mem = stage_memory(os.path.join(tmp_dir, layers[0].file), False)
    for st in layers:
        st.memory = layer_mem
    r11 = sum(pad_conv_channels(os.path.join(tmp_dir, f)) for f in
              [*(st.file for st in stages), *(st.file for st in layers)])  # every Conv here is 1-D: expected 0
    check_single_file(tmp_dir, {st.file for st in stages} | {st.file for _, _, chain in plans for st in chain})

    def verify(chain):
        """ORT CPU run of a stage chain (`run_chain`), torch.istft (CPU), SDR against the torch forward."""
        got, _, t_ort = run_chain(tmp_dir, chain, {"spec": spec.numpy()}, a.threads)
        got = got["spec_out"]
        got = torch.from_numpy(got)[0, 0]  # [2, F, T, 2]
        est = torch.istft(torch.view_as_complex(got.contiguous()), n_fft=win, hop_length=hop, window=window, length=C)
        est = est.unsqueeze(0).numpy()
        return {"cpuSdrDb": round(sdr_db(ref, est), 2), "maxAbsDiff": float(np.abs(ref - est).max()),
                "ortChunkSeconds": round(t_ort, 2)}

    result = {"model": info.name, "out": out_dir, "chunkSize": chunk_size, "dimT": frames,
              "torchChunkSeconds": round(t_torch, 2), "exportSeconds": t_export, "r11Convs": r11,
              "webgpuChunkRows": {"bands": gpu_bands, "frames": gpu_frames}, "wholeChunkRows": whole_rows}
    checks = {}
    for key, chain in [("main", stages), *((f"{backends[0]}Plan", chain) for backends, _, chain in plans)]:
        result[key] = verify(chain)
        checks[key] = result[key]["cpuSdrDb"]
    check_sdr(checks, result, tmp_dir)

    manifest = {
        "format": MANIFEST_FORMAT,
        "modelType": "Apollo",
        "source": {"file": info.name, "hash": info.hash, "config": info.config_name},
        "uvrData": info.data,
        "input": "spec",
        "output": "spec_out",
        "stages": [stage_entry(tmp_dir, st) for st in stages],
        "plans": plan_entries(tmp_dir, plans),
        "sampleRate": apollo_uvr.SAMPLE_RATE,
        "chunk": C,
        "padRight": 0,
        "dimT": frames,
        "stft": {"nFft": win, "hop": hop, "window": "hann", "normalized": False},
        "stems": ["Restored"],
        "instruments": ["Restored"],
        "targetInstrument": None,
        "apollo": {"chunkSize": chunk_size, "params": info.params},
        "converter": {"version": CONVERTER_VERSION, "modelSource": apollo_uvr.MODEL_SOURCE},
        "verify": {f"{k}CpuSdrDb": v for k, v in checks.items()},
    }
    publish(tmp_dir, out_dir, manifest)
    result["totalSeconds"] = round(time.perf_counter() - t_start, 1)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_common_args(p, "model file names (e.g. Default_Model.bin)", "list Apollo models and whether they convert")
    p.add_argument("--chunk-size", type=int, nargs="+", default=[apollo_uvr.DEFAULT_CHUNK],
                   help="UVR chunk sizes in seconds, 1-50 (default 5): one export each")
    a = p.parse_args()
    guard.start_ram_watchdog()
    uvr = uvr_mod.uvr_dir(a.uvr_dir)
    a.out = a.out or default_models_dir()
    models = select_models(apollo_uvr.scan(uvr), a.model, apollo_uvr.apollo_models_dir(uvr))
    if a.list:
        for m in models:
            status = f"supported ({m.config_name}, {m.params})" if m.supported else f"unsupported: {m.reason}"
            print(f"{m.name}  [{m.hash}]  {status}")
        return
    bad = [c for c in a.chunk_size if not 1 <= c <= 50]
    if bad:
        sys.exit(f"--chunk-size must be 1-50 (UVR's range), got {bad}")
    torch.set_grad_enabled(False)
    guard.torch_device("cpu", a.threads)

    def jobs():
        for m in models:
            if not m.supported:
                yield {"model": m.name, "unsupported": m.reason}, None
                continue
            for chunk_size in a.chunk_size:
                yield {"model": m.name, "chunkSize": chunk_size}, lambda m=m, c=chunk_size: convert_one(m, c, a, uvr)

    run_jobs(jobs())


if __name__ == "__main__":
    main()
