"""Convert UVR's VR Architecture models (`<uvr>/models/VR_Models/*.pth`) to ONNX for Sabitori.

    convert_vr.py [--uvr-dir DIR] [--out MODELS_DIR] [--model NAME ...] [--list] [--window 512]
                  [--verify-audio FILE] [--force] [--device cuda|cpu] [--threads 6]

Each model resolves as the installed UVR resolves it (`sabiconv.vr_uvr.VrInfo`: model data by tail hash,
parameter file, v5 `CascadedASPPNet` or v5.1 `CascadedNet`, capacity). The exported graph is the
network's `predict_mask` on one batch of windows; the DSP around it (multiband STFT, padding,
normalization, aggressiveness, iSTFT and band recombination) runs in Rust:

    input  mag   [batch, 2, bins + 1, window]  float32, padded magnitude / its maximum
    output mask  [batch, 2, bins + 1, window - 2 * offset]

`batch` is free; the window (UVR's window size, 320/512/1024) is static. Export rewrites (the math is the
torch forward's):
  V1  ASPP's `AdaptiveAvgPool2d((1, None))` as a mean over the frequency axis (the exporter rejects
      adaptive pooling once the batch axis is free).
  R7  v5.1 models carry a bidirectional LSTM per sub-network: their WebGPU graph `model.webgpu.onnx` has
      every LSTM node rewritten into time steps (`sabiconv.graph.unroll_rnn_graph`; the WebGPU EP crashes on
      LSTM nodes).

Verified on ORT CPU against the torch network over every window of one chunk of the verify audio
(UVR's own DSP produces the windows); the masks must reach SDR > 100 dB. Output:
`<out>/<name>-w<window>/{model.onnx, [model.webgpu.onnx,] manifest.json}`; the manifest carries
the model's band parameters, stems and memory bounds, so the runtime needs no UVR files.
"""

import argparse
import json
import os
import shutil
import tempfile
import time
import warnings

import numpy as np
import soundfile as sf
import sabiconv  # noqa: F401  before torch: it sets torch's CPU allocator
import torch
from torch import nn

from sabiconv import guard, uvr as uvr_mod, vr_uvr
from sabiconv.cli import (add_common_args, default_models_dir, existing_export, export_dir, log, partial_dir, run_jobs,
                          select_models)
from sabiconv.graph import fold_graph, pad_conv_channels, unroll_rnn_graph
from sabiconv.manifest import publish
from sabiconv.memory import stage_memory
from sabiconv.verify import SAMPLE_RATE, VERIFY_OFFSET_S, check_sdr, cpu_session, sdr_db, synthetic_mix

CONVERTER_VERSION = "0.2.0"
MANIFEST_FORMAT = 2
VERIFY_SECONDS = 20  # of --verify-audio from VERIFY_OFFSET_S on (or the start), enough windows for every model
VERIFY_BATCH = 1  # windows per run, UVR's default (the largest network needs 2.25 GB per extra window in torch)

_adaptive_pool_forward = nn.AdaptiveAvgPool2d.forward


def _adaptive_pool_mean(self, x):
    """V1: AdaptiveAvgPool2d((1, None)) is the mean over the whole frequency axis, each frame kept."""
    if tuple(self.output_size) == (1, None):
        return x.mean(dim=2, keepdim=True)
    return _adaptive_pool_forward(self, x)


class PredictMask(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, mag):
        return self.m.predict_mask(mag)


def verify_wav(path, tmp):
    """The verify excerpt as a 44.1 kHz WAV for UVR's loader (or a synthetic mix)."""
    if path is None:
        mix = synthetic_mix(SAMPLE_RATE * VERIFY_SECONDS).T
    else:
        mix, sr = sf.read(path, dtype="float32", always_2d=True)
        start = VERIFY_OFFSET_S * sr if len(mix) > (VERIFY_OFFSET_S + VERIFY_SECONDS) * sr else 0
        mix = mix[start:start + VERIFY_SECONDS * sr]
        if sr != SAMPLE_RATE:
            raise ValueError("--verify-audio must be 44.1 kHz")
    out = os.path.join(tmp, "verify.wav")
    sf.write(out, mix, SAMPLE_RATE, subtype="FLOAT")
    return out


def convert_one(info, a, uvr):
    t_start = time.perf_counter()
    out_dir = export_dir(a.out, info.name, f"w{a.window}")
    if skipped := existing_export(out_dir, a.force, info.name, (MANIFEST_FORMAT,)):
        return skipped
    log(f"{info.name}: {info.param_name}, {'v5.1' if info.vr51 else 'v5'} arch {info.arch}, window {a.window}")
    model = vr_uvr.build_model(info)
    sep = vr_uvr.VrSeparator(info, model, a.device, window=a.window)
    with tempfile.TemporaryDirectory() as tmp:
        x_spec = sep.loading_mix(verify_wav(a.verify_audio, tmp))
    windows, roi = sep.patches(np.abs(x_spec))
    windows = windows.astype(np.float32)
    with torch.no_grad():
        t0 = time.perf_counter()
        ref = np.concatenate([model.predict_mask(torch.from_numpy(windows[i:i + VERIFY_BATCH]).to(a.device)).cpu().numpy()
                              for i in range(0, len(windows), VERIFY_BATCH)])
        t_torch = time.perf_counter() - t0
    model.to("cpu")
    if a.device.type == "cuda":
        torch.cuda.empty_cache()

    tmp_dir = partial_dir(out_dir)
    t0 = time.perf_counter()
    nn.AdaptiveAvgPool2d.forward = _adaptive_pool_mean  # V1
    try:
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("ignore")
            torch.onnx.export(PredictMask(model).eval(), (torch.from_numpy(windows[:1]),), os.path.join(tmp_dir, "model.onnx"),
                              input_names=["mag"], output_names=["mask"],
                              dynamic_axes={"mag": {0: "batch"}, "mask": {0: "batch"}},
                              opset_version=17, do_constant_folding=True, dynamo=False)
    finally:
        nn.AdaptiveAvgPool2d.forward = _adaptive_pool_forward
    fold_graph(os.path.join(tmp_dir, "model.onnx"))
    has_lstm = any(isinstance(m, nn.LSTM) for m in model.modules())
    lstm_sizes = []
    gpu_path = os.path.join(tmp_dir, "model.webgpu.onnx")
    if has_lstm:  # R7
        lstm_sizes = unroll_rnn_graph(os.path.join(tmp_dir, "model.onnx"), gpu_path)
    else:
        shutil.copyfile(os.path.join(tmp_dir, "model.onnx"), gpu_path)
    r11 = pad_conv_channels(gpu_path)  # R11
    has_gpu_graph = has_lstm or r11 > 0
    if not has_gpu_graph:
        os.remove(gpu_path)
    t_export = round(time.perf_counter() - t0, 1)

    checks, result = {}, {"model": info.name, "out": out_dir, "param": info.param_name, "vr51": info.vr51,
                          "arch": info.arch, "windows": len(windows), "torchSeconds": round(t_torch, 2),
                          "exportSeconds": t_export}
    # The R7 graph is not run on ORT CPU here: its CPU session alone took over 150 s on the v5.1 networks
    # (WebGPU loads it in 10 s). The rewrite is checked per stage on SCNet (convert.py) and end to end by the
    # WebGPU parity run against UVR's own pipeline.
    main_path = os.path.join(tmp_dir, "model.onnx")
    sess = cpu_session(main_path, a.threads)
    t0 = time.perf_counter()
    got = np.concatenate([sess.run(["mask"], {"mag": windows[i:i + VERIFY_BATCH]})[0]
                          for i in range(0, len(windows), VERIFY_BATCH)])
    del sess
    if got.shape != ref.shape:
        raise RuntimeError(f"model.onnx: mask {got.shape} != torch {ref.shape}")
    checks["main"] = result["mainCpuSdrDb"] = round(sdr_db(ref, got), 2)
    result["mainOrtSeconds"] = round(time.perf_counter() - t0, 2)
    check_sdr(checks, result, tmp_dir, what="mask SDR")

    main = {"memory": stage_memory(main_path, True, dim="batch"), "weights": os.path.getsize(main_path)}

    with open(info.param_path) as f:
        param = json.load(f)
    manifest = {
        "format": MANIFEST_FORMAT,
        "family": "vr",
        "source": {"file": info.name, "hash": info.hash, "param": info.param_name},
        "uvrData": info.data,
        "param": param,
        "primaryStem": info.primary,
        "secondaryStem": info.secondary,
        "vr51": info.vr51,
        "arch": info.arch,
        "capacity": list(info.capacity),
        "window": a.window,
        "offset": model.offset,
        "roi": roi,
        "input": "mag",
        "output": "mask",
        "onnx": "model.onnx",
        **main,
        "converter": {"version": CONVERTER_VERSION, "modelSource": "ultimatevocalremovergui@9ffd8f2ec6 lib_v5/vr_network"},
        "verify": {f"{k}CpuSdrDb": v for k, v in checks.items()},
    }
    if has_gpu_graph:
        # The WebGPU graph's activations: the fused graph's plus, per batch item, the largest unrolled LSTM's input
        # projection [2, L, 4H] and its stacked steps [L, 2, H], twice (the Concat tree holds a copy). R11's padded
        # conv inputs add at most a third of one activation, inside the pool factor's slack.
        extra = max((2 * (2 * L * 4 * H + L * 2 * H) * 4 for L, H in lstm_sizes), default=0)
        gpu_mem = dict(main["memory"], perRow=main["memory"]["perRow"] + extra)
        manifest.update({"onnxWebgpu": "model.webgpu.onnx", "webgpuMemory": gpu_mem,
                         "webgpuWeights": os.path.getsize(gpu_path)})
    result["r11Convs"] = r11
    publish(tmp_dir, out_dir, manifest)
    result["totalSeconds"] = round(time.perf_counter() - t_start, 1)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_common_args(p, "model file names (with or without .pth)", "list VR models and whether they convert",
                    "44.1 kHz audio for the check (default: synthetic mix)")
    p.add_argument("--window", type=int, default=512, choices=[256, 320, 512, 1024],
                   help="UVR window size (default 512); 256 is the cropsize of UVR's deverb/denoise chain (vr_denoiser)")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None,
                   help="torch device of the reference (default: cuda when available)")
    a = p.parse_args()
    guard.start_ram_watchdog()
    uvr = uvr_mod.uvr_dir(a.uvr_dir)
    vr_uvr.setup(uvr)
    a.out = a.out or default_models_dir()
    models = select_models(vr_uvr.scan(uvr), a.model, vr_uvr.vr_models_dir(uvr))
    if a.list:
        for m in models:
            status = f"supported ({'v5.1' if m.vr51 else 'v5'}, {m.param_name})" if m.supported else f"unsupported: {m.reason}"
            print(f"{m.name}  [{m.hash}]  {status}")
        return
    torch.set_grad_enabled(False)
    a.device = guard.torch_device(a.device, a.threads)

    def job(m):
        if not m.supported:
            log(f"{m.name}: skipped, {m.reason}")
            return {"model": m.name, "unsupported": m.reason}, None
        return {"model": m.name}, lambda: convert_one(m, a, uvr)

    run_jobs(job(m) for m in models)


if __name__ == "__main__":
    main()
