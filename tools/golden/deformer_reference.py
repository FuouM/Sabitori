"""DeFormer's own separation of a checkpoint (`tools/hf/models.json` entry with a `deformer` block), run with the torch model.

Runs upstream's `deformer.Separator` (facebookresearch/DeFormer at `sabiconv.deformer.DEFORMER_COMMIT`, downloaded by
`sabiconv.deformer.source`) in fp32: upstream autocasts to bf16 on CUDA, which this turns off. The input must be
44.1 kHz: upstream resamples with torchaudio, Sabitori as UVR does (resampy).

    uv run golden/deformer_reference.py --model <models.json file name, or a .pt path> --input <audio> --out <dir>
        [--overlap N] [--device cuda|cpu]

`--overlap N` is Sabitori's MDX-C "Overlap": windows every 1/N of a window (2: upstream's default 0.5).
Writes `<base>_(<Stem>).wav` (32-bit float) per stem and `<base>_timing.json` (also printed).
"""

import argparse
import contextlib
import json
import os
import sys
import time

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sabiconv import deformer, guard  # noqa: E402
from sabiconv.mdxc_uvr import cpu_istft  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="models.json file name of a DeFormer entry, or a checkpoint path")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--overlap", type=int, default=2)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    guard.start_ram_watchdog()
    device = guard.torch_device(a.device, a.threads)
    if os.path.isfile(a.model):
        info = deformer.model_info(a.model, os.path.basename(a.model))
    else:
        (info,) = deformer.scan([a.model])
    model = deformer.build_model(info).to(device)
    model._body_autocast = lambda x: contextlib.nullcontext()
    from deformer import Separator, read_audio

    mix, sr = read_audio(a.input)
    if sr != info.cfg.audio.sample_rate:
        raise SystemExit(f"{a.input}: {sr} Hz; the DeFormer reference takes {info.cfg.audio.sample_rate} Hz input only")
    if mix.shape[0] == 1:
        mix = mix.repeat(2, 1)
    t0 = time.perf_counter()
    # cuFFT keeps the DC/Nyquist imaginary parts torch CPU and Sabitori drop: the iSTFT runs on CPU.
    with cpu_istft():
        stems = Separator(model, overlap=1 - 1 / a.overlap).separate_tensor(mix)
    seconds = time.perf_counter() - t0

    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    files = []
    for name, stem in zip(info.stems, stems):
        path = os.path.join(a.out, f"{base}_({name}).wav")
        sf.write(path, stem.numpy().T, sr, subtype="FLOAT")
        files.append(path)
    report = json.dumps({"model": info.name, "modelType": info.model_type, "device": device.type, "overlap": a.overlap,
                         "demixSeconds": round(seconds, 2), "files": files}, indent=2)
    with open(os.path.join(a.out, f"{base}_timing.json"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
