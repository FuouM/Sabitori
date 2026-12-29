"""Stem Fission's own separation with one of its models (`tools/hf/models.json` entry with a `stemFission` block).

Runs upstream's `StemSeparator.separate` (vendored in `tools/vendor/stem_fission`) with the torch networks in fp32;
upstream's CUDA default is bf16. The input must be 44.1 kHz: upstream resamples with torchaudio, Sabitori as UVR does
(resampy).

    uv run golden/stem_fission_reference.py --model <models.json name> --input <audio> --out <dir>
        [--overlap N] [--device cuda|cpu]

`--overlap N` is Sabitori's MDX-C "Overlap": chunks every 1/N of 8 seconds (upstream's quality: 2 `medium` and `high`,
4 `highest`; the refinement passes are the entry's). A clip whose length is a multiple of 8 / N seconds has no short last
chunk, whose audio encoder upstream runs at another length than Sabitori (`ChunkMode::StemFission`); the report's
`shortTailSeconds` says how much of the end of another clip differs for that reason.
Writes `<base>_(<Stem>).wav` (32-bit float) per stem and `<base>_timing.json` (also printed).
"""

import argparse
import json
import os
import sys
import time

import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sabiconv import guard, stem_fission  # noqa: E402
from sabiconv.mdxc_uvr import cpu_istft  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="models.json name of a Stem Fission entry")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--overlap", type=int, default=2)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    guard.start_ram_watchdog()
    device = guard.torch_device(a.device, a.threads)
    (info,) = stem_fission.scan([a.model])
    model = stem_fission.build_model(info)
    from stem_fission import StemSeparator
    from stem_fission.pipeline import CHUNK_LENGTH

    audio, sr = sf.read(a.input, dtype="float32", always_2d=True)
    if sr != info.cfg.audio.sample_rate:
        raise SystemExit(f"{a.input}: {sr} Hz; the Stem Fission reference takes {info.cfg.audio.sample_rate} Hz input only")
    spec, separators, passes = stem_fission.select(info.cfg.model.block)
    separated = [stem for stems in separators for stem in stems]
    # Everything the separators leave, under any name: Other, or what Sabitori writes beside a single stem.
    rest = "rest"
    upstream = [*separated, rest] if len(info.instruments) > len(separated) else separated

    class Separator(StemSeparator):
        """Each network is on the GPU only while it runs: v1-Large's take 4.1 GB in fp32 next to its activations."""

        @property
        def device(self):
            return device

    if device.type != "cpu":
        for network in (model.encoder, *model.separators.values()):
            network.register_forward_pre_hook(lambda m, _: m.to(device) and None)
            network.register_forward_hook(lambda m, *_: m.to("cpu") and None)
    separator = Separator(model.encoder, dict(zip(separators, model.separators.values())), upstream, residual=rest,
                          extend_edges=spec.extend_edges, passes=passes, overlap=a.overlap)
    t0 = time.perf_counter()
    # cuFFT keeps the DC/Nyquist imaginary parts torch CPU and Sabitori drop: the iSTFT runs on CPU.
    with cpu_istft():
        stems = separator.separate(torch.from_numpy(audio.T), sr)
    seconds = time.perf_counter() - t0

    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    files = []
    for name, stem in zip(info.instruments, upstream):
        path = os.path.join(a.out, f"{base}_({name}).wav")
        sf.write(path, stems[stem].numpy().T, sr, subtype="FLOAT")
        files.append(path)
    tail = len(audio) % (CHUNK_LENGTH // a.overlap) if spec.extend_edges else 0
    report = json.dumps({"model": info.name, "modelType": info.model_type, "device": device.type, "overlap": a.overlap,
                         "passes": passes, "demixSeconds": round(seconds, 2), "shortTailSeconds": round(tail / sr, 2),
                         "files": files}, indent=2)
    with open(os.path.join(a.out, f"{base}_timing.json"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
