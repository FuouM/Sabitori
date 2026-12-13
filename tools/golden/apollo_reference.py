"""The installed UVR's Apollo restoration (Audio Tools -> Apollo Restore), run with the torch model on CPU.

`apollo_uvr.restore` is `lib_v5/apollo_inference.restore_process` recovered from bytecode (window quirks kept:
all-ones fade-in, all-zeros fade-out, one window array mutated across chunks, no clamp, nan_to_num). Input
loading is its `load_audio`: librosa 0.9.2 `load(mono=False, sr=44100)` (resampy 0.2.2 kaiser_best with UVR's
filter tables, `resampy022`). Torch runs on CPU in fp32 (pocketfft's iSTFT drops the DC/Nyquist imaginary
parts the network's spectra carry, as Sabitori's iSTFT does; cuFFT keeps them).

    tools\\.venv\\Scripts\\python.exe tools\\golden\\apollo_reference.py --model <uvr>\\models\\Apollo_Models\\<name>
        --input <audio> --out <dir> [--chunk-size 5] [--overlap 2] [--threads 6]

Writes `<base>_restored.wav` (32-bit float, 44.1 kHz) and `<base>_timing.json`, and prints the timing JSON.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sabiconv import apollo_uvr, guard  # noqa: E402
import resampy022  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="<uvr>/models/Apollo_Models/<name>.ckpt|.bin")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--chunk-size", type=int, default=apollo_uvr.DEFAULT_CHUNK, help="seconds, 1-50 (UVR default 5)")
    p.add_argument("--overlap", type=int, default=apollo_uvr.DEFAULT_OVERLAP, help="0-50 (UVR default 2)")
    p.add_argument("--threads", type=int, default=6, help="CPU torch threads (default 6)")
    a = p.parse_args()
    guard.start_ram_watchdog()
    torch.set_grad_enabled(False)
    device = guard.torch_device("cpu", a.threads)

    t0 = time.perf_counter()
    info = apollo_uvr.ApolloInfo(a.model)
    if not info.supported:
        raise SystemExit(f"{info.name}: unsupported ({info.reason})")
    model = apollo_uvr.build_model(info).to(device)
    t_load = time.perf_counter()
    uvr_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(a.model))))
    audio = resampy022.load(a.input, uvr_dir)  # load_audio
    if audio.shape[0] == 1:
        audio = audio[0]  # librosa.load(mono=False) of a mono file is 1-D; restore_process unsqueezes it
    t_decode = time.perf_counter()
    stats = {"chunkSeconds": []}
    restored = apollo_uvr.restore(model, audio, a.overlap, a.chunk_size, device, stats)
    t_restore = time.perf_counter()

    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    path = os.path.join(a.out, f"{base}_restored.wav")
    sf.write(path, np.asarray(restored, dtype=np.float32).T, apollo_uvr.SAMPLE_RATE, subtype="FLOAT")
    t_write = time.perf_counter()
    report = {
        "model": info.name,
        "hash": info.hash,
        "config": info.config_name,
        "params": info.params,
        "chunkSize": a.chunk_size,
        "overlap": a.overlap,
        "device": device.type,
        "output": path,
        "audioSeconds": restored.shape[-1] / apollo_uvr.SAMPLE_RATE,
        "chunks": len(stats["chunkSeconds"]),
        "meanChunkSeconds": float(np.mean(stats["chunkSeconds"])),
        "loadSeconds": t_load - t0,
        "decodeSeconds": t_decode - t_load,
        "restoreSeconds": t_restore - t_decode,
        "writeSeconds": t_write - t_restore,
        "totalSeconds": t_write - t0,
    }
    with open(os.path.join(a.out, f"{base}_timing.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
