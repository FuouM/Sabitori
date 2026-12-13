"""UVR's VR Architecture separation, run verbatim for parity references (`vr_uvr.VrSeparator`).

    vr_reference.py --model <uvr>/models/VR_Models/<name>.pth --input <audio> --out <dir>
                    [--window 512] [--aggression 5] [--batch 1] [--tta] [--post-process]
                    [--threshold 0.2] [--high-end] [--device cuda|cpu]

Settings default to UVR's (window 512, aggression 5, batch 1, no TTA / post-process / high-end
mirroring). Writes `<base>_(<Primary>).wav` and `<base>_(<Secondary>).wav` (float32, 44.1 kHz)
and `<base>_timing.json`. Torch runs in plain fp32 (TF32 off), on CUDA when available.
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
from sabiconv import guard, uvr as uvr_mod, vr_uvr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True, help="<uvr>/models/VR_Models/<name>.pth")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--uvr-dir", default=None, help="UVR install (default: $SABITORI_UVR_DIR)")
    p.add_argument("--window", type=int, default=512, choices=[320, 512, 1024])
    p.add_argument("--aggression", type=int, default=5)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--post-process", action="store_true")
    p.add_argument("--threshold", type=float, default=0.2)
    p.add_argument("--high-end", action="store_true", help="high-end process 'mirroring'")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None)
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    guard.start_ram_watchdog()
    uvr = uvr_mod.uvr_dir(a.uvr_dir)
    vr_uvr.setup(uvr)
    torch.set_grad_enabled(False)
    device = guard.torch_device(a.device, a.threads)

    t0 = time.perf_counter()
    info = vr_uvr.VrInfo(os.path.abspath(a.model), uvr)
    if not info.supported:
        sys.exit(f"{info.name}: {info.reason}")
    sep = vr_uvr.VrSeparator(info, vr_uvr.build_model(info), device, window=a.window, aggression=a.aggression,
                             batch=a.batch, tta=a.tta, post_process=a.post_process, threshold=a.threshold,
                             high_end=a.high_end)
    t_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    stems = sep.separate(a.input)
    t_sep = time.perf_counter() - t0
    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    for stem, source in stems.items():
        sf.write(os.path.join(a.out, f"{base}_({stem}).wav"), source.astype(np.float32), 44100, subtype="FLOAT")
    timing = {"model": info.name, "param": info.param_name, "vr51": info.vr51, "arch": info.arch,
              "capacity": list(info.capacity), "device": str(device), "loadSeconds": round(t_load, 2),
              "separateSeconds": round(t_sep, 2), "inferenceSeconds": round(sep.inference_seconds, 2),
              "stems": list(stems)}
    with open(os.path.join(a.out, f"{base}_timing.json"), "w") as f:
        json.dump(timing, f, indent=2)
    print(json.dumps(timing))


if __name__ == "__main__":
    main()
