"""The installed UVR's MDX-C separation (BS-Roformer, Mel-Band Roformer, SCNet, MDX23C, Bandit), run with the torch model (CUDA or CPU).

`demix` is the installed UVR's `SeperateMDXC.demix` (separate.py:858-1017, recovered from bytecode, see
`.references/uvr-installed/FINDINGS.md` section 4) with the GUI plumbing, pitch shift and denoise removed:
batch-1 windows, step = chunk // overlap, linear fade of chunk // 10 (none at the first chunk, none at the
end of the last), reflect border pad of chunk - step, reflect/zero pad per chunk, result / counter.clamp(1e-10).
Stems follow `demix` + `seperate()`: a Vocals target adds Instrumental = mix - Vocals, an Instrumental
target adds Vocals = mix - Instrumental, multi-stem models write every stem, any other single target
writes the target and `secondary_stem(target)` = mix - target.
Input loading is UVR's `prepare_mix` (librosa 0.9 + resampy 0.2.2 kaiser_best at 44.1 kHz, `resampy022`).

    uv run golden/mdxc_reference.py --model <uvr>/models/MDX_Net_Models/<name>.ckpt --input <audio> --out <dir>
        [--overlap N] [--dim-t N] [--device cuda|cpu]

On CUDA, TF32 and reduced-precision reductions are off, so the model runs in plain fp32.

Writes `<base>_(<Stem>).wav` (32-bit float) per stem and prints a JSON timing report.
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sabiconv import guard, mdxc_uvr  # noqa: E402
import resampy022  # noqa: E402


def secondary_stem(stem):  # UVR.py
    pairs = {"Vocals": "Instrumental", "Instrumental": "Vocals", "Lead Vocals": "Backing Vocals", "Backing Vocals": "Lead Vocals"}
    if stem in pairs:
        return pairs[stem]
    return stem.replace("No ", "") if "No " in stem else f"No {stem}"


def match_array_shapes(array_1, array_2):  # lib_v5/spec_utils.py (channels-first branch)
    if array_1.shape[1] > array_2.shape[1]:
        array_1 = array_1[:, : array_2.shape[1]]
    elif array_1.shape[1] < array_2.shape[1]:
        padding = array_2.shape[1] - array_1.shape[1]
        array_1 = np.pad(array_1, ((0, 0), (0, padding)), "constant", constant_values=0)
    return array_1


def get_windowing_array(window_size, fade_size):  # separate.py:819
    fadein = torch.linspace(0, 1, fade_size)
    fadeout = torch.linspace(1, 0, fade_size)
    window = torch.ones(window_size)
    window[-fade_size:] = fadeout
    window[:fade_size] = fadein
    return window


def demix(model, cfg, mix, chunk_size, num_overlap, stats, device):  # separate.py:858
    org_mix = mix
    mix = torch.tensor(mix, dtype=torch.float32)
    target = cfg["training"].get("target_instrument")
    instruments = cfg["training"]["instruments"]
    is_target_inst = False
    num_instruments = 1 if target else len(instruments)
    target_stem = [target] if target else None
    if num_instruments == 1:
        is_target_inst = target == "Instrumental"
    is_vocal_main_target = target == "Vocals"

    step = int(chunk_size // num_overlap)
    fade_size = chunk_size // 10
    border = chunk_size - step
    batch_size = 1
    length_init = mix.shape[-1]
    windowing_array = get_windowing_array(chunk_size, fade_size)
    if length_init > 2 * border and border:
        mix = F.pad(mix, (border, border), mode="reflect")

    with torch.no_grad():
        result = torch.zeros((num_instruments,) + tuple(mix.shape), dtype=torch.float32)
        counter = torch.zeros_like(result)
        batch_data, batch_locations = [], []
        i = 0
        while i < mix.shape[1]:
            part = mix[:, i : i + chunk_size]
            length = part.shape[-1]
            pad_mode = "reflect" if length > chunk_size // 2 else "constant"
            part = F.pad(part, (0, chunk_size - length), mode=pad_mode, value=0)
            batch_data.append(part)
            batch_locations.append((i, length))
            i += step
            if len(batch_data) >= batch_size or i >= mix.shape[1]:
                arr = torch.stack(batch_data, dim=0)
                t0 = time.perf_counter()
                x = model(arr.to(device)).cpu()
                stats["chunkSeconds"].append(time.perf_counter() - t0)
                window = windowing_array.clone()
                if i - step == 0:
                    window[:fade_size] = 1
                elif i >= mix.shape[1]:
                    window[-fade_size:] = 1
                for j, (start, seg_len) in enumerate(batch_locations):
                    min_length = min(result[..., start : start + seg_len].shape[-1], x[j][..., :seg_len].shape[-1],
                                     window[..., :seg_len].shape[-1])
                    result[..., start : start + min_length] += x[j][..., :min_length] * window[..., :min_length]
                    counter[..., start : start + seg_len] += window[..., :seg_len]
                batch_data, batch_locations = [], []
        estimated_sources = result / counter.clamp(min=1e-10)
        if length_init > 2 * (chunk_size - step) and (chunk_size - step) > 0:
            estimated_sources = estimated_sources[..., chunk_size - step : -(chunk_size - step)]
        estimated_sources = estimated_sources.cpu().numpy()

    if num_instruments > 1 or is_vocal_main_target or is_target_inst:
        sources = {k: v for k, v in zip(target_stem or instruments, estimated_sources)}
        if is_vocal_main_target:
            if sources["Vocals"].shape[1] != org_mix.shape[1]:
                sources["Vocals"] = match_array_shapes(sources["Vocals"], org_mix)
            sources["Instrumental"] = org_mix - sources["Vocals"]
        if is_target_inst:
            if sources["Instrumental"].shape[1] != org_mix.shape[1]:
                sources["Instrumental"] = match_array_shapes(sources["Instrumental"], org_mix)
            sources["Vocals"] = org_mix - sources["Instrumental"]
        return sources
    est_s = dict(zip([target], estimated_sources))[target]
    # seperate(): secondary = raw_mix - to_shape(primary, raw_mix.shape)
    return {target: est_s, secondary_stem(target): org_mix - match_array_shapes(est_s, org_mix)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="<uvr>/models/MDX_Net_Models/<name>.ckpt")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--overlap", type=int, default=2, help="UVR overlap_mdx23 (default 2)")
    p.add_argument("--dim-t", type=int, default=None, help="UVR segment size (default: 'Default' = audio.chunk_size)")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None, help="default: cuda when available")
    p.add_argument("--threads", type=int, default=6, help="CPU torch threads (default 6)")
    a = p.parse_args()
    guard.start_ram_watchdog()

    t0 = time.perf_counter()
    info = mdxc_uvr.resolve(a.model)
    if not info.supported:
        raise SystemExit(f"{info.name}: unsupported ({info.reason})")
    if info.model_type == "SCNet" and a.device != "cpu":
        # SCNet's irfft/istft inputs carry nonzero imaginary parts at DC and Nyquist. pocketfft (CPU torch, and so
        # UVR on CPU/DirectML, where it runs SCNet) drops them; cuFFT keeps them (49.6 dB apart). Match UVR.
        print("SCNet: using CPU (cuFFT keeps DC/Nyquist imaginary parts that UVR's pocketfft drops)", file=sys.stderr)
        a.device = "cpu"
    # fp32 without TF32; CUDA capped at total VRAM minus the 4 GB headroom
    a.device = guard.torch_device(a.device, a.threads)
    model = mdxc_uvr.build_model(info).to(a.device)
    chunk = mdxc_uvr.chunk_size(info.cfg, a.dim_t)
    t_load = time.perf_counter()
    uvr_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(a.model))))
    mix = resampy022.load(a.input, uvr_dir)  # prepare_mix
    if mix.shape[0] == 1:
        mix = np.asfortranarray([mix[0], mix[0]])
    t_decode = time.perf_counter()
    stats = {"chunkSeconds": []}
    # Roformers: the network on the device, torch.istft on CPU (pocketfft drops the DC/Nyquist imaginary parts
    # their masked spectra carry, as UVR's CPU/DirectML runs and Sabitori do; cuFFT keeps them).
    with mdxc_uvr.cpu_istft():
        sources = demix(model, info.cfg, mix, chunk, a.overlap, stats, a.device)
    t_demix = time.perf_counter()

    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    outputs = {}
    for stem, audio in sources.items():
        path = os.path.join(a.out, f"{base}_({stem}).wav")
        sf.write(path, np.asarray(audio, dtype=np.float32).T, mdxc_uvr.SAMPLE_RATE, subtype="FLOAT")
        outputs[stem] = path
    t_write = time.perf_counter()
    report = {
        "model": info.name,
        "hash": info.hash,
        "modelType": info.model_type,
        "chunk": chunk,
        "overlap": a.overlap,
        "device": a.device.type,
        "outputs": outputs,
        "audioSeconds": mix.shape[-1] / mdxc_uvr.SAMPLE_RATE,
        "chunks": len(stats["chunkSeconds"]),
        "meanChunkSeconds": float(np.mean(stats["chunkSeconds"])),
        "loadSeconds": t_load - t0,
        "decodeSeconds": t_decode - t_load,
        "demixSeconds": t_demix - t_decode,
        "writeSeconds": t_write - t_demix,
        "totalSeconds": t_write - t0,
    }
    with open(os.path.join(a.out, f"{base}_timing.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
