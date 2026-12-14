"""MSST's own separation of an MSST checkpoint (`tools/hf/models.json` entry with an `msst` block), run with the torch model.

Runs upstream ZFTurbo/Music-Source-Separation-Training at `sabiconv.msst.MSST_COMMIT` from its checkout in
`.references/msst-main` (`git worktree add .references/msst-main <commit>` in a clone): `get_model_from_config`,
`load_start_checkpoint` (inference: strict) and `demix` (`utils/model_utils.py`), as `inference.py` calls them, in plain
fp32 (`training.use_amp` off; on CUDA, TF32 and reduced-precision reductions off). `--overlap` replaces
`inference.num_overlap` (Sabitori's MDX-C "Overlap"); batch 1 (the result does not depend on the batch).
The input must be at the config's `audio.sample_rate` (44.1 kHz; SubRoformer 48 kHz): MSST resamples with librosa's
default (soxr), Sabitori as UVR does (resampy). A `.safetensors` checkpoint (which inference.py's torch.load cannot
read) is loaded with safetensors and handed to `load_start_checkpoint` the same way.

    uv run golden/msst_reference.py --model <models.json file name> --input <audio> --out <dir>
        [--overlap N] [--device cuda|cpu]

Writes `<base>_(<stem>).wav` (32-bit float) per stem MSST returns (`prefer_target_instrument`) and the JSON timing
report `<base>_timing.json` (also printed).
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sabiconv import guard, msst  # noqa: E402
from sabiconv.mdxc_uvr import cpu_istft  # noqa: E402

MSST_DIR = os.path.join(os.path.dirname(msst.TOOLS), ".references", "msst-main")


def upstream():
    """`.references/msst-main` at MSST_COMMIT, first on sys.path (its `models` and `utils` packages)."""
    head = subprocess.run(["git", "-C", MSST_DIR, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
    if not head.startswith(msst.MSST_COMMIT):
        raise SystemExit(f"{MSST_DIR} is at {head.strip()}, expected {msst.MSST_COMMIT}")
    # the vendored copies (tools/vendor/msst) must not shadow upstream's `models`
    sys.path[:] = [p for p in sys.path if not p.startswith(os.path.join(msst.TOOLS, "vendor"))]
    sys.path.insert(0, MSST_DIR)
    # MSST's pip dependency demucs (==4.0.0 in its requirements.txt; models/demucs4ht.py, the .th checkpoints'
    # pickles), vendored unmodified but for an unused diffq import (tools/vendor/demucs)
    sys.path.append(os.path.join(msst.TOOLS, "vendor", "demucs"))
    for name in [m for m in sys.modules if m == "models" or m.startswith("models.")]:
        del sys.modules[name]


def smp_without_imagenet():
    """segm_models only: smp builds the encoder with weights=None instead of MSST's encoder_weights="imagenet", so
    nothing is downloaded into a per-user cache. Exact: the pretrained init only fills the encoder's state_dict, and
    load_start_checkpoint then loads the checkpoint strictly (key set == the model's whole state_dict: checked for
    model_vocals_segm_models_sdr_9.77.ckpt), overwriting every parameter and persistent buffer; non-persistent
    buffers come from the constructor either way."""
    import importlib

    import segmentation_models_pytorch.encoders as encoders

    get_encoder = encoders.get_encoder

    def without_weights(*args, **kwargs):
        return get_encoder(*args, **{**kwargs, "weights": None})

    for decoder in ("unet", "unetplusplus", "fpn", "linknet", "manet", "pspnet", "pan", "deeplabv3"):
        importlib.import_module(f"segmentation_models_pytorch.decoders.{decoder}.model").get_encoder = without_weights


def upernet_without_download():
    """swin_upernet only: UperNetForSemanticSegmentation.from_pretrained("openmmlab/upernet-swin-large") builds the
    class from that repo's config instead of downloading it: the vendored `upernet_swin_large()` (pinned config.json
    revision, see its docstring), the one the converter builds too. Exact: load_start_checkpoint then loads the
    checkpoint strictly (key set == the model's whole state_dict: checked for
    model_swin_upernet_ep_56_sdr_10.6703.ckpt), overwriting every parameter and persistent buffer from_pretrained
    would set; the model is put in eval mode below either way."""
    import importlib.util

    from transformers import UperNetForSemanticSegmentation

    path = os.path.join(msst.TOOLS, "vendor", "msst", "models", "upernet_swin_transformers.py")
    spec = importlib.util.spec_from_file_location("sabitori_vendored_upernet_swin", path)
    vendored = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vendored)

    def from_config(name):
        if name != "openmmlab/upernet-swin-large":
            raise ValueError(f"from_pretrained({name!r}): only openmmlab/upernet-swin-large is built from its config")
        return UperNetForSemanticSegmentation(vendored.upernet_swin_large())

    UperNetForSemanticSegmentation.from_pretrained = from_config


POPE_SCORES_MAX = 512 << 20  # attention scores per PoPE Attention call (bytes)


def pope_attention_in_row_chunks():
    """Memory only: upstream bs_roformer.py Attention.forward (with `pope_embed`) on chunks of its batch rows
    (bands or frames), concatenated. Rows are independent and each runs the same ops, so the values are the same to
    float rounding. Needed because flash_attn_with_pope's non-fused path feeds scaled_dot_product_attention q/k
    128 wide (cos | sin) and v 64 wide; torch's CPU kernel then is the math one, which holds the whole scores (at
    T 1723, 62 bands x 8 heads: 5.9 GB, ~15-19 GB with the softmax copies) and the RAM watchdog stops the run."""
    from models.bs_roformer import bs_roformer

    forward = bs_roformer.Attention.forward

    def chunked(self, x):
        n = x.shape[-2]
        rows = max(1, POPE_SCORES_MAX // (self.heads * n * n * 4))
        if self.pope_embed is None or x.shape[0] <= rows:
            return forward(self, x)
        return torch.cat([forward(self, c) for c in x.split(rows)])

    bs_roformer.Attention.forward = chunked


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="models.json file name of an MSST entry")
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--overlap", type=int, default=None, help="inference.num_overlap (default: the config's)")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--threads", type=int, default=6)
    a = p.parse_args()
    guard.start_ram_watchdog()
    (info,) = msst.scan([a.model], None)  # downloads the checkpoint and config, checks the tail hash
    upstream()
    from utils.model_utils import demix, load_start_checkpoint, prefer_target_instrument
    from utils import settings
    from utils.settings import get_model_from_config

    load_config = settings.load_config

    def load_config_without_removed_keys(model_type, path):
        """Release configs that predate MSST's removal of `model.sage_attention` (commits a29e645, 5e3cebe) carry
        `sage_attention: false`, which the pinned classes no longer accept; false is the plain attention path they
        keep, so the key is dropped. True would need the removed code."""
        config = load_config(model_type, path)
        if "model" in config and "sage_attention" in config.model:
            if config.model.sage_attention:
                raise SystemExit(f"{path}: sage_attention true needs code MSST removed")
            del config.model["sage_attention"]
        return config

    settings.load_config = load_config_without_removed_keys

    device = guard.torch_device(a.device, a.threads)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    cfg_path = os.path.join(msst.WEIGHTS_DIR, info.config_name)
    model_type = msst.entries()[info.name]["msst"]["modelType"]
    if model_type == "segm_models":
        smp_without_imagenet()
    if model_type == "swin_upernet":
        upernet_without_download()
    model, config = get_model_from_config(model_type, cfg_path)
    if "model_type" in config.training:  # inference.py:214
        model_type = config.training.model_type
    if info.path.endswith(".safetensors"):
        checkpoint = msst.state_dict(info.path)
    else:
        checkpoint = torch.load(info.path, weights_only=False, map_location="cpu")  # inference.py:216-218
    load_start_checkpoint(argparse.Namespace(start_check_point=info.path, model_type=model_type,
                                             lora_checkpoint_loralib=None), model, checkpoint, type_="inference",
                          config=config)
    if model_type == "bs_roformer" and config.model.get("use_pope", False):
        pope_attention_in_row_chunks()
    model = model.to(device).eval()
    config.training.use_amp = False
    config.inference.batch_size = 1
    if a.overlap is not None:
        config.inference.num_overlap = a.overlap

    mix, sr = sf.read(a.input, dtype="float32", always_2d=True)
    if sr != msst.sample_rate(config):  # inference.py:63,88: librosa.load(sr=audio.sample_rate)
        raise SystemExit(f"{a.input}: {sr} Hz; the MSST reference takes {msst.sample_rate(config)} Hz input only")
    mix = mix.T
    if mix.shape[0] == 1 and config.audio.get("num_channels", 2) == 2:  # inference.py: mono to stereo
        mix = np.concatenate([mix, mix], axis=0)

    # inference.py:103-107: `inference.normalize: true` demixes the track normalised by its mono mix's mean and std.
    # utils/audio_utils.py normalize_audio / denormalize_audio bodies verbatim (the module imports matplotlib).
    norm_params = None
    if "normalize" in config.inference and config.inference["normalize"] is True:
        mono = mix.mean(0)
        mean, std = mono.mean(), mono.std()
        mix, norm_params = (mix - mean) / std, {"mean": mean, "std": std}

    t0 = time.perf_counter()
    with torch.no_grad():
        # On CUDA the iSTFT runs on CPU (pocketfft drops the DC/Nyquist imaginary parts cuFFT keeps, as torch CPU and
        # Sabitori do; sabiconv.mdxc_uvr.cpu_istft); the network stays on CUDA.
        with cpu_istft():
            stems = demix(config, model, mix, device, model_type=model_type)
    seconds = time.perf_counter() - t0
    if not isinstance(stems, dict):  # demucs mode, one instrument
        stems = {config.training.instruments[0]: stems}
    if norm_params is not None:  # inference.py:133-137, every output
        stems = {k: v * norm_params["std"] + norm_params["mean"] for k, v in stems.items()}

    os.makedirs(a.out, exist_ok=True)
    base = os.path.splitext(os.path.basename(a.input))[0]
    files = []
    for stem in prefer_target_instrument(config) if model_type != "htdemucs" else config.training.instruments:
        path = os.path.join(a.out, f"{base}_({stem}).wav")
        sf.write(path, stems[stem].T, sr, subtype="FLOAT")
        files.append(path)
    report = json.dumps({"model": info.name, "modelType": model_type, "device": device.type,
                         "overlap": config.inference.num_overlap, "demixSeconds": round(seconds, 2), "files": files}, indent=2)
    with open(os.path.join(a.out, f"{base}_timing.json"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()
