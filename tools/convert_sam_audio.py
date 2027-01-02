"""Convert Meta's SAM-Audio (`facebook/sam-audio-*` on Hugging Face) to ONNX for Sabitori.

    convert_sam_audio.py [--model facebook/sam-audio-large ...] [--prompt Vocals=vocals ...] [--precision fp16|fp32]
                         [--out MODELS_DIR] [--sam-audio-src DIR] [--dacvae-src DIR] [--device cuda|cpu]
                         [--verify-audio FILE] [--verify-seconds 4] [--force] [--threads 6]

SAM-Audio separates the sound a text prompt describes from a mix: a flow-matching DiT, conditioned on the mix's
DACVAE codec features and the prompt's T5-base features, turns Gaussian noise into the codec features of the
target and of the residual (the mix without it), which the codec decodes. Not a UVR model: `--model` is a Hugging
Face id (the repos are gated: accept Meta's terms on the model page and `hf auth login` first) or a folder holding
its `config.json` and `checkpoint.pt`. Ungated repackagings that split the checkpoint (`audioghostai/sam-audio-*`:
`model.fp32.safetensors`, the codec in `sam-audio-shared/audio_codec.safetensors`) work too. Every size and its `-tv`
variant converts the same way; Meta has published no stem-specific finetunes, so stems come from the prompts.

The export (`<out>/<model>-fp16` or `-fp32`) holds three graphs and the prompts' text features:

    codec_encode.onnx  wav [batch, 1, samples] (48 kHz, whole hops) -> features [batch, frames, 128]
    dit.onnx           noisy [batch, frames, 256], features [batch, frames, 128], text [1, tokens, 768], time [1]
                       -> velocity [batch, frames, 256]                       (one evaluation of the vector field)
    codec_decode.onnx  features [batch, frames, 128], message [batch, 16] -> wav [batch, 1, frames * 1920]
    prompts.f32        every prompt's T5 last hidden state, [tokens, 768] f32 little-endian, one after another

`dit.onnx` is `SAMAudio.forward` with no video and no anchors (upstream's text-only call: the masked-video and
<null>-anchor terms are constant vectors, folded into one added after `proj`) and no padding masks (one item per
batch row, each prompt at its own token count). The text encoder and tokenizer stay here: a new prompt is a new
export. The ODE (upstream's midpoint, 16 steps), the chunking and the noise run in Rust (`sam_audio.rs`).
`codec_decode.onnx` keeps the decoder's watermark (Meta's audio watermark embeds `message`; upstream passes random
bits); Sabitori derives the bits from its seed.

`--precision fp16` halves the transformer (the codec stays fp32; inputs and outputs are fp32): it runs on the GPU
backends only. Graphs over 2 GB keep their weights in `<graph>.onnx.data` next to them.

Verification (ORT against the unmodified upstream modules in torch, at lengths other than the traced ones): each
graph alone, then a whole separation of `--verify-seconds` of the verify audio (encode, 16 midpoint steps from the
same noise, decode). fp32 runs on ORT CPU; fp16 on DirectML when onnxruntime-directml has it (ORT CPU lacks fp16
kernels), else it is reported unverified.

Licences: the weights are under Meta's SAM License, which the export carries (`LICENSE-SAM.txt`); anyone who
redistributes an export must include it. The model code here is SAM-Audio's and DACVAE's
(`.references/sam-audio`, `.references/dacvae`), loaded from source checkouts without their package imports
(perception_models, imagebind, descript-audiotools: not needed to run the parts converted here).
"""

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from sabiconv import TOOLS, guard
from sabiconv.cli import default_models_dir, existing_export, export_dir_name, log, partial_dir, run_jobs
from sabiconv.manifest import publish
from sabiconv.uvr import model_hash
from sabiconv.verify import SAMPLE_RATE as VERIFY_RATE, sdr_db, synthetic_mix

CONVERTER_VERSION = "0.1.0"
MANIFEST_FORMAT = 1
FAMILY = "samAudio"
DEFAULT_MODEL = "facebook/sam-audio-large"
SAM_AUDIO_COMMIT = "bb4c6999d2677c7402360e426afc01ddfad6dce0"
DACVAE_COMMIT = "414c20785fc3a28373073ea8ef7a1316eeeaca6e"
SOURCES = {
    "sam-audio": ("https://github.com/facebookresearch/sam-audio", SAM_AUDIO_COMMIT),
    "dacvae": ("https://github.com/facebookresearch/dacvae", DACVAE_COMMIT),
}
# Stem name (file tag, UVR's names where UVR has one) = prompt. Bass, drums and vocals are what SAM-Audio separates
# best from music; guitar and piano are weaker; a vague "other" does poorly.
DEFAULT_PROMPTS = ["Vocals=vocals", "Drums=drums", "Bass=bass", "Guitar=guitar", "Piano=piano"]
OPSET = 17
TWO_GB = 2**31 - 2**20
# Lower bounds of ORT against torch (fp32: float rounding through 22 layers; the ODE and the codec decoder amplify
# it; fp16: half precision through the transformer).
MIN_SDR = {"fp32": {"graph": 60.0, "pipeline": 35.0}, "fp16": {"graph": 25.0, "pipeline": 15.0}}


def source_dir(arg, name):
    """The source checkout of `name` (default `.references/<name>`), checked against the pinned commit."""
    url, commit = SOURCES[name]
    d = arg or os.path.join(os.path.dirname(TOOLS), ".references", name)
    if not os.path.isdir(d):
        sys.exit(f"{name} source not found at {d}; clone it:\n"
                 f"  git clone {url} {d} && git -C {d} checkout {commit}")
    try:
        head = subprocess.run(["git", "-C", d, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    if head != commit:
        log(f"warning: {d} is at {head or 'an unknown commit'}, not the pinned {commit}")
    return d


def _package(name, path):
    """An empty package `name` whose submodules load from `path`: its `__init__` (and its heavy imports) never runs."""
    m = types.ModuleType(name)
    m.__path__ = [path]
    sys.modules[name] = m
    return m


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m


class _Unused:
    """Stand-in for an upstream class the converted parts never build."""

    def __init__(self, *a, **k):
        raise RuntimeError("not available in the converter")


def import_upstream(sam_src, dac_src):
    """SAM-Audio's model, config, codec, transformer and DACVAE's model, from source, without their packages'
    `__init__`. Stubs: descript-audiotools (only DACVAE's training code uses it), perception_models' audio-visual
    encoder (span predictor, judge config), SAM-Audio's text/vision encoders, processor and rankers."""
    class _BaseModel(nn.Module):
        INTERN, EXTERN = [], []

    ml = _stub("audiotools.ml", BaseModel=_BaseModel)
    _stub("audiotools", ml=ml, AudioSignal=_Unused, STFTParams=_Unused)
    _package("dacvae", os.path.join(dac_src, "dacvae"))
    _package("dacvae.model", os.path.join(dac_src, "dacvae", "model"))
    _package("dacvae.nn", os.path.join(dac_src, "dacvae", "nn"))
    dacvae_model = importlib.import_module("dacvae.model.dacvae")
    sys.modules["dacvae"].DACVAE = dacvae_model.DACVAE
    layers = importlib.import_module("dacvae.nn.layers")

    _stub("core")
    _stub("core.audio_visual_encoder", PEAudioFrame=_Unused, PEAudioFrameTransform=_Unused)
    _stub("core.audio_visual_encoder.config", TransformerConfig=dict)
    _package("sam_audio", os.path.join(sam_src, "sam_audio"))
    _package("sam_audio.model", os.path.join(sam_src, "sam_audio", "model"))
    _stub("sam_audio.model.text_encoder", T5TextEncoder=_Unused)
    _stub("sam_audio.model.vision_encoder", PerceptionEncoder=_Unused)
    _stub("sam_audio.processor", Batch=object)
    _stub("sam_audio.ranking", create_ranker=lambda cfg: None)
    model = importlib.import_module("sam_audio.model.model")
    return types.SimpleNamespace(
        model=model,
        config=importlib.import_module("sam_audio.model.config"),
        codec=importlib.import_module("sam_audio.model.codec"),
        transformer=importlib.import_module("sam_audio.model.transformer"),
        patcher=importlib.import_module("sam_audio.model.patcher"),
        layers=layers,
    )


SPLIT = ("model.fp32.safetensors", "audio_codec.safetensors")  # a split checkpoint: everything but the codec, the codec


def checkpoint_files(model):
    """`model`'s config.json and weight files (`checkpoint.pt`, or the SPLIT pair): in a folder, or downloaded from
    Hugging Face, where a split checkpoint's codec is in `<owner>/sam-audio-shared`."""
    if os.path.isdir(model):
        have = [f for f in ("config.json", "checkpoint.pt", *SPLIT) if os.path.isfile(os.path.join(model, f))]
        weights = ["checkpoint.pt"] if "checkpoint.pt" in have else list(SPLIT)
        for f in ("config.json", *weights):
            if f not in have:
                sys.exit(f"{model} has no {f}")
        return [os.path.join(model, f) for f in ("config.json", *weights)]
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    try:
        names = {s.rfilename for s in HfApi().model_info(model).siblings}
        config = hf_hub_download(model, "config.json")
        if SPLIT[0] in names:
            return [config, hf_hub_download(model, SPLIT[0]), hf_hub_download(f"{model.split('/')[0]}/sam-audio-shared", SPLIT[1])]
        return [config, hf_hub_download(model, "checkpoint.pt")]
    except GatedRepoError:
        sys.exit(f"{model} is gated: accept Meta's terms on https://huggingface.co/{model}, then `hf auth login`")


def load_state(weights):
    """The tensors of `checkpoint_files`' weight files."""
    if weights[0].endswith(".pt"):
        return torch.load(weights[0], map_location="cpu", weights_only=True, mmap=True)
    from safetensors.torch import load_file

    return {k: v for path in weights for k, v in load_file(path).items()}


def build(up, config, weights, device):
    """The parts of `SAMAudio` a text-prompted separation runs (codec, proj, the video/anchor alignment, memory_proj,
    timestep embedding, DiT), as upstream builds them, with the checkpoint's weights."""
    with open(config, encoding="utf-8") as f:
        cfg = up.config.SAMAudioConfig(**json.load(f))
    m = up.model.SAMAudio.__new__(up.model.SAMAudio)
    nn.Module.__init__(m)
    m.audio_codec = up.codec.DACVAE(cfg.audio_codec)
    m.transformer = up.transformer.DiT(cfg.transformer)
    m.proj = nn.Linear(cfg.in_channels, cfg.transformer.dim)
    m.align_masked_video = up.model.AlignModalities(cfg.vision_encoder.dim, cfg.transformer.dim)
    m.embed_anchors = up.model.EmbedAnchors(cfg.num_anchors, cfg.anchor_embedding_dim, cfg.transformer.dim)
    m.memory_proj = nn.Linear(cfg.text_encoder.dim, cfg.transformer.dim)
    m.timestep_emb = up.model.SinusoidalEmbedding(cfg.transformer.dim)
    state = load_state(weights)
    own = m.state_dict()
    missing = sorted(set(own) - set(state))
    if missing:
        raise RuntimeError(f"checkpoint lacks {missing[:8]}{'...' if len(missing) > 8 else ''}")
    m.load_state_dict({k: state[k] for k in own}, strict=True)
    del state
    return cfg, m.eval().to(device)


def remove_weight_norm(module):
    """Folds the codec's weight-norm reparametrisations into plain weights (same weights; no norm in the graph)."""
    for mod in module.modules():
        if hasattr(mod, "weight_g") and hasattr(mod, "weight_v"):
            torch.nn.utils.remove_weight_norm(mod)


class export_patches:
    """Upstream code the TorchScript exporter would freeze at the traced length, written as the same arithmetic:
    - DACVAE `NormConv1d.pad` (pad_mode "auto") and the DiT patcher's `Conv1d`: the right "extra" padding is
      `ceil(n_frames)` arithmetic, 0 for every input whose length is a whole number of strides (what the graphs
      get: whole hops, stride-1 patcher), so the padding is the constant (padding_total - right, right);
    - `NormConvTranspose1d.unpad`: the end of the slice counted from the end;
    - DACVAE's TorchScript-scripted `snake` as plain torch (the same formula).
    Verification runs the unpatched modules at other lengths, so a wrong patch fails it."""

    def __init__(self, up):
        self.up = up

    def __enter__(self):
        L, P = self.up.layers, self.up.patcher
        self.saved = [(L.NormConv1d, "pad", L.NormConv1d.pad), (L.NormConvTranspose1d, "unpad", L.NormConvTranspose1d.unpad),
                      (L.Snake1d, "forward", L.Snake1d.forward), (P.Conv1d, "forward", P.Conv1d.forward)]

        def pad(self, x):
            if self.pad_mode == "none":
                return x
            k, d, s = self.kernel_size[0], self.dilation[0], self.stride[0]
            if d != 1 or x.shape[-1] % s:
                raise RuntimeError(f"export patch: NormConv1d k={k} d={d} s={s} on length {x.shape[-1]} is not covered")
            padding_total = k - s  # extra = 0: the length is whole strides
            if self.causal:
                return F.pad(x, (padding_total, 0))
            return F.pad(x, (padding_total, 0))  # right = extra // 2 = 0, left = padding_total - right

        def unpad(self, x):
            if self.pad_mode == "none":
                return x
            padding_total = self.kernel_size[0] - self.stride[0]
            if self.causal:
                return x[..., : x.shape[-1] - padding_total] if padding_total else x
            right = padding_total // 2
            left = padding_total - right
            x = x[..., left:]
            return x[..., :-right] if right else x

        def snake(self, x):
            shape = x.shape
            x = x.reshape(shape[0], shape[1], -1)
            x = x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)
            return x.reshape(shape)

        def conv(self, x):
            if self.stride[0] != 1:
                raise RuntimeError("export patch: patcher Conv1d with stride > 1 is not covered")
            k = (self.kernel_size[0] - 1) * self.dilation[0] + 1
            padding_total = k - self.stride[0]
            right = padding_total // 2
            return nn.Conv1d.forward(self, F.pad(x, (padding_total - right, right)))

        L.NormConv1d.pad, L.NormConvTranspose1d.unpad, L.Snake1d.forward, P.Conv1d.forward = pad, unpad, snake, conv

    def __exit__(self, *exc):
        for cls, name, fn in self.saved:
            setattr(cls, name, fn)


class Encode(nn.Module):
    """`DACVAEEncoder.forward` without its pad (the input is whole hops), transposed as `_get_audio_features`:
    wav [B, 1, N] -> the quantizer's in_proj mean [B, T, 128]."""

    def __init__(self, codec):
        super().__init__()
        self.encoder, self.in_proj = codec.encoder, codec.quantizer.in_proj

    def forward(self, wav):
        z = self.in_proj(self.encoder(wav))
        return z.narrow(1, 0, z.shape[1] // 2).transpose(1, 2)


class Decode(nn.Module):
    """`DACVAE.decode` with the watermark message as an input: features [B, T, 128], message [B, bits] -> wav."""

    def __init__(self, codec):
        super().__init__()
        self.out_proj, self.decoder = codec.quantizer.out_proj, codec.decoder

    def forward(self, features, message):
        return self.decoder(self.out_proj(features.transpose(1, 2)), message)


class Dit(nn.Module):
    """`SAMAudio.forward` for a text prompt with no video and no anchors, one item per batch row (masks all True):
    `align_masked_video(proj(x), zeros)` + the <null> anchor's term are proj(x) + a constant vector."""

    def __init__(self, m):
        super().__init__()
        self.proj, self.memory_proj, self.timestep_emb, self.transformer = m.proj, m.memory_proj, m.timestep_emb, m.transformer
        dev = m.proj.weight.device
        with torch.no_grad():
            zero = torch.zeros(1, 1, m.proj.out_features, device=dev)
            video = torch.zeros(1, m.align_masked_video.conv.in_channels, 1, device=dev)
            const = m.align_masked_video(zero, video)
            ids, align = torch.tensor([[0, m.embed_anchors.embed.padding_idx]], device=dev), torch.zeros(1, 1, dtype=torch.long, device=dev)
            const = m.embed_anchors(const, ids, align)
        self.register_buffer("const", const.reshape(-1).clone())

    def forward(self, noisy, features, text, time):
        dtype = self.proj.weight.dtype
        noisy, features, text, time = (x.to(dtype) for x in (noisy, features, text, time))
        af = torch.cat([features, features], dim=2)
        x = torch.cat([noisy, torch.zeros_like(af), af], dim=2)
        h = self.proj(x) + self.const
        t = time.expand(noisy.shape[0])
        memory = self.memory_proj(text) + self.timestep_emb(t, pos=t).unsqueeze(1)
        return self.transformer(h, t, memory=memory).float()


def export(module, args, names, outputs, dynamic, path):
    """TorchScript export of `module`; a graph over 2 GB gets its weights in `<path>.data` (one file)."""
    import onnx

    work = path + ".export"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    raw = os.path.join(work, os.path.basename(path))
    torch.onnx.export(module, args, raw, input_names=names, output_names=outputs, dynamic_axes=dynamic,
                      opset_version=OPSET, do_constant_folding=True, dynamo=False)
    model = onnx.load(raw)
    data = []
    if sum(t.ByteSize() for t in model.graph.initializer) > TWO_GB or len(os.listdir(work)) > 1:
        data = [os.path.basename(path) + ".data"]
        onnx.save(model, path, save_as_external_data=True, all_tensors_to_one_file=True, location=data[0], size_threshold=1024)
    else:
        onnx.save(model, path)
    del model
    shutil.rmtree(work)
    return data


def ort_session(path, threads, fp16):
    """ORT session to verify `path`: CPU for fp32; DirectML for fp16 (None when this onnxruntime has no DirectML)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    if not fp16:
        return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    if "DmlExecutionProvider" not in ort.get_available_providers():
        return None
    so.enable_mem_pattern = False
    return ort.InferenceSession(path, so, providers=["DmlExecutionProvider"])


def text_features(cfg, prompts, device):
    """`T5TextEncoder.forward` per prompt alone (one text: no padding): last_hidden_state [tokens, 768]."""
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(cfg.name)
    enc = transformers.T5EncoderModel.from_pretrained(cfg.name).eval().to(device)
    out = []
    for _, text in prompts:
        e = tok([text], truncation=True, max_length=cfg.max_length, padding=cfg.pad_mode, return_tensors="pt")
        h = enc(input_ids=e["input_ids"].to(device), attention_mask=e["attention_mask"].to(device),
                output_hidden_states=True)["last_hidden_state"]
        out.append(h[0].float().cpu().numpy())
    del enc
    return out


def verify_audio(path, seconds, hop, rate):
    """Mono `seconds` of `path` (from 30 s on, or the start) or of the synthetic mix, at the codec's rate, cut to
    whole hops."""
    from scipy.signal import resample_poly

    if path is None:
        x, sr = synthetic_mix(int(seconds * VERIFY_RATE) + VERIFY_RATE).mean(0), VERIFY_RATE
    else:
        import soundfile as sf

        x, sr = sf.read(path, dtype="float32", always_2d=True)
        x = x.mean(1)
        start = max(0, min(30 * sr, len(x) - int(seconds * sr)))
        x = x[start:]
    g = np.gcd(rate, sr)
    x = resample_poly(x, rate // g, sr // g).astype(np.float32)
    n = int(seconds * rate) // hop * hop
    return np.ascontiguousarray(x[:n])


def midpoint(f, y, steps):
    """Sabitori's ODE loop (`sam_audio::midpoint`): torchdiffeq's midpoint from t = 0 to 1 in `steps` steps."""
    dt = 1.0 / steps
    for k in range(steps):
        t = k * dt
        k1 = f(t, y)
        y = y + dt * f(t + dt / 2, y + dt / 2 * k1)
    return y


def convert_one(model_id, a, up, device):
    t_start = time.perf_counter()
    name = model_id.rstrip("/").split("/")[-1]
    out_dir = os.path.join(a.out, export_dir_name(name, a.precision))
    done = existing_export(out_dir, a.force, name, MANIFEST_FORMAT)
    if done:
        return done
    prompts = [tuple(p.split("=", 1)) if "=" in p else (p.strip().title(), p.strip()) for p in a.prompt]
    stems = [s for s, _ in prompts]
    if len(set(s.lower() for s in stems)) != len(stems) or any(not s or not t for s, t in prompts):
        raise ValueError(f"--prompt: stem names must be unique and prompts non-empty, got {a.prompt}")
    config, *weights = checkpoint_files(model_id)
    log(f"{name}: building")
    cfg, m = build(up, config, weights, device)
    codec = m.audio_codec
    remove_weight_norm(codec)
    hop, rate, dim = cfg.audio_codec.hop_length, cfg.audio_codec.sample_rate, cfg.audio_codec.codebook_dim
    bits = codec.decoder.wm_model.msg_processor.nbits
    max_frames = cfg.transformer.max_positions
    fp16 = a.precision == "fp16"
    tmp_dir = partial_dir(out_dir)
    rng = np.random.default_rng(0)

    log(f"{name}: text features ({cfg.text_encoder.name}) for {', '.join(t for _, t in prompts)}")
    texts = text_features(cfg.text_encoder, prompts, device)
    offset, entries = 0, []
    with open(os.path.join(tmp_dir, "prompts.f32"), "wb") as f:
        for (stem, text), h in zip(prompts, texts):
            f.write(h.astype("<f4").tobytes())
            entries.append({"stem": stem, "text": text, "offset": offset, "tokens": int(h.shape[0])})
            offset += h.shape[0]

    # References: the unmodified upstream modules in fp32 at lengths other than the traced ones.
    wav = verify_audio(a.verify_audio, a.verify_seconds, hop, rate)
    T = len(wav) // hop
    message = rng.integers(0, 2, (1, bits)).astype(np.float32)
    noise = rng.standard_normal((1, T, 2 * dim)).astype(np.float32)
    text0 = texts[0][None]
    tt = lambda x: torch.from_numpy(x).to(device)
    ref = {}
    with torch.no_grad():
        feats = codec(tt(wav)[None, None]).transpose(1, 2)  # DACVAEEncoder.forward (no pad needed: whole hops)
        ref["encode"] = feats.cpu().numpy()
        ref["decode"] = codec.decoder(codec.quantizer.out_proj(feats.transpose(1, 2)), tt(message)).cpu().numpy()
        af = torch.cat([feats, feats], dim=2)
        common = dict(audio_features=af, text_features=tt(text0), text_mask=torch.ones(1, text0.shape[1], dtype=torch.bool, device=device),
                      masked_video_features=af.new_zeros(1, m.align_masked_video.conv.in_channels, T),
                      anchor_ids=torch.tensor([[0, m.embed_anchors.embed.padding_idx]], device=device),
                      anchor_alignment=torch.zeros(1, T, dtype=torch.long, device=device),
                      audio_pad_mask=torch.ones(1, T, dtype=torch.bool, device=device))
        ref["dit"] = m.forward(noisy_audio=tt(noise), time=torch.full((1,), 0.375, device=device), **common).cpu().numpy()
        from torchdiffeq import odeint

        states = odeint(lambda t, y: m.forward(noisy_audio=y, time=t.expand(1), **common), tt(noise),
                        torch.tensor([0.0, 1.0], device=device), **up.model.DFLT_ODE_OPT)
        gen = states[-1].transpose(1, 2).reshape(2, dim, T)
        ref["pipeline"] = torch.cat([codec.decoder(codec.quantizer.out_proj(gen[i:i + 1]), tt(message)) for i in range(2)]).cpu().numpy()

    log(f"{name}: exporting")
    t_export = time.perf_counter()
    graphs = {}
    with torch.no_grad(), export_patches(up):
        trace_t = 50
        enc_m, dec_m = Encode(codec).eval(), Decode(codec).eval()
        graphs["encode"] = {"onnx": "codec_encode.onnx", "data": export(
            enc_m, (torch.zeros(2, 1, trace_t * hop, device=device),), ["wav"], ["features"],
            {"wav": {0: "batch", 2: "samples"}, "features": {0: "batch", 1: "frames"}}, os.path.join(tmp_dir, "codec_encode.onnx"))}
        graphs["decode"] = {"onnx": "codec_decode.onnx", "data": export(
            dec_m, (torch.zeros(2, trace_t, dim, device=device), torch.zeros(2, bits, device=device)), ["features", "message"], ["wav"],
            {"features": {0: "batch", 1: "frames"}, "message": {0: "batch"}, "wav": {0: "batch", 2: "samples"}},
            os.path.join(tmp_dir, "codec_decode.onnx"))}
        dit = Dit(m)
        if fp16:
            dit = dit.half()
        graphs["dit"] = {"onnx": "dit.onnx", "data": export(
            dit, (torch.randn(2, trace_t, 2 * dim, device=device), torch.randn(2, trace_t, dim, device=device),
                  torch.randn(1, 7, cfg.text_encoder.dim, device=device), torch.full((1,), 0.5, device=device)),
            ["noisy", "features", "text", "time"], ["velocity"],
            {"noisy": {0: "batch", 1: "frames"}, "features": {0: "batch", 1: "frames"}, "text": {1: "tokens"},
             "velocity": {0: "batch", 1: "frames"}}, os.path.join(tmp_dir, "dit.onnx"))}
    t_export = round(time.perf_counter() - t_export, 1)
    del m, codec, dit, enc_m, dec_m, common, feats, af, states, gen
    if device.type == "cuda":
        torch.cuda.empty_cache()
    for g in graphs.values():
        g["weights"] = sum(os.path.getsize(os.path.join(tmp_dir, f)) for f in [g["onnx"], *g["data"]])

    log(f"{name}: verifying")
    gates = MIN_SDR[a.precision]
    checks = {}
    path = lambda g: os.path.join(tmp_dir, graphs[g]["onnx"])
    enc = ort_session(path("encode"), a.threads, False)
    dec = ort_session(path("decode"), a.threads, False)
    feats = enc.run(None, {"wav": wav[None, None]})[0]
    checks["encode"] = sdr_db(ref["encode"], feats)
    checks["decode"] = sdr_db(ref["decode"], dec.run(None, {"features": ref["encode"], "message": message})[0])
    sess = ort_session(path("dit"), a.threads, fp16)
    if sess is None:
        log(f"{name}: no DirectML in this onnxruntime; the fp16 transformer is not verified")
        checks["dit"] = checks["pipeline"] = None
    else:
        time_in = lambda t: np.full((1,), t, np.float32)
        field = lambda t, y: sess.run(None, {"noisy": y, "features": feats, "text": text0, "time": time_in(t)})[0]
        checks["dit"] = sdr_db(ref["dit"], sess.run(None, {"noisy": noise, "features": ref["encode"], "text": text0, "time": time_in(0.375)})[0])
        y = midpoint(field, noise, 16)
        gen = y.transpose(0, 2, 1).reshape(2, dim, T).transpose(0, 2, 1)
        out = np.concatenate([dec.run(None, {"features": np.ascontiguousarray(gen[i:i + 1]), "message": message})[0] for i in range(2)])
        checks["pipeline"] = sdr_db(ref["pipeline"], out)
    result = {"model": name, "out": out_dir, "precision": a.precision, "exportSeconds": t_export,
              "verifySdrDb": {k: None if v is None else round(v, 1) for k, v in checks.items()}}
    bad = {k: v for k, v in checks.items() if v is not None and not v > gates["pipeline" if k == "pipeline" else "graph"]}
    if bad:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"ORT vs torch SDR below the gates {gates} for {bad}: {json.dumps(result)}")

    licence = os.path.join(a.sam_audio_src, "LICENSE")
    shutil.copyfile(licence, os.path.join(tmp_dir, "LICENSE-SAM.txt"))
    manifest = {
        "format": MANIFEST_FORMAT,
        "family": FAMILY,
        "source": {"model": model_id, "file": name, "hash": model_hash(weights[0])},
        "sampleRate": rate,
        "hop": hop,
        "featureDim": dim,
        "textDim": cfg.text_encoder.dim,
        "watermarkBits": bits,
        "maxFrames": max_frames,
        "precision": a.precision,
        "backends": ["directml", "webgpu"] if fp16 else ["directml", "webgpu", "cpu"],
        "graphs": graphs,
        "textFeatures": "prompts.f32",
        "textEncoder": cfg.text_encoder.name,
        "prompts": entries,
        "ode": {"method": "midpoint", "steps": 16},
        "license": "LICENSE-SAM.txt",
        "converter": {"version": CONVERTER_VERSION, "samAudio": SAM_AUDIO_COMMIT, "dacvae": DACVAE_COMMIT},
        "verify": result["verifySdrDb"],
    }
    publish(tmp_dir, out_dir, manifest)
    result["totalSeconds"] = round(time.perf_counter() - t_start, 1)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", nargs="+", default=[DEFAULT_MODEL],
                   help=f"Hugging Face ids or folders with config.json + checkpoint.pt (default {DEFAULT_MODEL}; "
                        "also facebook/sam-audio-small, -base and the -tv variants, and the ungated "
                        "audioghostai/sam-audio-*)")
    p.add_argument("--prompt", nargs="+", default=DEFAULT_PROMPTS,
                   help="STEM=TEXT (or TEXT, stem = its title case): one stem each, in this order "
                        f"(default {' '.join(DEFAULT_PROMPTS)})")
    p.add_argument("--precision", choices=["fp16", "fp32"], default="fp16",
                   help="fp16 (default): half the transformer's memory, GPU backends only; fp32: every backend")
    p.add_argument("--out", default=None, help="models dir (default: $SABITORI_MODELS_DIR or the repo's models/)")
    p.add_argument("--sam-audio-src", default=None, help="facebookresearch/sam-audio checkout (default .references/sam-audio)")
    p.add_argument("--dacvae-src", default=None, help="facebookresearch/dacvae checkout (default .references/dacvae)")
    p.add_argument("--device", default=None, help="torch device for the references (default: cuda when available)")
    p.add_argument("--verify-audio", default=None, help="audio file to verify with (default: synthetic mix)")
    p.add_argument("--verify-seconds", type=float, default=4.0, help="length of the whole-separation check (default 4)")
    p.add_argument("--force", action="store_true", help="re-export existing outputs")
    p.add_argument("--threads", type=int, default=6, help="CPU threads for torch and ORT (default 6)")
    a = p.parse_args()
    guard.start_ram_watchdog()
    a.out = a.out or default_models_dir()
    a.sam_audio_src = source_dir(a.sam_audio_src, "sam-audio")
    a.dacvae_src = source_dir(a.dacvae_src, "dacvae")
    if not 1.0 <= a.verify_seconds <= 30.0:
        sys.exit(f"--verify-seconds must be 1-30, got {a.verify_seconds}")
    torch.set_grad_enabled(False)
    device = guard.torch_device(a.device, a.threads)
    up = import_upstream(a.sam_audio_src, a.dacvae_src)
    run_jobs(({"model": m}, lambda m=m: convert_one(m, a, up, device)) for m in a.model)


if __name__ == "__main__":
    main()
