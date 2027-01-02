<p align="center"><img src="assets/logo/sabitori.svg" alt="Sabitori logo" width="160" /></p>

# Sabitori

錆取り — a Rust rewrite of [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui): fast, resource-bounded vocal and stem separation.

- **Backends:** DirectML (Windows), WebGPU via Dawn (Windows, Linux, macOS), CPU — all through ONNX Runtime. No silent fallbacks.
- **Resource control:** choose the GPU, cap VRAM, set CPU threads. Sabitori always leaves a quarter of the VRAM budget (at least 1 GB) and 4 GB of RAM free: large models are split into slices sized to fit, and a job that would go past either limit, or whose VRAM other programs take while it runs, is stopped at once instead of spilling into system memory.
- **Surfaces:** Tauri desktop app (Solid + [soulwindow](https://github.com/FuouM/soulwindow)) and `sabitori-cli` with JSON output for scripts and agents.

![Sabitori: BS-Roformer ep 17 split into drums, bass, other and vocals, each stem on its own lane](assets/screenshot.png)

Status: Phases 0–6 done, plus a Windows portable build: MDX-Net, BS-Roformer (v1 and v2), Mel-Band Roformer, SCNet, MDX23C, Bandit, VR Architecture and Apollo restoration, in the CLI and (separation) the app, matching UVR's output to float rounding (Bandit and Apollo Vocal_Restore to the limit their float32 STFT sensitivity allows: see PLAN.md). See [PLAN.md](PLAN.md) for the roadmap and open items.

## Download (Windows)

Portable zip on the [Releases](https://github.com/FuouM/Sabitori/releases) page: unzip anywhere, run `sabitori.exe`, then pick a model in the model list: it downloads when you first separate with it, only the parts your GPU backend runs (converted models on Hugging Face: [FuouM/Sabitori_UVR](https://huggingface.co/FuouM/Sabitori_UVR)). **Models → Manage models…** downloads models ahead of time and deletes them. Settings, models and the app's browser data (`webview\`) stay in the app's folder; nothing goes to `%APPDATA%` or `%LOCALAPPDATA%`. **Help → Check for updates…** (or `sabitori-cli update`) updates the folder in place (**Help → Check for updates at startup** looks for one at each start; off by default): it downloads only the files that changed in the latest release, usually just the two executables, and checks each against the release's signed file list.

## Setup (Windows)

Sabitori builds against [yojin](https://github.com/FuouM/yojin) (guarded ONNX Runtime, a git dependency). Its `download_ort.ps1` fetches the runtime libraries, so clone yojin next to this repo once:

```powershell
git clone https://github.com/FuouM/yojin ..\yojin
.\setup_env.ps1                     # Rust toolchain in .rust\ (or set SABITORI_RUST_DIR to an existing one)
..\yojin\download_ort.ps1 -Dest .   # ONNX Runtime + DirectML + WebGPU EP DLLs
npm install
.\dev.ps1                           # run the app
```

Sabitori runs the models in its models folder (**Models → Models folder…**, `models\` next to the executable by default); no Ultimate Vocal Remover install is needed to run them. The model list also shows the hub's converted models that are not downloaded yet: picking one fetches its manifest (a few KB), and its first job downloads the graphs its plan runs on the chosen backend (`sabitori-cli separate` does the same). **Models → Manage models…** downloads models ahead of time, one backend's graphs or all of them (`sabitori-cli download [--backend B]`), and deletes models. Meta's [Stem Fission](https://github.com/facebookresearch/stem-fission) v1-Small (vocals, drums, bass, other; MIT) is on the hub: about twice the track's length on an RTX 3060. Two more are too slow there to be worth a download and convert from a source checkout only (each downloads its weights): Stem Fission's Large models (`tools\convert.py --stem-fission --model stem-fission-v1-Large`) and Meta's 12-stem [DeFormer](https://huggingface.co/facebook/DeFormer) (`tools\convert.py --deformer --model deformer_s`; non-commercial use only, CC-BY-NC 4.0), about 17 times the track's length for `deformer_s` and 24 times for `stem-fission-v1-Large-vocals`. `stem-fission-v1-Large` (4.1 GB) is the best and by far the slowest; `stem-fission-v1-Large-1pass` takes a third of its time at a lower quality, `stem-fission-v1-Large-vocals` too by separating only the vocals; `stem-fission-dereverb-v1-Large` (3.6 GB) removes the reverb from isolated vocals. An overlap of 4 instead of 2 is upstream's `highest` quality. The Large models need WebGPU on a 12 GB card: their DirectML plans are too big for it. To import from an existing UVR install, pick its folder with **Models → UVR folder…** (or set `SABITORI_UVR_DIR`) and open **Models → Import models…**. MDX-Net (`.onnx`) models import instantly: Sabitori copies them unchanged next to UVR's parameters for them (`sabitori-cli package-mdx --uvr-dir <UVR folder>` does all of them). BS-Roformer, Mel-Band Roformer, SCNet, MDX23C and Bandit checkpoints (`.ckpt`) and VR Architecture models (`.pth`) import once converted to ONNX on your machine:

```powershell
cd tools; uv sync --python 3.12; cd ..                     # converter env (needs uv; installs CUDA torch)
tools\.venv\Scripts\python.exe tools\convert.py --list     # which checkpoints convert
tools\.venv\Scripts\python.exe tools\convert.py --model model_bs_roformer_ep_317_sdr_12.9755
tools\.venv\Scripts\python.exe tools\convert_vr.py            # every VR model, ~30 s each
```

Sabitori is portable: converted models go to `models\` next to the Sabitori executable (or `SABITORI_MODELS_DIR`); nothing is written to per-user folders. Apollo restoration: convert with `tools\.venv\Scripts\python.exe tools\convert_apollo.py`, then `sabitori-cli separate in.wav --model Default_Model` writes `in_restored.wav`.

SAM-Audio (Meta's text-prompted separation, experimental, not checked on hardware yet): accept the terms on [facebook/sam-audio-large](https://huggingface.co/facebook/sam-audio-large), `hf auth login`, clone [sam-audio](https://github.com/facebookresearch/sam-audio) and [dacvae](https://github.com/facebookresearch/dacvae) into `.references\`, `uv sync --group sam-audio` in `tools\`, then `tools\.venv\Scripts\python.exe tools\convert_sam_audio.py [--prompt Vocals=vocals Drums=drums ...] [--precision fp16|fp32]`. `sabitori-cli separate in.wav --model sam-audio-large [--stem Vocals]` writes one file per prompt (with `--stem`, that prompt and the rest of the mix). The weights are under Meta's SAM License, which every export carries as `LICENSE-SAM.txt`.

```powershell
. .\env.ps1
& "$env:CARGO_HOME\bin\cargo.exe" build --release -p sabitori-cli
$cli = ".\target\release\sabitori-cli.exe"
& $cli backends
& $cli package-mdx Kim_Vocal_2 --uvr-dir <UVR folder>   # once: into the models folder
& $cli models                                  # what the models folder holds
& $cli separate song.flac --model Kim_Vocal_2 --out stems --format flac
& $cli --json separate a.wav b.mp3 --model Kim_Vocal_2 --backend webgpu --overlap 0.25 --denoise
& $cli compare reference.wav estimate.wav      # SDR per channel, peak difference
```

`separate` options mirror UVR's settings: MDX-Net `--overlap default|0.25|…`, `--denoise`, `--invert-spec`, `--compensate`; MDX-C `--mdxc-overlap N`; VR `--aggression 0-50`, `--tta`, `--post-process [--threshold 0.2]`, `--high-end`; all: `--stems both|primary|secondary`, `--format wav|wav24|wav32f|flac|flac24|mp3|mp3-<kbps>`, `--normalize`. Resource options: `--backend`, `--adapter`, `--threads`, `--batch`, `--no-fusion`, `--vram-limit-gb`, `--vulkan` (WebGPU on Vulkan, Windows, single-GPU machines).

## Speed

RTX 3060 / Ryzen 5 3600, MDX-Net `Kim_Vocal_2`, a 3 min 24 s song, model load excluded. Sabitori writes both stems as 16-bit WAV; the reference writes 32-bit float WAV.

| Pipeline | Time (s) | Realtime |
|---|---|---|
| UVR's algorithm (upstream Python, ONNX Runtime DirectML) | 9.2 | 22× |
| Sabitori, DirectML | 5.8 | 35× |
| Sabitori, WebGPU | 12.8 | 16× |

Separation time is GPU-bound: STFT, iSTFT and overlap-add run on worker threads while the model runs, so 98% of it is inside the model. Output matches UVR to float rounding (SDR above 120 dB against the upstream code on DirectML, WebGPU and CPU, including 48 kHz input, denoise, spectral inversion and non-default overlap).

Roformers, 60 s clip, model load included (reference: the upstream PyTorch code on CUDA, which UVR runs):

| Model | PyTorch CUDA | Sabitori DirectML | Sabitori WebGPU | Peak VRAM (DirectML / WebGPU) |
|---|---|---|---|---|
| BS-Roformer ep 317 | 39 s | 58 s | 101 s (Vulkan: 88 s) | 3.75 / 2.57 GiB |
| Mel-Band Roformer ep 3005 | 33 s | 54 s | 74 s | 3.53 / 2.74 GiB |

## License

AGPL-3.0. Model files keep their own licenses: the converted models Sabitori downloads (Hugging Face `FuouM/Sabitori_UVR`) credit each author and license, and any model is removed on request.

The logo (`assets/logo/`) is part of the project: `sabitori.svg` (full colour), `sabitori-icon.svg` (cropped to the mark, 64 px and up), the simplified marks `sabitori-small.svg` (32–48 px) and `sabitori-tiny.svg` (16–24 px), and `sabitori-mono.svg` (the tiny mark in one colour, `currentColor`). `assets\logo\build-icons.ps1` regenerates `src-tauri/icons` from them.
