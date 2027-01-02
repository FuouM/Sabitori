"""Convert UVR's MDX-C checkpoints (BS-Roformer v1/v2, Mel-Band Roformer, SCNet, MDX23C, Bandit) to ONNX for Sabitori.

    convert.py [--uvr-dir DIR] [--out MODELS_DIR] [--model NAME ...] [--dim-t N] [--list]
               [--verify-audio FILE] [--force] [--device cuda|cpu] [--threads N]

For every `.ckpt` in `<uvr>/models/MDX_Net_Models` (or the `--model` names) this resolves UVR's model
data and YAML exactly as the installed UVR does (`sabiconv/mdxc_uvr.py`), builds the vendored class, and
exports the body between STFT and iSTFT as static-shape graphs (opset 17, TorchScript exporter):

    input  spec      [1, 2, F, T, 2]     float32, STFT per channel, last axis (re, im)
    output spec_out  [1, N, 2, F, T, 2]  float32, before iSTFT, N = stems in manifest order

The manifest's `stft` says which STFT: torch.stft (reflect pad, `normalized` = 1/sqrt(n_fft)) or, for Bandit,
torchaudio's Spectrogram (`padMode` "constant": zero pad; `normalization` "window": 1/sqrt(sum w^2)).

A stage that runs an earlier stage's graph again on other tensors (Stem Fission's refinement passes) is a repeated stage
(`Stage.again`): exported, measured and loaded once.

Each family (`families/`: roformer, scnet, mdx23c, bandit) defines its stages, which pass named tensors; each
stage is its own session run, so GPU memory is reclaimed at every stage boundary, and row-sliced stages leave
their row axis free. Each stage's manifest entry carries an upper bound on its activation memory (every tensor
alive at once: bytes per row + fixed) and its weight bytes, which the runtime plans against. Each export is
verified on ORT CPU (stage chain, sliced stages in slices) against the unmodified torch forward (audio domain,
one chunk; torch on CPU) and must reach SDR > 100 dB.
Output: `<out>/<name>-t<T>/{stage_*.onnx, coarse graphs, manifest.json}` (manifest format 3: `stages`, `plans`,
`uvrData` = UVR's model-data entry, verbatim).

Segment size: without `--dim-t`, UVR's default segment ('Default', chunk = YAML audio.chunk_size).
`--dim-t N` is UVR's segment size N: chunk = find_hop_size(cfg) * (N - 1). The folder's T is the
graph's frame count, 1 + (chunk + padRight) // hop.

Rewrites (export only; the math is the torch forward's): shared ones in `sabiconv` (R1 GLU, R5 GroupNorm, R6
Concat trees: `rewrites`; R7 RNN unroll, R11 conv channel padding: `graph`; R10 composed coarse graphs:
`stages.compose_chain`), family-specific ones with the family (R2 mask Gathers, R3 complex multiply, R4 SCNet DFT,
R8 Roformer row stages, R9 Roformer DirectML attention).
"""

import argparse
import copy
import importlib
import importlib.util
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import sabiconv  # noqa: F401  before torch: it sets torch's CPU allocator
import torch
import torch.nn.functional as F

from sabiconv import deformer, guard, mdxc_uvr, msst, stem_fission, uvr as uvr_mod
from sabiconv.cli import (Phases, add_common_args, default_models_dir, existing_export, export_dir, log, partial_dir,
                          run_jobs, select_models)
from sabiconv.graph import fold_graph
from sabiconv.manifest import MDXC_FORMATS, check_single_file, mdxc_format, plan_entries, publish, stage_entry
from sabiconv.memory import Measured
from sabiconv.mdxc_uvr import BANDIT, BS, BS2, MDX23C, MEL, SCNET
from sabiconv.rewrites import export_rewrites
from sabiconv.stages import chain_live, export_stage, trace_pass
from sabiconv.verify import check_sdr, cpu_session, run_chain, sdr_db, verify_chunk

CONVERTER_VERSION = "0.13.0"
VARIANT_ROWS = 4  # bands each R9 time-stage graph is checked on (bands are independent)
# model type (UVR class, or MSST model_type for `--msst` checkpoints) -> module in `families/`, imported on first use
FAMILIES = {BS: "roformer", BS2: "roformer", MEL: "roformer", SCNET: "scnet", MDX23C: "mdx23c", BANDIT: "bandit",
            "bs_roformer": "roformer_msst", "bs_conformer": "roformer_msst", "bs_mamba2": "bs_mamba2",
            "scnet_tran": "scnet_msst", "scnet_masked": "scnet_msst", "dttnet": "dttnet",
            "segm_models": "spec_unet", "swin_upernet": "spec_unet", "sc_former": "sc_former",
            "scnet_roformer": "sc_former", "mel_band_roformer": "roformer_msst", "mdx23c": "mdx23c", "scnet": "scnet",
            "htdemucs": "htdemucs", "sub_roformer": "sub_roformer", "deformer": "deformer",
            "stem_fission": "stem_fission"}


def family(model_type):
    return importlib.import_module(f"families.{FAMILIES[model_type]}")


def ported(model_type):
    """An MSST model_type is ported once its family module exists."""
    return model_type in FAMILIES and importlib.util.find_spec(f"families.{FAMILIES[model_type]}") is not None


# ---------------------------------------------------------------- STFT geometry (what Rust runs)


class Geometry:
    def __init__(self, info, model, chunk):
        self.chunk = chunk
        self.pad_mode = "reflect"  # torch.stft's default
        self.normalization = "frameLength"  # torch.stft normalized=True: 1/sqrt(n_fft)
        # torch.stft center=True; else frames from pad_left zeros (manifest `center`, `padLeft`), Nyquist bin kept
        self.center, self.pad_left, self.drop_nyquist = True, 0, False
        # "demucs": the model's own `_spec` / `_ispec` (manifest stft `layout`; the model also reads and writes the
        # chunk's waveform: `mix`, `wave_out`)
        self.layout = None
        self.subband = None
        self.wave_input = False  # the graph also reads the chunk's waveform (`mix`)
        kind = family(info.model_type).GEOMETRY  # which STFT the model runs (families/__init__.py)
        if callable(kind):
            g = kind(model, chunk)
            self.n_fft, self.hop, self.win = g["n_fft"], g["hop"], g["win"]
            self.normalized, self.window, self.pad_right = g["normalized"], g["window"], g["pad_right"]
            self.pad_mode = g.get("pad_mode", self.pad_mode)
            self.normalization = g.get("normalization", self.normalization)
            self.center = g.get("center", self.center)
            self.pad_left = g.get("pad_left", self.pad_left)
            self.drop_nyquist = g.get("drop_nyquist", self.drop_nyquist)
            self.layout = g.get("layout")
            # SubRoformer: the host hands over each chunk's analytic signal in `subband` polyphase components and
            # takes back waveforms (manifest `subband`); the STFT fields describe the graph's own subband STFT
            self.subband = g.get("subband")
            self.wave_input = self.layout == "demucs" or g.get("wave_input", False)
            if self.layout == "demucs":
                self.spec_fn, self.ispec_fn = g["spec"], g["ispec"]
        elif kind == "mdx23c":
            self.n_fft = self.win = model.stft.n_fft
            self.hop = model.stft.hop_length
            self.normalized = False  # tfc_tdf_v3.py STFT: torch.stft defaults, periodic Hann, center
            self.window = "hann"
            self.pad_right = 0
        elif kind == "scnet":
            c = model.stft_config
            self.n_fft, self.hop, self.win = c["n_fft"], c["hop_length"], c["win_length"]
            self.normalized = c["normalized"]
            self.window = "rect"
            # scnet.py:332-334
            pad = self.hop - chunk % self.hop
            if (chunk + pad) // self.hop % 2 == 0:
                pad += self.hop
            self.pad_right = pad
        elif kind == "bandit":
            # _spectral.py: torchaudio Spectrogram / InverseSpectrogram; their normalized=True is the window norm
            # (forward / sqrt(sum w^2), inverse * it), pad_mode from the config ("constant": zeros).
            s = model.stft
            if not torch.equal(s.window, torch.hann_window(s.n_fft)) or s.win_length != s.n_fft:
                raise ValueError("Bandit STFT window is not a full-length periodic Hann")
            self.n_fft, self.hop, self.win = s.n_fft, s.hop_length, s.win_length
            self.normalized = bool(s.normalized)
            if s.normalized not in (True, False, "window"):
                raise ValueError(f"Bandit STFT normalized={s.normalized!r}")
            self.normalization = "window"
            self.pad_mode = s.pad_mode
            self.window = "hann"
            self.pad_right = 0
        else:
            kw = model.stft_kwargs
            self.n_fft, self.hop, self.win = kw["n_fft"], kw["hop_length"], kw["win_length"]
            self.normalized = kw["normalized"]
            self.window = "hann"
            self.pad_right = 0
        if self.pad_mode not in ("reflect", "constant"):
            raise ValueError(f"STFT pad_mode {self.pad_mode!r} is not representable in the manifest")
        if self.center and self.pad_left:
            raise ValueError("STFT pad_left needs center=False")
        if not self.center and (self.pad_mode != "constant" or self.win != self.n_fft or self.normalized):
            raise ValueError("uncentred STFT: zero padding, a full-length window, no normalization")
        if self.subband:
            self.dim_t = g["dim_t"]  # the subband STFT's frames
        elif self.layout == "demucs":
            # demucs `_spec`: ceil(L / hop) frames (hop = n_fft / 4, periodic Hann, normalized, Nyquist dropped)
            if (self.hop * 4, self.win, self.window, self.normalized, self.drop_nyquist, self.pad_right) != (
                    self.n_fft, self.n_fft, "hann", True, True, 0):
                raise ValueError("demucs layout: hop n_fft/4, full Hann window, normalized, no Nyquist, no padRight")
            self.dim_t = -(-chunk // self.hop)
        elif self.center:
            self.dim_t = 1 + (chunk + self.pad_right) // self.hop
        else:
            self.dim_t = 1 + (self.pad_left + chunk + self.pad_right - self.n_fft) // self.hop

    def manifest_stft(self):
        """Manifest `stft`; the uncentred layout's fields only when they differ from the centred default."""
        e = {"nFft": self.n_fft, "hop": self.hop, "window": self.window, "normalized": bool(self.normalized),
             "padMode": self.pad_mode, "normalization": self.normalization}
        if not self.center:
            e["center"], e["padLeft"] = False, self.pad_left
        if self.drop_nyquist:
            e["dropNyquist"] = True
        if self.layout:
            e["layout"] = self.layout
        return e

    def _window(self):
        if self.window == "hannInterior":  # MATLAB hanning(n), SC-Former: float64, then float32
            n = torch.arange(self.win, dtype=torch.float64) + 1
            return (0.5 * (1 - torch.cos(2 * np.pi * n / (self.win + 1)))).float()
        return torch.hann_window(self.win) if self.window == "hann" else None

    def _window_norm(self):
        """torchaudio's normalized=True (Bandit): the forward divides by sqrt(sum w^2) after an unnormalized
        torch.stft, the inverse multiplies by it first. None otherwise (torch.stft normalizes itself, or not at all)."""
        return self._window().pow(2.0).sum().sqrt() if self.normalized and self.normalization == "window" else None

    def _torch_normalized(self):
        return bool(self.normalized) and self.normalization == "frameLength"

    def stft(self, audio):
        """audio [B, S, chunk] -> spec [B, S, F, T, 2]; subband: [B, S, 2, factor, chunk / factor], the analytic
        signal's polyphase components (sample t1 * factor + t2 at [.., t2, t1])"""
        if self.subband:
            from models.sub_roformer.frontend.subband.dsp.analytic import real_to_analytic

            z = real_to_analytic(audio)
            B, S, L = audio.shape
            z = torch.stack([z.real, z.imag], 2).reshape(B, S, 2, L // self.subband, self.subband)
            return z.transpose(3, 4).contiguous()
        if self.layout == "demucs":
            return torch.view_as_real(self.spec_fn(audio))
        if self.pad_right or self.pad_left:
            audio = F.pad(audio, (self.pad_left, self.pad_right))
        B, S, L = audio.shape
        z = torch.stft(audio.reshape(B * S, L), n_fft=self.n_fft, hop_length=self.hop, win_length=self.win,
                       window=self._window(), center=self.center, pad_mode=self.pad_mode,
                       normalized=self._torch_normalized(), return_complex=True)
        if self.drop_nyquist:
            z = z[:, :-1]
        norm = self._window_norm()
        if norm is not None:
            z = z / norm
        z = torch.view_as_real(z)
        return z.reshape(B, S, *z.shape[1:])

    def istft(self, spec_out):
        """spec_out [B, N, S, F, T, 2] -> audio [B, N, S, chunk] (`length` = chunk + padRight, then cropped)"""
        if self.subband:  # [N * S, chunk] (stem-major): the waveforms already
            return spec_out.reshape(1, -1, 2, self.chunk)
        B, N, S, Fr, T, _ = spec_out.shape
        if self.layout == "demucs":
            return self.ispec_fn(torch.view_as_complex(spec_out.contiguous()), self.chunk)
        z = torch.view_as_complex(spec_out.reshape(B * N * S, Fr, T, 2).contiguous())
        if self.drop_nyquist:
            z = F.pad(z, (0, 0, 0, 1))
        norm = self._window_norm()
        if norm is not None:
            z = z * norm
        if not self.center:
            # irfft, window, overlap-add, divided by the overlap-added squared window, cropped after pad_left
            # (sc_former.py istft)
            w = self._window()
            frames = torch.fft.irfft(z, n=self.n_fft, dim=1) * w[:, None]
            total = (T - 1) * self.hop + self.n_fft
            fold = dict(output_size=(1, total), kernel_size=(1, self.n_fft), stride=(1, self.hop))
            y = F.fold(frames, **fold).reshape(B, N, S, total)
            envelope = F.fold((w**2)[None, :, None].expand(1, -1, T), **fold).reshape(total)
            return y[..., self.pad_left : self.pad_left + self.chunk] / envelope[self.pad_left : self.pad_left + self.chunk]
        y = torch.istft(z, n_fft=self.n_fft, hop_length=self.hop, win_length=self.win, window=self._window(),
                        center=True, normalized=self._torch_normalized(), length=self.chunk + self.pad_right)
        y = y.reshape(B, N, S, -1)
        return y[..., : -self.pad_right] if self.pad_right else y


def convert_one(info, a, uvr):
    t_start = time.perf_counter()
    phases = Phases()
    fam = family(info.model_type)
    from_msst, from_deformer = info.kind == "msst", info.kind == "deformer"
    from_stem_fission = info.kind == "stemFission"
    with phases("build"):
        model = (msst.build_model(info, fam.build_msst) if from_msst else deformer.build_model(info) if from_deformer
                 else stem_fission.build_model(info) if from_stem_fission else mdxc_uvr.build_model(info))
    # MSST's demix runs its config's chunk; --dim-t is UVR's segment size (find_hop_size * (N - 1)) for either source
    if from_msst and info.model_type == "htdemucs" and a.dim_t is not None:
        raise SystemExit(f"{info.name}: --dim-t does not apply to MSST's demucs mode (chunk = samplerate * segment)")
    if from_deformer and a.dim_t is not None:
        raise SystemExit(f"{info.name}: --dim-t does not apply to DeFormer (its window is part of the architecture)")
    if from_stem_fission and a.dim_t is not None:
        raise SystemExit(f"{info.name}: --dim-t does not apply to Stem Fission (it runs on 8-second chunks)")
    chunk = (msst.chunk_size(info.cfg, info.model_type) if from_msst and a.dim_t is None
             else mdxc_uvr.chunk_size(info.cfg, a.dim_t))
    geo = Geometry(info, model, chunk)
    rate = msst.sample_rate(info.cfg) if from_msst else mdxc_uvr.SAMPLE_RATE  # the audio's (manifest `sampleRate`)
    # The Demucs hybrids and Stem Fission's encoder also read the chunk's waveform; the hybrids write their time
    # branch's stems too (added after the iSTFT).
    wave_out = geo.layout == "demucs"
    out_dir = export_dir(a.out, info.name, f"t{geo.dim_t}")
    if skipped := existing_export(out_dir, a.force, info.name, MDXC_FORMATS):
        return skipped
    log(f"{info.name}: {info.model_type}, chunk {geo.chunk}, padRight {geo.pad_right}, T {geo.dim_t}")

    with phases("audio"):
        audio = torch.from_numpy(verify_chunk(a.verify_audio, uvr, geo.chunk, rate)).unsqueeze(0)
    # The reference is the unmodified torch forward on CPU (pocketfft, as UVR's CPU/DirectML runs). On CUDA, cuFFT
    # keeps the DC/Nyquist imaginary parts SCNet's FFTs and the Roformers' masks carry (SCNet ~50 dB, Roformers up
    # to 33 dB apart), and even with the iSTFT on CPU the 1101-frame Karaoke_GaboxV1 drifted to 77 dB over its
    # chained stages (each stage 121-136 dB alone; CPU torch vs this graph: 107 dB). `device` (CUDA when available)
    # only runs the stage pass that produces trace inputs; SCNet's FFT stages stay on CPU there too.
    device = torch.device("cpu") if fam.CPU_STAGE_PASS else a.device
    # The reference runs later, on a copy taken now: the stage build and trace pass leave state behind in some
    # models (SCNet's forward after them moves by 122 dB SDR).
    # (Stem Fission's weights are mapped from their files: a second build shares them, a copy would take 4 GB.)
    ref_model = stem_fission.build_model(info) if from_stem_fission else copy.deepcopy(model)
    with torch.no_grad():
        spec = geo.stft(audio)
        feeds = {"spec": spec, "mix": audio} if geo.wave_input else {"spec": spec}
        stages = fam.build_stages(info, model, audio, spec)
        tmp_dir = partial_dir(out_dir)
        t0 = time.perf_counter()
        with export_rewrites(), fam.rewrites():
            trace_args, shapes = trace_pass(stages, feeds, device)
            for st, args in zip(stages, trace_args):
                if st.repeats:
                    continue
                export_stage(tmp_dir, st.module, args, st.file, st.inputs, st.outputs, st.rows)
            variants = fam.variants(tmp_dir, stages, trace_args, shapes)
        t_export = round(time.perf_counter() - t0, 1)

    def reference(untouched):
        """The torch forward of the untouched model on CPU (export rewrites undone by now)."""
        with torch.no_grad():
            t0 = time.perf_counter()
            ref = untouched(audio)
            if ref.ndim == 3:  # roformer, num_stems == 1: (B, S, L)
                ref = ref.unsqueeze(1)
            return ref.numpy(), time.perf_counter() - t0

    # The reference (CPU torch, tens of seconds on the large models) runs while this thread folds and measures
    # graphs (mostly single-threaded ORT and protobuf work); verification waits for it.
    reference_pool = ThreadPoolExecutor(1)
    reference_job = reference_pool.submit(reference, ref_model)
    plans = variants.plans
    log(f"{info.name}: exported in {t_export} s; measuring stage memory")
    coarse = [st for _, _, chain in plans for st in chain if st not in stages]
    check_single_file(tmp_dir, [f for st in [*stages, *coarse] for f in (st.file, st.webgpu_file, st.directml_file) if f])
    measure = Measured(tmp_dir)
    with phases("stageMemory"):
        measure.stages(stages, shapes)
    with phases("composeWhole"):
        whole_rows = fam.compose_whole(tmp_dir, stages, shapes, variants.whole) if variants.whole is not None else None
    for st in coarse:
        with phases("fold"):
            fold_graph(os.path.join(tmp_dir, st.file))
        with phases("coarseMemory"):
            st.memory = measure(st.file, ("layer", len(st.inputs), len(st.outputs)) if st.file.startswith("layer") else st.file, False)

    log(f"{info.name}: stage memory measured; ORT CPU verification")
    with phases("referenceWait"):
        ref, t_torch = reference_job.result()
    reference_pool.shutdown()
    del ref_model

    def verify(chain, keep=None):
        """ORT CPU run of a stage chain, iSTFT, SDR against torch; the kept tensors (`run_chain`) as second value."""
        with phases("ortChain"):
            outs, kept, t_ort = run_chain(tmp_dir, chain, {n: v.numpy() for n, v in feeds.items()}, a.threads, keep)
        got = outs["spec_out"]
        want = [len(info.stems) * 2, geo.chunk] if geo.subband else [1, len(info.stems), 2, spec.shape[2], geo.dim_t, 2]
        if list(got.shape) != want:
            raise RuntimeError(f"unexpected spec_out shape {got.shape}")
        est = geo.istft(torch.from_numpy(got)).numpy()
        if wave_out:
            if list(outs["wave_out"].shape) != [1, len(info.stems), 2, geo.chunk]:
                raise RuntimeError(f"unexpected wave_out shape {outs['wave_out'].shape}")
            est = outs["wave_out"] + est  # HTDemucs.forward: x = xt + x
        if est.shape != ref.shape:
            raise RuntimeError(f"iSTFT of the graph output {est.shape} != torch forward {ref.shape}")
        return {"cpuSdrDb": round(sdr_db(ref, est), 2), "maxAbsDiff": float(np.abs(ref - est).max()),
                "ortChunkSeconds": round(t_ort, 2)}, kept

    def graph_check(file, feeds, expect, optimize=True, rows=None):
        """SDR of one graph's ORT CPU output against the staged chain's tensor."""
        sess = cpu_session(os.path.join(tmp_dir, file), a.threads, optimize, rows)
        (got,) = sess.run([next(iter(expect))], feeds)
        return sdr_db(next(iter(expect.values())), got)

    # The variant graphs are checked against the staged chain's tensors, which the main check ties to torch:
    # R9 time stages (bands independent) on VARIANT_ROWS bands each, the last composed WebGPU layer whole
    # (every layer graph is the same composition; the last one also reads the v2 value residuals), every R7
    # stage whole. Each check feeds all of a graph's inputs and compares its first output. An end-to-end ORT CPU
    # run per variant took ~1 min each; `--verify-plans` still runs those for every coarse plan.
    # A DirectML variant is checked on the first VARIANT_ROWS rows along its stage's own row axis (time stages: bands
    # on axis 0; freq stages: frames, e.g. axis 1); a tensor two such stages cut on different axes keeps both cuts
    # (whole, DeFormer-M's 14 slot tensors would take 15 GB).
    axes = {}
    for st in stages:
        if st.directml_file:
            for n in [*st.inputs, st.outputs[0]]:
                axes.setdefault(n, set()).add(st.rows[1][n])
    keep = {n: [(axis, VARIANT_ROWS) for axis in sorted(a)] for n, a in axes.items()}
    for st in stages:
        if st.webgpu_file:
            keep.update(dict.fromkeys([*st.inputs, st.outputs[0]]))
    layer = next((st for _, _, chain in plans for st in reversed(chain) if st not in stages and st.file.startswith("layer")), None)
    if layer is not None:
        keep.update(dict.fromkeys([*layer.inputs, layer.outputs[0]]))
    main_check, kept = verify(stages, keep=keep)
    sdr = main_check["cpuSdrDb"]
    result = {"model": info.name, "out": out_dir, "modelType": info.model_type, "stageDevice": device.type,
              "chunk": geo.chunk, "dimT": geo.dim_t, "stages": len(stages), **main_check,
              "onnxBytes": sum(os.path.getsize(os.path.join(tmp_dir, f)) for f in {st.file for st in stages}),
              "torchChunkSeconds": round(t_torch, 2), "exportSeconds": t_export}
    if whole_rows:
        result["wholeChunkRows"] = whole_rows
        result["wholeLiveBytes"] = {"estimate": chain_live(stages, shapes, *whole_rows), "measured": variants.whole.memory["fixed"]}
    checks = {"main": sdr}
    log(f"{info.name}: staged chain {sdr} dB; checking variant graphs")
    t0 = time.perf_counter()
    def head(st, n):
        """The first VARIANT_ROWS rows of kept tensor `n` along stage `st`'s row axis (kept whole or already cut)."""
        axis = st.rows[1][n]
        return np.ascontiguousarray(kept[n].take(range(VARIANT_ROWS), axis=axis)) if n in kept else kept[n, axis]

    dml = [graph_check(st.directml_file, {n: head(st, n) for n in st.inputs}, {st.outputs[0]: head(st, st.outputs[0])})
           for st in stages if st.directml_file and not st.repeats]
    if dml:
        checks["directmlStages"] = result["directmlStagesSdrDb"] = round(min(dml), 2)
    # R7 graphs unoptimized (the VR v5.1 precedent; ORT's passes on unrolled graphs run single-threaded) and with
    # the row axis pinned (see cpu_session).
    gpu = [graph_check(st.webgpu_file, {n: kept[n] for n in st.inputs}, {st.outputs[0]: kept[st.outputs[0]]},
                       optimize=False, rows=st.rows[0] if st.rows else None)
           for st in stages if st.webgpu_file]
    if gpu:
        checks["webgpuStages"] = result["webgpuStagesSdrDb"] = round(min(gpu), 2)
    if layer is not None:
        checks["webgpuLayer"] = result["webgpuLayerSdrDb"] = round(graph_check(
            layer.file, {n: kept[n] for n in layer.inputs}, {layer.outputs[0]: kept[layer.outputs[0]]}), 2)
    result["variantCheckSeconds"] = round(time.perf_counter() - t0, 1)
    del kept
    for backends, _, chain in plans:
        if a.verify_plans or fam.VERIFY_PLANS:
            key = f"{backends[0]}Plan"
            result[key] = verify(chain)[0]
            checks[key] = result[key]["cpuSdrDb"]
    check_sdr(checks, result, tmp_dir)

    manifest = {
        "format": 0,  # set below (mdxc_format)
        "modelType": info.model_type,
        "source": {"file": info.name, "hash": info.hash, "config": info.config_name},
        "uvrData": info.data,
        **({"msst": {"modelType": info.model_type, "config": info.msst_config}} if from_msst else {}),
        "input": "spec",
        "output": "spec_out",
        **({"waveInput": "mix", "waveOutput": "wave_out", "chunking": "demucs"} if wave_out else {}),
        **({"chunking": "deformer"} if from_deformer else {}),
        **({"waveInput": "mix", "chunking": stem_fission.chunk_mode(info)} if from_stem_fission else {}),
        "stages": [stage_entry(tmp_dir, st) for st in stages],
        "plans": plan_entries(tmp_dir, plans, variants.pool_factor),
        **({"stagesPoolFactor": variants.stages_pool_factor} if variants.stages_pool_factor else {}),
        "sampleRate": rate,
        "chunk": geo.chunk,
        "padRight": geo.pad_right,
        "dimT": geo.dim_t,
        "stft": geo.manifest_stft(),
        **({"subband": {"factor": geo.subband}} if geo.subband else {}),
        "stems": info.stems,
        "instruments": info.instruments,
        "targetInstrument": info.target,
        **({"normalize": True} if from_msst and msst.normalize(info.cfg) else {}),
        "converter": {"version": CONVERTER_VERSION,
                      "modelSource": (f"MSST@{msst.MSST_COMMIT}" if from_msst
                                      else f"facebookresearch/DeFormer@{deformer.DEFORMER_COMMIT[:10]}" if from_deformer
                                      else f"facebookresearch/stem-fission@{stem_fission.STEM_FISSION_COMMIT[:10]}"
                                      if from_stem_fission
                                      else mdxc_uvr.MODEL_SOURCE[info.model_type])},
        "verify": {"cpuSdrDb": sdr, "chunkSeconds": round(geo.chunk / rate, 3),
                   **{f"{k}CpuSdrDb": v for k, v in checks.items() if k != "main"}},
    }
    manifest["format"] = mdxc_format(manifest)
    with phases("publish"):
        publish(tmp_dir, out_dir, manifest)
    result["phaseSeconds"] = phases
    result["totalSeconds"] = round(time.perf_counter() - t_start, 1)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_common_args(p, "checkpoint file names (with or without .ckpt)", "list MDX-C checkpoints and whether they convert")
    p.add_argument("--dim-t", type=int, default=None, help="UVR segment size (default: UVR 'Default' segment)")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None,
                   help="torch device of the stage pass that feeds the exports (default: cuda when available); "
                        "the reference forward always runs on CPU")
    p.add_argument("--msst", action="store_true",
                   help="convert the MSST checkpoints of tools/hf/models.json (entries with an `msst` block; downloaded "
                        "into .references/msst-weights) instead of the UVR install's")
    p.add_argument("--deformer", action="store_true",
                   help="convert Meta's DeFormer checkpoints of tools/hf/models.json (entries with a `deformer` block; "
                        "weights downloaded into .references/deformer-weights)")
    p.add_argument("--stem-fission", action="store_true",
                   help="convert Meta's Stem Fission models of tools/hf/models.json (entries with a `stemFission` block; "
                        "weights downloaded into .references/stem-fission-weights)")
    p.add_argument("--verify-plans", action="store_true",
                   help="also run every coarse plan (whole DirectML graph, WebGPU layers) end to end on ORT CPU "
                        "(minutes; the whole graph needs ~10 GB of RAM)")
    a = p.parse_args()
    guard.start_ram_watchdog()
    a.out = a.out or default_models_dir()
    if a.msst:
        # UVR's resampler loads a non-44.1 kHz --verify-audio; the MSST models themselves need no UVR install
        uvr = a.uvr_dir or os.environ.get("SABITORI_UVR_DIR")
        models = msst.scan(a.model, ported)
    elif a.deformer:
        uvr = a.uvr_dir or os.environ.get("SABITORI_UVR_DIR")
        models = deformer.scan(a.model)
    elif a.stem_fission:
        uvr = a.uvr_dir or os.environ.get("SABITORI_UVR_DIR")
        models = stem_fission.scan(a.model)
    else:
        uvr = uvr_mod.uvr_dir(a.uvr_dir)
        models = select_models(mdxc_uvr.scan(uvr), a.model, mdxc_uvr.mdx_models_dir(uvr))

    if a.list:
        for m in models:
            status = f"supported ({m.model_type})" if m.supported else f"unsupported: {m.reason}"
            print(f"{m.name}  [{m.hash}]  {m.config_name or '-'}  {status}")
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
