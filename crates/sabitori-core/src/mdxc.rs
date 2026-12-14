//! UVR's MDX-C chunking (`SeperateMDXC.demix`, the ZFTurbo
//! Music-Source-Separation-Training loop) for Roformer, SCNet and Bandit
//! models: waveform chunks of `C` samples every `C / N`, linear fades over
//! `C / 10`, normalised by the summed window. Behaviour follows the installed
//! UVR build (decompiled), which runs these models one chunk at a time.
//!
//! Window per chunk, as batch-1 UVR picks it: the chunk at 0 has no fade-in;
//! the chunk whose next start reaches the end has no fade-out (unless it is
//! also the first); the rest fade both ways. The runtime may batch chunks
//! freely: the result does not change.

use std::{
    path::{Path, PathBuf},
    sync::mpsc::{channel, sync_channel},
    thread,
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use ort::session::{RunOptions, Session};
use serde::{Deserialize, Serialize};
use yojin::{
    guard::MemoryGuard,
    plan::DoesNotFit,
    runtime::{Backend, Runtime, SessionConfig},
};

use crate::{
    audio::{MODEL_RATE, Stereo},
    separate::profile,
    stages::{self, Candidate, Part, Runner, Stage, StageMemory, StageRows, Tensors},
    stft::{Edges, Pad, Stft, StftWork, Window},
};

/// File the converters (`tools/convert*.py`) write next to each exported graph.
pub const MANIFEST: &str = "manifest.json";

/// UVR's default "Overlap" for MDX23C/Roformer models.
pub const DEFAULT_OVERLAP: usize = 2;

/// [`Manifest::format`]s this build reads; older exports list as stale. Format 4
/// marks an export that needs fields format-3 readers (0.1.1) would ignore and
/// then run wrong: the `msst` block, [`ManifestStage::directml_unfused`] (the GPU
/// hangs without it) and the STFT's `center`, `padLeft`, `dropNyquist` and
/// `hannInterior` window (wrong audio). Exports that need none stay format 3.
pub const FORMATS: std::ops::RangeInclusive<u32> = 3..=4;

/// `dir`'s `manifest.json` as JSON, once its `format` (and `family`, when given) match: an export of
/// another family or an older format fails here with a message naming what to re-run.
pub(crate) fn manifest_json(
    dir: &Path,
    family: Option<&str>,
    formats: std::ops::RangeInclusive<u32>,
    redo: &str,
) -> Result<(PathBuf, serde_json::Value)> {
    let path = dir.join(MANIFEST);
    let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    if let Some(family) = family {
        let have = v.get("family").and_then(serde_json::Value::as_str);
        ensure!(have == Some(family), "{}: not a {family} export (family {have:?})", path.display());
    }
    let have = v.get("format").and_then(serde_json::Value::as_u64);
    ensure!(
        have.is_some_and(|f| formats.contains(&(f as u32))),
        "{}: manifest format {have:?} (this build reads {formats:?}); {redo}",
        path.display()
    );
    Ok((path, v))
}

/// A converted MDX-C or Apollo model (`manifest.json`, format [`FORMAT`]).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub format: u32,
    pub model_type: String,
    pub source: ManifestSource,
    /// UVR's model data entry of the source checkpoint, verbatim (`{}` when UVR has none).
    pub uvr_data: serde_json::Map<String, serde_json::Value>,
    /// The spectrogram the first stage reads, `[1, 2, F, T, 2]`.
    pub input: String,
    /// The stems' spectrograms the last stage writes, `[1, N, 2, F, T, 2]`.
    pub output: String,
    /// Graphs run in order, each its own session run (a GPU sync point:
    /// buffers a stage frees are reclaimed before the next allocates).
    pub stages: Vec<ManifestStage>,
    /// Coarser stage lists for some backends (export rewrite R10), tried in
    /// order before `stages`: fewer tensors pass through the host, at a
    /// higher memory bound.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plans: Vec<ManifestPlan>,
    pub sample_rate: u32,
    pub chunk: usize,
    pub pad_right: usize,
    pub dim_t: usize,
    pub stft: ManifestStft,
    /// Graph output order.
    pub stems: Vec<String>,
    pub instruments: Vec<String>,
    pub target_instrument: Option<String>,
}

/// One of [`Manifest::plans`].
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestPlan {
    /// Backends that use it.
    pub backends: Vec<Backend>,
    /// `false`: DirectML runs its graphs node by node. Fused into one
    /// compiled operator the whole-model graph keeps every temporary alive
    /// (BS-Roformer: over 7.6 GB; unfused 3.7 GB).
    pub dml_graph_fusion: bool,
    /// Measured pool factor for this plan's DirectML/CPU sessions when the
    /// backend default ([`stages::pool_factor`]) is too low: Bandit's 16 composed
    /// GRUs hold 4.6x their peak-live memory, its 192 mask heads 6.7x
    /// (default 3x).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pool_factor: Option<u64>,
    pub stages: Vec<ManifestStage>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestSource {
    pub file: String,
    pub hash: String,
    pub config: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestStage {
    pub onnx: String,
    /// Graph for the WebGPU backend when it differs from `onnx` (SCNet: LSTMs
    /// unrolled, export rewrite R7, because the WebGPU EP's LSTM kernel crashes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onnx_webgpu: Option<String>,
    /// Graph for the DirectML backend when it differs from `onnx` (Roformer time
    /// transformers: attention scores transposed, export rewrite R9, because
    /// DirectML's softmax is slow along the last axis). Same tensors, so
    /// `memory` and `weights` apply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onnx_directml: Option<String>,
    /// `true`: DirectML runs this stage's graph with graph fusion off, in any
    /// plan. Fused, the frequency transformers of PolarFormer and BS-Mamba2
    /// (row axis 1, ending in a Transpose back to it) hang the GPU (device
    /// removed, DXGI_ERROR_DEVICE_HUNG); unfused they run in milliseconds.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub directml_unfused: bool,
    /// Tensor names: the manifest `input` or an earlier stage's output.
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// The stage is row-independent along `axis` of every input and output;
    /// its graph leaves that axis free (dimension `rows`), and it runs in slices.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<StageRows>,
    /// Upper bound on one run's activation memory (every tensor alive at once).
    pub memory: StageMemory,
    /// Weight bytes (the graph file's size).
    pub weights: u64,
    /// `memory` and `weights` of `onnx_webgpu`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webgpu_memory: Option<StageMemory>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webgpu_weights: Option<u64>,
}

impl ManifestStage {
    /// Graph, activation bound and weight bytes this stage uses on `backend`.
    pub(crate) fn for_backend(&self, backend: Backend) -> (&str, StageMemory, u64) {
        match (backend, &self.onnx_webgpu, &self.onnx_directml) {
            (Backend::Webgpu, Some(g), _) => (g, self.webgpu_memory.unwrap_or(self.memory), self.webgpu_weights.unwrap_or(self.weights)),
            (Backend::Directml, _, Some(g)) => (g, self.memory, self.weights),
            _ => (&self.onnx, self.memory, self.weights),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestStft {
    pub n_fft: usize,
    pub hop: usize,
    /// `"hann"` (periodic), `"rect"` or `"hannInterior"` (MATLAB's
    /// `hanning(n)`: `0.5 * (1 - cos(2π (k + 1) / (n + 1)))`, SC-Former).
    pub window: String,
    /// Forward scaled down, inverse scaled up by the [`normalization`](Self::normalization) factor.
    pub normalized: bool,
    /// Edge padding of the centred frames: `"reflect"` (`torch.stft`'s
    /// default; also when absent) or `"constant"` (zeros: Bandit v1's
    /// torchaudio `Spectrogram(pad_mode="constant")`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_mode: Option<String>,
    /// The `normalized` factor: `"frameLength"` (`torch.stft`:
    /// `sqrt(n_fft)`; also when absent) or `"window"` (torchaudio's
    /// `normalized=True`: `sqrt(sum w^2)`, Bandit).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalization: Option<String>,
    /// `false`: `torch.stft(center=False)` frames after [`pad_left`](Self::pad_left)
    /// zeros (`padMode` absent or `"constant"`); the iSTFT crops from there.
    /// Absent: `true` (centred frames).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center: Option<bool>,
    /// Zeros before the chunk with `center: false` (SC-Former: `nFft - hop`).
    /// Absent: 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_left: Option<usize>,
    /// `true`: the graph's spectrogram has `nFft / 2` bins, the Nyquist bin
    /// dropped (the iSTFT reads it as zero). Absent: `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drop_nyquist: Option<bool>,
}

impl ManifestStft {
    /// The STFT these fields describe and the factor the forward divides by
    /// (and the inverse multiplies by).
    fn transform(&self) -> Result<(Stft, f32)> {
        let window = match self.window.as_str() {
            "hann" => Window::Hann,
            "rect" => Window::Rect,
            "hannInterior" => Window::HannInterior,
            w => bail!("unknown STFT window {w:?}"),
        };
        let edges = if self.center.unwrap_or(true) {
            ensure!(self.pad_left.is_none(), "STFT padLeft needs center: false");
            Edges::Centered(match self.pad_mode.as_deref() {
                None | Some("reflect") => Pad::Reflect,
                Some("constant") => Pad::Zeros,
                Some(p) => bail!("unknown STFT pad mode {p:?}"),
            })
        } else {
            ensure!(
                matches!(self.pad_mode.as_deref(), None | Some("constant")),
                "uncentred STFT frames pad with zeros, not {:?}",
                self.pad_mode
            );
            Edges::Explicit { left: self.pad_left.unwrap_or(0) }
        };
        let stft = Stft::with_layout(self.n_fft, self.hop, edges, window, !self.drop_nyquist.unwrap_or(false));
        let norm = match (self.normalized, self.normalization.as_deref()) {
            (false, _) => 1.0,
            (true, None | Some("frameLength")) => (self.n_fft as f32).sqrt(),
            (true, Some("window")) => stft.window_norm(),
            (true, Some(n)) => bail!("unknown STFT normalization {n:?}"),
        };
        Ok((stft, norm))
    }
}

impl Manifest {
    pub fn read(dir: &Path) -> Result<Self> {
        let (path, v) = manifest_json(dir, None, FORMATS, "re-export it (tools/convert.py, tools/convert_apollo.py) or download it again")?;
        let m: Manifest = serde_json::from_value(v).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(m.sample_rate == MODEL_RATE, "{}: sample rate {} (expected {MODEL_RATE})", path.display(), m.sample_rate);
        ensure!(!m.stems.is_empty(), "{}: no stems", path.display());
        for (what, stages) in std::iter::once(("stage", &m.stages)).chain(m.plans.iter().map(|p| ("plan stage", &p.stages))) {
            let mut known = vec![m.input.as_str()];
            for (i, s) in stages.iter().enumerate() {
                for name in &s.inputs {
                    ensure!(known.contains(&name.as_str()), "{}: {what} {i} reads {name:?} before any stage writes it", path.display());
                }
                known.extend(s.outputs.iter().map(String::as_str));
            }
            ensure!(
                stages.last().is_some_and(|s| s.outputs.contains(&m.output)),
                "{}: the last {what} does not write {:?}",
                path.display(),
                m.output
            );
        }
        Ok(m)
    }
}

/// How a model runs within a memory budget: the first of the manifest's
/// coarse plans that fits, else the stages, with slice heights chosen so the
/// bound from the manifest's per-stage memory fits.
#[derive(Debug, Clone)]
pub struct Plan {
    /// Index into [`Manifest::plans`]; `None`: [`Manifest::stages`].
    pub coarse: Option<usize>,
    /// Slice height per stage; `None` for stages that run whole.
    pub rows: Vec<Option<usize>>,
    /// The model's memory bound with these slices, bytes.
    pub estimate: u64,
}

impl Plan {
    /// The fastest plan whose bound fits `budget` bytes on `backend`
    /// ([`stages::fit`] over the backend's coarse plans, then the stages).
    pub fn fit(m: &Manifest, backend: Backend, budget: u64) -> Result<Self> {
        let coarse: Vec<usize> = m.plans.iter().enumerate().filter(|(_, p)| p.backends.contains(&backend)).map(|(k, _)| k).collect();
        let mut candidates: Vec<Candidate> = coarse
            .iter()
            .map(|&k| {
                let p = &m.plans[k];
                Candidate {
                    parts: parts(&p.stages, backend),
                    dml_fused: p.dml_graph_fusion && fused(&p.stages),
                    pool_factor: p.pool_factor,
                    cache_slices: true,
                }
            })
            .collect();
        candidates.push(Candidate { parts: parts(&m.stages, backend), dml_fused: fused(&m.stages), pool_factor: None, cache_slices: true });
        let fit = stages::fit(&candidates, backend, budget)?;
        Ok(Self { coarse: coarse.get(fit.candidate).copied(), rows: fit.rows, estimate: fit.estimate })
    }

    /// The stage list this plan runs and whether DirectML fuses its graphs.
    pub(crate) fn stages<'m>(&self, m: &'m Manifest) -> (&'m [ManifestStage], bool) {
        match self.coarse {
            Some(k) => (&m.plans[k].stages, m.plans[k].dml_graph_fusion),
            None => (&m.stages, true),
        }
    }
}

/// No stage of `stages` runs unfused on DirectML (an unfused one sets the
/// planner's unfused pool factor for its plan).
fn fused(stages: &[ManifestStage]) -> bool {
    !stages.iter().any(|s| s.directml_unfused)
}

/// The planner's view of `stages` on `backend`.
fn parts(stages: &[ManifestStage], backend: Backend) -> Vec<Part<'_>> {
    stages
        .iter()
        .map(|s| {
            let (_, memory, weights) = s.for_backend(backend);
            Part { graph: &s.onnx, rows: s.rows.as_ref().map(|r| r.size), memory, weights }
        })
        .collect()
}

/// An MDX-C model (Roformer, SCNet, Bandit) exported by the converter: its
/// stages map one chunk's STFT to the separated stems' spectrograms; STFT,
/// iSTFT and chunking run here.
pub struct MdxcModel {
    /// The sessions of the graphs the plan runs: one of [`Manifest::plans`] or [`Manifest::stages`].
    runner: Runner,
    pub plan: Plan,
    pub manifest: Manifest,
    pub dir: PathBuf,
    stft: Stft,
    /// What the forward STFT divides by and the iSTFT multiplies by.
    norm: f32,
    /// Time the last [`demix`](Self::demix) spent inside the model, seconds.
    pub inference_seconds: f64,
}

impl MdxcModel {
    /// Plans slice heights for `budget` bytes ([`Plan::fit`]), then loads every
    /// stage ([`Runner::load`]); `guard` is checked after each one, so a load
    /// that trips it stops before the next stage allocates.
    pub fn load(rt: &Runtime, dir: &Path, cfg: &SessionConfig, guard: &MemoryGuard, budget: u64) -> Result<Self> {
        let manifest = Manifest::read(dir)?;
        let plan = Plan::fit(&manifest, cfg.backend, budget).with_context(|| DoesNotFit(dir.to_owned()))?;
        let (stft, norm) = manifest.stft.transform().with_context(|| dir.display().to_string())?;
        let frames = stft.frames(manifest.chunk + manifest.pad_right);
        ensure!(frames == manifest.dim_t, "{}: chunk gives {frames} frames, graph takes {}", dir.display(), manifest.dim_t);
        // The iSTFT's `length` (the chunk) may reach half a frame past the last frame centre (Bandit: 264600 > 512 * 516).
        ensure!(
            manifest.chunk <= stft.inverse_len_max(frames),
            "{}: chunk {} is longer than its {frames} frames cover",
            dir.display(),
            manifest.chunk
        );
        let (bins, t, n) = (stft.bins() as i64, manifest.dim_t as i64, manifest.stems.len() as i64);
        let shape_of = |outlets: &[ort::value::Outlet], name: &str| -> Result<Vec<i64>> {
            let o = outlets.iter().find(|o| o.name() == name).with_context(|| format!("graph has no tensor {name:?}"))?;
            Ok(o.dtype().tensor_shape().context("not a tensor")?.iter().copied().collect())
        };
        let (stages, plan_fusion) = plan.stages(&manifest);
        let mut stage_cfg = cfg.clone();
        stage_cfg.dml_graph_fusion = cfg.dml_graph_fusion && plan_fusion;
        let stages = stages
            .iter()
            .zip(&plan.rows)
            .map(|(s, rows)| Stage {
                graph: s.for_backend(cfg.backend).0.to_owned(),
                name: s.onnx.clone(),
                inputs: s.inputs.clone(),
                outputs: s.outputs.clone(),
                slices: s.rows.clone().zip(*rows),
                // Static slice height: GPU EPs get fixed shapes.
                dims: rows.iter().map(|&r| ("rows".to_owned(), r as i64)).collect(),
                dml_graph_fusion: !s.directml_unfused,
            })
            .collect();
        // The spectrogram in and the stems out, with a sliced stage's row axis
        // at its planned height.
        let check = |stage: &Stage, session: &Session| -> Result<()> {
            let graph = &stage.graph;
            let expect = |name: &str, mut shape: Vec<i64>| -> Vec<i64> {
                if let Some((sr, r)) = &stage.slices
                    && let Some(&axis) = sr.axes.get(name)
                {
                    shape[axis] = *r as i64;
                }
                shape
            };
            if stage.inputs.contains(&manifest.input) {
                let input = shape_of(session.inputs(), &manifest.input)?;
                let want = expect(&manifest.input, vec![1, 2, bins, t, 2]);
                ensure!(input == want, "{graph}: input shape {input:?}, expected {want:?}");
            }
            if stage.outputs.contains(&manifest.output) {
                let output = shape_of(session.outputs(), &manifest.output)?;
                let want = expect(&manifest.output, vec![1, n, 2, bins, t, 2]);
                ensure!(output == want, "{graph}: output shape {output:?}, expected {want:?}");
            }
            Ok(())
        };
        let runner = Runner::load(rt, dir, &stage_cfg, guard, "MDX-C", stages, &[manifest.output.as_str()], check)?;
        Ok(Self { runner, plan, manifest, dir: dir.to_owned(), stft, norm, inference_seconds: 0.0 })
    }

    fn chunking(&self, overlap: usize) -> Chunking {
        Chunking { chunk: self.manifest.chunk, overlap, batch: 1 }
    }

    /// Model runs (progress steps) [`demix`](Self::demix) makes for `len` samples.
    pub fn runs(&self, len: usize, overlap: usize) -> usize {
        chunk_starts(len, self.chunking(overlap)).len()
    }

    /// Session runs one chunk takes with the planned slices (more = less
    /// memory, more overhead).
    pub fn runs_per_chunk(&self) -> usize {
        self.runner.runs()
    }

    /// One model run as a closure: `x` is `[n = 1, 2, chunk]`, `out` gets
    /// `[n, stems, 2, chunk]` in [`Manifest::stems`] order (STFT, every
    /// stage, iSTFT with `length = chunk`), all on the caller's thread. The
    /// closure owns its STFT and tensor buffers across calls; time inside the
    /// stages adds to `inference`. Every model run uses `run` (the job's
    /// [`MemoryGuard`] options).
    pub fn chunk_model<'a>(
        &'a mut self,
        run: &'a RunOptions,
        inference: &'a mut f64,
    ) -> impl FnMut(&[f32], usize, &mut [f32]) -> Result<()> + 'a {
        let Self { runner, manifest: m, stft, norm, .. } = self;
        let t = Transform::new(stft, *norm, m);
        let spec_dims = t.spec_dims();
        let mut w = t.work();
        let mut spec = Vec::new();
        let mut tensors = Tensors::default();
        move |x, n, out| {
            ensure!(n == 1, "MDX-C graphs take one chunk per run, got {n}");
            t.forward(x, n, &mut w, &mut spec);
            let started = Instant::now();
            runner.run(&[(m.input.as_str(), &spec_dims, &spec)], &mut tensors, run)?;
            let y = tensors.get(&m.output).context("MDX-C output missing")?;
            *inference += started.elapsed().as_secs_f64();
            t.inverse(y, n, &mut w, out);
            Ok(())
        }
    }

    /// The graph's stems for `mix`, in [`Manifest::stems`] order. The STFT of
    /// the next chunk and the iSTFT and overlap-add of the last one run on
    /// their own threads while this one runs the stages ([`demix`]). Every
    /// model run uses `run` (the job's [`MemoryGuard`] options); `progress`
    /// is called after each.
    pub fn demix(
        &mut self,
        mix: &Stereo,
        overlap: usize,
        run: &RunOptions,
        progress: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<(String, Stereo)>> {
        let chunking = self.chunking(overlap);
        let stems = self.manifest.stems.clone();
        let mut inference = 0.0;
        let result = {
            let Self { runner, manifest: m, stft, norm, .. } = self;
            let t = Transform::new(stft, *norm, m);
            let spec_dims = t.spec_dims();
            let mut tensors = Tensors::default();
            demix(mix, chunking, stems.len(), &t, &mut |spec, n, back| {
                ensure!(n == 1, "MDX-C graphs take one chunk per run, got {n}");
                for buf in back.drain(..) {
                    tensors.give(buf);
                }
                let started = Instant::now();
                runner.run(&[(m.input.as_str(), &spec_dims, spec)], &mut tensors, run)?;
                let y = tensors.take(&m.output).context("MDX-C output missing")?;
                inference += started.elapsed().as_secs_f64();
                progress()?;
                Ok(y)
            })
        };
        self.inference_seconds = inference;
        Ok(stems.into_iter().zip(result?).collect())
    }
}

/// One chunk's STFT into the graph's spectrogram layout `[2, bins, frames,
/// re/im]` (divided by `norm`) and the stems' iSTFT back (`length = chunk`).
struct Transform<'a> {
    stft: &'a Stft,
    norm: f32,
    bins: usize,
    frames: usize,
    chunk: usize,
    /// Zeros after the chunk before the STFT (SCNet).
    pad_right: usize,
    stems: usize,
}

/// One thread's buffers for a [`Transform`].
struct TransformWork {
    stft: StftWork,
    seg: Vec<f32>,
    wave: Vec<f32>,
}

impl<'a> Transform<'a> {
    fn new(stft: &'a Stft, norm: f32, m: &Manifest) -> Self {
        Self { stft, norm, bins: stft.bins(), frames: m.dim_t, chunk: m.chunk, pad_right: m.pad_right, stems: m.stems.len() }
    }

    fn spec_dims(&self) -> [i64; 5] {
        [1, 2, self.bins as i64, self.frames as i64, 2]
    }
}

impl ChunkPass for Transform<'_> {
    type Work = TransformWork;

    fn work(&self) -> TransformWork {
        TransformWork { stft: self.stft.work(), seg: vec![0.0; self.chunk + self.pad_right], wave: vec![0.0; self.chunk] }
    }

    fn forward(&self, x: &[f32], n: usize, w: &mut TransformWork, spec: &mut Vec<f32>) {
        let _span = profile::span("mdxc.stft");
        let (bins, frames, chunk, norm) = (self.bins, self.frames, self.chunk, self.norm);
        let len = 2 * bins * frames * 2;
        // Every element is written below; no need to clear what the buffer held.
        spec.resize(n * len, 0.0);
        for (k, spec) in spec.chunks_exact_mut(len).enumerate() {
            for c in 0..2 {
                w.seg[..chunk].copy_from_slice(&x[(k * 2 + c) * chunk..][..chunk]);
                w.seg[chunk..].fill(0.0);
                self.stft.forward(&w.seg, &mut w.stft, |t, b| {
                    for (f, v) in b.iter().enumerate() {
                        let at = ((c * bins + f) * frames + t) * 2;
                        spec[at] = v.re / norm;
                        spec[at + 1] = v.im / norm;
                    }
                });
            }
        }
    }

    fn inverse(&self, y: &[f32], n: usize, w: &mut TransformWork, out: &mut [f32]) {
        let _span = profile::span("mdxc.istft");
        let (bins, frames, chunk, norm, stems) = (self.bins, self.frames, self.chunk, self.norm, self.stems);
        let len = stems * 2 * bins * frames * 2;
        for k in 0..n {
            let y = &y[k * len..][..len];
            for s in 0..stems {
                for c in 0..2 {
                    let base = (s * 2 + c) * bins * frames;
                    // `length = chunk`: SCNet's right padding dropped (`[..., :-p]`); Bandit's chunk runs past the last frame centre;
                    // SC-Former's left padding cropped (`y[..., pad_left:pad_left + length]`).
                    self.stft.inverse(frames, &mut w.stft, &mut w.wave, |t, b| {
                        for (f, v) in b.iter_mut().enumerate() {
                            let at = ((base + f * frames) + t) * 2;
                            v.re = y[at] * norm;
                            v.im = y[at + 1] * norm;
                        }
                    });
                    out[((k * stems + s) * 2 + c) * chunk..][..chunk].copy_from_slice(&w.wave);
                }
            }
        }
    }
}

/// Start of every chunk the demix loop runs (after the border pad).
fn chunk_starts(len: usize, c: Chunking) -> Vec<usize> {
    let step = c.chunk / c.overlap;
    let border = c.chunk - step;
    let padded = if len > 2 * border && border > 0 { len + 2 * border } else { len };
    (0..padded).step_by(step.max(1)).collect()
}

/// Chunk layout of one MDX-C pass.
#[derive(Debug, Clone, Copy)]
pub struct Chunking {
    /// Samples per chunk: `hop_length * (dim_t - 1)`.
    pub chunk: usize,
    /// UVR "Overlap" for MDX23C/Roformer (2–50, default 2): chunks start every `chunk / overlap`.
    pub overlap: usize,
    /// Chunks per model run (runtime batching; never changes the result).
    pub batch: usize,
}

/// `torch.linspace(start, end, steps)` in f32 (symmetric evaluation, as torch does).
fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    if steps == 1 {
        return vec![start];
    }
    let step = (end - start) / (steps - 1) as f32;
    let half = steps / 2;
    (0..steps).map(|i| if i < half { start + step * i as f32 } else { end - step * (steps - 1 - i) as f32 }).collect()
}

/// `nn.functional.pad(x, (left, right), mode='reflect')` for one channel.
fn reflect_pad(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(left + n + right);
    out.extend((1..=left).rev().map(|k| x[k]));
    out.extend_from_slice(x);
    out.extend((1..=right).map(|k| x[n - 1 - k]));
    out
}

/// The model-independent halves of an MDX-C pass, which [`demix`] runs on
/// its own threads around the model.
pub trait ChunkPass: Sync {
    /// One thread's buffers.
    type Work: Send;
    fn work(&self) -> Self::Work;
    /// `n` chunks `x` (`[n, 2, chunk]`) into the model's input.
    fn forward(&self, x: &[f32], n: usize, w: &mut Self::Work, input: &mut Vec<f32>);
    /// The model's output `y` for `n` chunks into `out` (`[n, stems, 2, chunk]`).
    fn inverse(&self, y: &[f32], n: usize, w: &mut Self::Work, out: &mut [f32]);
}

/// `model(input, n, spare)`: the model's output for the input of `n` chunks.
/// `spare` holds output buffers [`demix`] is done with, for reuse.
pub type ChunkRun<'a> = dyn FnMut(&[f32], usize, &mut Vec<Vec<f32>>) -> Result<Vec<f32>> + 'a;

/// Chunk batches in flight between the threads of [`demix`].
const PIPELINE_DEPTH: usize = 2;

/// Separates `mix` into `stems` sources: `model` runs on this thread; the
/// chunking and `pass.forward` of the next batch run on one worker thread and
/// `pass.inverse` plus the overlap-add of the last batch on another, in
/// chunk order, so the result is the same as running them in turn.
pub fn demix<P: ChunkPass>(mix: &Stereo, c: Chunking, stems: usize, pass: &P, model: &mut ChunkRun) -> Result<Vec<Stereo>> {
    ensure!(c.overlap >= 1 && c.batch >= 1 && c.chunk >= 10, "invalid MDX-C chunking {c:?}");
    let chunk = c.chunk;
    let step = chunk / c.overlap;
    let fade = chunk / 10;
    let border = chunk - step;
    let length_init = mix.len();
    let padded = length_init > 2 * border && border > 0;
    let channels: [Vec<f32>; 2] =
        if padded { [reflect_pad(&mix.l, border, border), reflect_pad(&mix.r, border, border)] } else { [mix.l.clone(), mix.r.clone()] };
    let len = channels[0].len();
    let starts: Vec<usize> = (0..len).step_by(step.max(1)).collect();

    let fadein = linspace(0.0, 1.0, fade);
    let fadeout = linspace(1.0, 0.0, fade);
    let mut window_start = vec![1.0f32; chunk];
    let mut window_middle = vec![1.0f32; chunk];
    let mut window_finish = vec![1.0f32; chunk];
    for k in 0..fade {
        window_start[chunk - fade + k] *= fadeout[k];
        window_finish[k] *= fadein[k];
        window_middle[k] *= fadein[k];
        window_middle[chunk - fade + k] *= fadeout[k];
    }

    let (channels, starts) = (&channels, &starts);
    let (in_tx, in_rx) = sync_channel::<(&[usize], Vec<f32>)>(PIPELINE_DEPTH);
    let (out_tx, out_rx) = sync_channel::<(&[usize], Vec<f32>)>(PIPELINE_DEPTH);
    let (free_tx, free_rx) = channel::<Vec<f32>>();
    let (back_tx, back_rx) = channel::<Vec<f32>>();

    let (result, counter) = thread::scope(|s| -> Result<_> {
        // Chunks of `chunk` samples every `step` (short ones reflect- or zero-padded), then `pass.forward`.
        s.spawn(move || {
            let mut w = pass.work();
            let mut batch = Vec::with_capacity(c.batch * 2 * chunk);
            for group in starts.chunks(c.batch) {
                batch.clear();
                for &i in group {
                    let length = (len - i).min(chunk);
                    for ch in channels {
                        let part = &ch[i..i + length];
                        if length == chunk {
                            batch.extend_from_slice(part);
                        } else if length > chunk / 2 {
                            batch.extend(reflect_pad(part, 0, chunk - length));
                        } else {
                            batch.extend_from_slice(part);
                            batch.resize(batch.len() + chunk - length, 0.0);
                        }
                    }
                }
                let mut input = free_rx.try_recv().unwrap_or_default();
                pass.forward(&batch, group.len(), &mut w, &mut input);
                if in_tx.send((group, input)).is_err() {
                    return;
                }
            }
        });

        // `pass.inverse` and the windowed overlap-add.
        let post = s.spawn(move || {
            let mut w = pass.work();
            let mut result = vec![vec![0.0f32; len]; stems * 2];
            let mut counter = vec![0.0f32; len];
            let mut out = Vec::new();
            for (group, y) in out_rx {
                out.clear();
                out.resize(group.len() * stems * 2 * chunk, 0.0);
                pass.inverse(&y, group.len(), &mut w, &mut out);
                let _ = back_tx.send(y);
                let _ola = profile::span("mdxc.ola");
                for (j, &start) in group.iter().enumerate() {
                    let l = (len - start).min(chunk);
                    let window = if start == 0 {
                        &window_start
                    } else if start + step >= len {
                        &window_finish
                    } else {
                        &window_middle
                    };
                    for (sc, dst) in result.iter_mut().enumerate() {
                        let src = &out[(j * stems * 2 + sc) * chunk..][..l];
                        for ((d, s), w) in dst[start..start + l].iter_mut().zip(src).zip(window) {
                            *d += s * w;
                        }
                    }
                    for (d, w) in counter[start..start + l].iter_mut().zip(window) {
                        *d += w;
                    }
                }
            }
            (result, counter)
        });

        // The model runs on this thread (its sessions are not shared).
        let outcome = (move || -> Result<()> {
            let mut spare = Vec::new();
            loop {
                let wait = profile::span("mdxc.wait_in");
                let Ok((group, input)) = in_rx.recv() else { break };
                drop(wait);
                spare.extend(back_rx.try_iter());
                let y = model(&input, group.len(), &mut spare)?;
                let _ = free_tx.send(input);
                let _wait = profile::span("mdxc.wait_out");
                if out_tx.send((group, y)).is_err() {
                    bail!("overlap-add stage stopped");
                }
            }
            Ok(())
        })();
        let done = post.join().expect("overlap-add thread panicked");
        outcome.map(|()| done)
    })?;

    let (from, to) = if padded { (border, len - border) } else { (0, len) };
    let mut sources = Vec::with_capacity(stems);
    for s in 0..stems {
        let [l, r] = [0, 1]
            .map(|ch| result[s * 2 + ch][from..to].iter().zip(&counter[from..to]).map(|(v, n)| v / n.max(1e-10)).collect::<Vec<f32>>());
        sources.push(Stereo { l, r });
    }
    Ok(sources)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Copies chunks through unchanged.
    struct Identity;

    impl ChunkPass for Identity {
        type Work = ();
        fn work(&self) {}
        fn forward(&self, x: &[f32], _: usize, _: &mut (), input: &mut Vec<f32>) {
            input.clear();
            input.extend_from_slice(x);
        }
        fn inverse(&self, y: &[f32], _: usize, _: &mut (), out: &mut [f32]) {
            out.copy_from_slice(y);
        }
    }

    #[test]
    fn identity_model_returns_the_mix() {
        let len = 100_000;
        let mix = Stereo { l: (0..len).map(|i| (i as f32 * 0.01).sin()).collect(), r: (0..len).map(|i| (i as f32 * 0.02).cos()).collect() };
        for batch in [1, 3] {
            let c = Chunking { chunk: 8000, overlap: 4, batch };
            let out = demix(&mix, c, 1, &Identity, &mut |x, _, _| Ok(x.to_vec())).unwrap();
            assert_eq!(out[0].len(), len);
            let err = out[0].l.iter().zip(&mix.l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-5, "batch {batch}: max error {err}");
        }
    }
}
