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
    borrow::Cow,
    path::{Path, PathBuf},
    sync::mpsc::{channel, sync_channel},
    thread,
    time::Instant,
};

use anyhow::{Context, Result, bail, ensure};
use ort::session::{RunOptions, Session};
use realfft::num_complex::Complex32;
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
    subband::{Analytic, AnalyticWork, ManifestSubband},
};

/// File the converters (`tools/convert*.py`) write next to each exported graph.
pub const MANIFEST: &str = "manifest.json";

/// UVR's default "Overlap" for MDX23C/Roformer models.
pub const DEFAULT_OVERLAP: usize = 2;

/// [`Manifest::format`]s this build reads; older exports list as stale. Format 4
/// marks an export that needs fields format-3 readers (0.1.1) would ignore and
/// then run wrong: the `msst` block, [`ManifestStage::directml_unfused`] (the GPU
/// hangs without it), [`ManifestStage::webgpu_pool_factor`] (the WebGPU bound
/// falls short without it), [`Manifest::stages_pool_factor`] (the DirectML
/// bound falls short), [`Manifest::normalize`], [`Manifest::subband`], the
/// Demucs hybrids', DeFormer's and Stem Fission's [`Manifest::chunking`], `waveInput` and `waveOutput`,
/// a repeated stage's [`ManifestStage::graph_inputs`] and `graphOutputs`, and the
/// STFT's `center`, `padLeft`, `dropNyquist`, `layout` and `hannInterior` window
/// (wrong audio). Exports that need none stay format 3.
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
    /// With [`subband`](Self::subband): the STFT the graph runs on each subband.
    pub stft: ManifestStft,
    /// SubRoformer's waveform-subband frontend: the input is each chunk's
    /// analytic signal in polyphase layout and the output the stems' waveforms
    /// (no STFT on the host; `stft` describes the graph's own).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subband: Option<ManifestSubband>,
    /// Graph output order.
    pub stems: Vec<String>,
    pub instruments: Vec<String>,
    pub target_instrument: Option<String>,
    /// MSST `inference.normalize: true`: the model runs on the whole track
    /// normalised by its mono mix's mean and standard deviation, and its
    /// outputs are scaled back ([`MdxcModel::demix`]).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub normalize: bool,
    /// MSST's demix mode (`utils/model_utils.py` `demix`): absent the generic
    /// one, `"demucs"` for its `htdemucs` models; `"deformer"` for DeFormer;
    /// `"stemFission"` and `"stemFissionFlush"` for Stem Fission ([`ChunkMode`]).
    #[serde(default, skip_serializing_if = "ChunkMode::is_generic")]
    pub chunking: ChunkMode,
    /// The chunk's waveform `[1, 2, chunk]`, which the graph also reads: the
    /// Demucs hybrids' time branch (with the STFT `layout` `"demucs"`), Stem
    /// Fission's audio encoder.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wave_input: Option<String>,
    /// Demucs hybrids: the stems' waveforms `[1, N, 2, chunk]` the last stage
    /// also writes, added to the iSTFT of [`output`](Self::output).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wave_output: Option<String>,
    /// A measured DirectML/CPU pool factor for the [`stages`](Self::stages)
    /// candidate (each [`ManifestPlan`] keeps its own `poolFactor`), when the
    /// planner's 3x is too low (Demucs DrumSep: 4.9x measured).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stages_pool_factor: Option<u64>,
}

/// MSST `demix`'s mode switch (`model_type == 'htdemucs'`), and DeFormer's and Stem Fission's own overlap-adds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum ChunkMode {
    /// Chunks every `chunk / overlap` with linear fades over `chunk / 10`,
    /// the track reflect-padded by `chunk - step` on both sides, short chunks
    /// reflect-padded when longer than half a chunk (else zeros).
    #[default]
    Generic,
    /// Chunks every `chunk / overlap` summed with weight 1 (no fades, no
    /// border padding), short chunks zero-padded.
    Demucs,
    /// DeFormer's `Separator`: chunks every `chunk / overlap`, the last one
    /// flush with the end, weighted by a periodic Hann window of at least
    /// 0.01; no border padding, a track under one chunk zero-padded.
    Deformer,
    /// Stem Fission's `StemSeparator` with `extend_edges`: [`Generic`](Self::Generic)
    /// except that chunks holding only the padding after the track are not
    /// run, and that every chunk reaching the end keeps its full weight there
    /// (it matters only to a track too short for the border padding).
    ///
    /// Upstream's audio encoder reads a short last chunk as it is; here it
    /// reads the padded chunk (graphs have one input length). Only the part of
    /// a track in such a chunk differs: under `chunk / overlap` at its end,
    /// none when its length is a multiple of the step, all of a track shorter
    /// than a chunk.
    StemFission,
    /// `StemSeparator` without `extend_edges` (dereverb): the starts of
    /// [`Deformer`](Self::Deformer), linear fades over `chunk / 10` except at
    /// the track's ends; a track under one chunk zero-padded (and read so by
    /// the audio encoder, as in [`StemFission`](Self::StemFission)).
    StemFissionFlush,
}

impl ChunkMode {
    fn is_generic(&self) -> bool {
        *self == Self::Generic
    }

    /// Linear fades over `chunk / 10`.
    fn fades(self) -> bool {
        matches!(self, Self::Generic | Self::StemFission | Self::StemFissionFlush)
    }

    /// The track reflect-padded on both sides, short chunks too.
    fn reflects(self) -> bool {
        matches!(self, Self::Generic | Self::StemFission)
    }

    /// The last chunk is flush with the end of the track.
    fn flush(self) -> bool {
        matches!(self, Self::Deformer | Self::StemFissionFlush)
    }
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
    /// The graph's own names of `inputs`, in order, where the stage runs an
    /// earlier stage's graph again on other tensors (Stem Fission's refinement
    /// passes); absent: `inputs`. One session serves every such stage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_inputs: Option<Vec<String>>,
    /// Likewise of `outputs`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph_outputs: Option<Vec<String>>,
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
    /// A measured WebGPU pool factor for this stage's run, replacing the
    /// planner's 3.5x for it ([`stages::Part::webgpu_pool_factor`]; HTDemucs'
    /// convolution stages hold up to 5.7x their live peak).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub webgpu_pool_factor: Option<u64>,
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
    /// `"demucs"`: demucs `_spec` / `_ispec` (hop `nFft / 4`, centred
    /// reflect frames, no Nyquist): the chunk of `L` samples reflect-padded by
    /// `3 hop / 2` on the left and `3 hop / 2 + hop ceil(L / hop) - L` on the
    /// right, of whose `ceil(L / hop) + 4` frames the graph takes all but the
    /// first and last two; the inverse puts zero frames back there, inverts
    /// all of them (`length` = the padded length) and crops the padding.
    /// Absent: the frames above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layout: Option<String>,
}

/// Manifest STFT `layout` `"demucs"`: demucs' padding around one chunk.
#[derive(Debug, Clone, Copy)]
struct DemucsLayout {
    /// Reflect padding on each side: `hop / 2 * 3`.
    pad: usize,
    /// Extra reflect padding on the right up to a multiple of the hop.
    extra: usize,
    /// Frames the graph sees: `ceil(chunk / hop)`.
    frames: usize,
}

impl DemucsLayout {
    fn new(hop: usize, chunk: usize) -> Self {
        let frames = chunk.div_ceil(hop);
        Self { pad: hop / 2 * 3, extra: frames * hop - chunk, frames }
    }

    /// The padded chunk's length: `hop * frames + 2 * pad`.
    fn padded(self, chunk: usize) -> usize {
        chunk + 2 * self.pad + self.extra
    }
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
        match self.layout.as_deref() {
            None => {}
            Some("demucs") => ensure!(
                self.hop * 4 == self.n_fft
                    && window == Window::Hann
                    && self.center.is_none()
                    && self.pad_left.is_none()
                    && matches!(self.pad_mode.as_deref(), None | Some("reflect"))
                    && self.drop_nyquist == Some(true),
                "STFT layout demucs: hop nFft / 4, Hann window, centred reflect frames, no Nyquist"
            ),
            Some(l) => bail!("unknown STFT layout {l:?}"),
        }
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
        // The mix is resampled to the model's rate before the demix (`separate`).
        ensure!(
            m.sample_rate == MODEL_RATE || m.subband.is_some(),
            "{}: sample rate {} (expected {MODEL_RATE})",
            path.display(),
            m.sample_rate
        );
        ensure!(!m.stems.is_empty(), "{}: no stems", path.display());
        let demucs = m.stft.layout.as_deref() == Some("demucs");
        ensure!(
            demucs == m.wave_output.is_some() && (!demucs || m.wave_input.is_some()),
            "{}: the STFT layout demucs and waveInput/waveOutput come together",
            path.display()
        );
        ensure!(m.wave_input.is_none() || m.subband.is_none(), "{}: waveInput with the subband frontend", path.display());
        for (what, stages) in std::iter::once(("stage", &m.stages)).chain(m.plans.iter().map(|p| ("plan stage", &p.stages))) {
            let mut known: Vec<&str> = std::iter::once(m.input.as_str()).chain(m.wave_input.as_deref()).collect();
            for (i, s) in stages.iter().enumerate() {
                ensure!(
                    s.graph_inputs.as_ref().is_none_or(|g| g.len() == s.inputs.len())
                        && s.graph_outputs.as_ref().is_none_or(|g| g.len() == s.outputs.len()),
                    "{}: {what} {i} names another number of graph tensors",
                    path.display()
                );
                for name in &s.inputs {
                    ensure!(known.contains(&name.as_str()), "{}: {what} {i} reads {name:?} before any stage writes it", path.display());
                }
                known.extend(s.outputs.iter().map(String::as_str));
            }
            for out in std::iter::once(&m.output).chain(&m.wave_output) {
                ensure!(
                    stages.last().is_some_and(|s| s.outputs.contains(out)),
                    "{}: the last {what} does not write {out:?}",
                    path.display()
                );
            }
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
        candidates.push(Candidate {
            parts: parts(&m.stages, backend),
            dml_fused: fused(&m.stages),
            pool_factor: m.stages_pool_factor,
            cache_slices: true,
        });
        let fit = stages::fit(&candidates, backend, budget)?;
        let coarse = coarse.get(fit.candidate).copied();
        // Back from distinct graphs ([`parts`]) to stages.
        let stages = coarse.map_or(&m.stages, |k| &m.plans[k].stages);
        let graphs = distinct(stages);
        let rows = stages.iter().map(|s| fit.rows[graphs.iter().position(|g| same_graph(g, s)).unwrap()]).collect();
        Ok(Self { coarse, rows, estimate: fit.estimate })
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

/// Both stages run one graph the same way: one session serves both ([`Runner::load`]).
fn same_graph(a: &ManifestStage, b: &ManifestStage) -> bool {
    a.onnx == b.onnx && a.directml_unfused == b.directml_unfused
}

/// The first stage running each distinct graph of `stages`.
fn distinct(stages: &[ManifestStage]) -> Vec<&ManifestStage> {
    let mut out: Vec<&ManifestStage> = Vec::with_capacity(stages.len());
    for s in stages {
        if !out.iter().any(|o| same_graph(o, s)) {
            out.push(s);
        }
    }
    out
}

/// The planner's view of `stages` on `backend`: each graph once, however often it runs (its session holds one copy of
/// the weights and one pool).
fn parts(stages: &[ManifestStage], backend: Backend) -> Vec<Part<'_>> {
    distinct(stages)
        .into_iter()
        .map(|s| {
            let (_, memory, weights) = s.for_backend(backend);
            Part { graph: &s.onnx, rows: s.rows.as_ref().map(|r| r.size), memory, weights, webgpu_pool_factor: s.webgpu_pool_factor }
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
    frontend: Frontend,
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
        let frontend = match &manifest.subband {
            Some(sb) => {
                Frontend::Subband(Analytic::new(sb, manifest.chunk, manifest.stems.len()).with_context(|| dir.display().to_string())?)
            }
            None => {
                let (stft, norm) = manifest.stft.transform().with_context(|| dir.display().to_string())?;
                if manifest.wave_output.is_some() {
                    // STFT layout demucs (Manifest::read): the padded chunk's frames but the first and last two.
                    let d = DemucsLayout::new(stft.hop, manifest.chunk);
                    ensure!(
                        d.frames == manifest.dim_t && manifest.pad_right == 0,
                        "{}: demucs chunk {} gives {} frames, graph takes {} (padRight {})",
                        dir.display(),
                        manifest.chunk,
                        d.frames,
                        manifest.dim_t,
                        manifest.pad_right
                    );
                } else {
                    let frames = stft.frames(manifest.chunk + manifest.pad_right);
                    ensure!(frames == manifest.dim_t, "{}: chunk gives {frames} frames, graph takes {}", dir.display(), manifest.dim_t);
                    // The iSTFT's `length` (the chunk) may reach half a frame past the last frame centre (Bandit: 264600 > 512 * 516).
                    ensure!(
                        manifest.chunk <= stft.inverse_len_max(frames),
                        "{}: chunk {} is longer than its {frames} frames cover",
                        dir.display(),
                        manifest.chunk
                    );
                }
                Frontend::Stft { stft, norm }
            }
        };
        let (input_dims, output_dims) = frontend.dims(&manifest);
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
                graph_inputs: s.graph_inputs.clone().unwrap_or_else(|| s.inputs.clone()),
                graph_outputs: s.graph_outputs.clone().unwrap_or_else(|| s.outputs.clone()),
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
            let graph_input = |name: &str| stage.inputs.iter().position(|n| n == name).map(|i| &stage.graph_inputs[i]);
            let graph_output = |name: &str| stage.outputs.iter().position(|n| n == name).map(|i| &stage.graph_outputs[i]);
            if let Some(name) = graph_input(&manifest.input) {
                let input = shape_of(session.inputs(), name)?;
                let want = expect(&manifest.input, input_dims.clone());
                ensure!(input == want, "{graph}: input shape {input:?}, expected {want:?}");
            }
            if let Some(name) = graph_output(&manifest.output) {
                let output = shape_of(session.outputs(), name)?;
                let want = expect(&manifest.output, output_dims.clone());
                ensure!(output == want, "{graph}: output shape {output:?}, expected {want:?}");
            }
            let (chunk, n) = (manifest.chunk as i64, manifest.stems.len() as i64);
            if let Some(name) = manifest.wave_input.as_deref().and_then(graph_input) {
                let input = shape_of(session.inputs(), name)?;
                ensure!(input == [1, 2, chunk], "{graph}: waveform input shape {input:?}, expected [1, 2, {chunk}]");
            }
            if let Some(name) = manifest.wave_output.as_deref().and_then(graph_output) {
                let output = shape_of(session.outputs(), name)?;
                ensure!(output == [1, n, 2, chunk], "{graph}: waveform output shape {output:?}, expected [1, {n}, 2, {chunk}]");
            }
            Ok(())
        };
        let keep: Vec<&str> = std::iter::once(manifest.output.as_str()).chain(manifest.wave_output.as_deref()).collect();
        let runner = Runner::load(rt, dir, &stage_cfg, guard, "MDX-C", stages, &keep, check)?;
        Ok(Self { runner, plan, manifest, dir: dir.to_owned(), frontend, inference_seconds: 0.0 })
    }

    fn chunking(&self, overlap: usize) -> Chunking {
        Chunking { chunk: self.manifest.chunk, overlap, batch: 1, mode: self.manifest.chunking }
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
        let Self { runner, manifest: m, frontend, .. } = self;
        let t = frontend.pass(m);
        let spec_dims = t.input_dims();
        let wave_dims = [1, 2, m.chunk as i64];
        let mut w = t.work();
        let mut spec = Vec::new();
        let mut joined = Vec::new();
        let mut tensors = Tensors::default();
        move |x, n, out| {
            ensure!(n == 1, "MDX-C graphs take one chunk per run, got {n}");
            t.forward(x, n, &mut w, &mut spec);
            let started = Instant::now();
            runner.run(&feeds(m, &spec_dims, &wave_dims, &spec), &mut tensors, run)?;
            let y = tensors.get(&m.output).context("MDX-C output missing")?;
            let y = match &m.wave_output {
                None => y,
                Some(name) => {
                    joined.clear();
                    joined.extend_from_slice(y);
                    joined.extend_from_slice(tensors.get(name).context("MDX-C waveform output missing")?);
                    &joined
                }
            };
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
        // MSST inference.py: normalise the mix, demix, scale every output back (before any mix-minus stem,
        // which the caller takes from the original mix)
        let normalization = self.manifest.normalize.then(|| Normalization::of(mix));
        let normalized = normalization.map(|n| n.normalize(mix));
        let mut inference = 0.0;
        let result = {
            let Self { runner, manifest: m, frontend, .. } = self;
            let t = frontend.pass(m);
            let spec_dims = t.input_dims();
            let wave_dims = [1, 2, m.chunk as i64];
            let mut tensors = Tensors::default();
            demix(normalized.as_ref().unwrap_or(mix), chunking, stems.len(), &t, &mut |spec, n, back| {
                ensure!(n == 1, "MDX-C graphs take one chunk per run, got {n}");
                for buf in back.drain(..) {
                    tensors.give(buf);
                }
                let started = Instant::now();
                runner.run(&feeds(m, &spec_dims, &wave_dims, spec), &mut tensors, run)?;
                let mut y = tensors.take(&m.output).context("MDX-C output missing")?;
                if let Some(name) = &m.wave_output {
                    // [spectrograms | waveforms], as Transform::inverse reads them
                    let wave = tensors.take(name).context("MDX-C waveform output missing")?;
                    y.extend_from_slice(&wave);
                    tensors.give(wave);
                }
                inference += started.elapsed().as_secs_f64();
                progress()?;
                Ok(y)
            })
        };
        self.inference_seconds = inference;
        let mut result = result?;
        if let Some(n) = normalization {
            result.iter_mut().for_each(|s| n.denormalize(s));
        }
        Ok(stems.into_iter().zip(result).collect())
    }
}

/// The graph's feeds for one chunk's input: the spectrogram (or subband
/// signal), then with [`Manifest::wave_input`] the chunk's waveform, which
/// [`Transform::forward`] appends.
fn feeds<'a>(m: &'a Manifest, spec_dims: &'a [i64], wave_dims: &'a [i64], input: &'a [f32]) -> Vec<(&'a str, &'a [i64], &'a [f32])> {
    let len = spec_dims.iter().product::<i64>() as usize;
    let (spec, wave) = input.split_at(len);
    std::iter::once((m.input.as_str(), spec_dims, spec)).chain(m.wave_input.as_deref().map(|name| (name, wave_dims, wave))).collect()
}

/// MSST `utils/audio_utils.py` `normalize_audio` / `denormalize_audio`: the
/// mean and population standard deviation of the whole track's mono mix
/// (`(l + r) / 2`), applied to every channel. Sums run in f64; the per-sample
/// arithmetic is MSST's float32.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Normalization {
    mean: f32,
    std: f32,
}

impl Normalization {
    fn of(mix: &Stereo) -> Self {
        let n = mix.len() as f64;
        let mono = || mix.l.iter().zip(&mix.r).map(|(&l, &r)| f64::from((l + r) / 2.0));
        let mean = mono().sum::<f64>() / n;
        let var = mono().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
        Self { mean: mean as f32, std: var.sqrt() as f32 }
    }

    /// `(audio - mean) / std`.
    fn normalize(self, mix: &Stereo) -> Stereo {
        let f = |c: &[f32]| c.iter().map(|&x| (x - self.mean) / self.std).collect();
        Stereo { l: f(&mix.l), r: f(&mix.r) }
    }

    /// `audio * std + mean`.
    fn denormalize(self, audio: &mut Stereo) {
        for c in audio.channels_mut() {
            c.iter_mut().for_each(|x| *x = *x * self.std + self.mean);
        }
    }
}

/// What runs on the host around the graph.
enum Frontend {
    /// The STFT in, the iSTFT out; `norm`: what the forward divides by and the inverse multiplies by.
    Stft { stft: Stft, norm: f32 },
    /// Manifest `subband`: the analytic signal's phases in, the stems' waveforms out.
    Subband(Analytic),
}

impl Frontend {
    fn pass<'a>(&'a self, m: &Manifest) -> Pass<'a> {
        match self {
            Self::Stft { stft, norm } => Pass::Stft(Transform::new(stft, *norm, m)),
            Self::Subband(a) => Pass::Subband(a),
        }
    }

    /// The graph's input and output shapes for one chunk.
    fn dims(&self, m: &Manifest) -> (Vec<i64>, Vec<i64>) {
        match self {
            Self::Stft { stft, .. } => {
                let (bins, t, n) = (stft.bins() as i64, m.dim_t as i64, m.stems.len() as i64);
                (vec![1, 2, bins, t, 2], vec![1, n, 2, bins, t, 2])
            }
            Self::Subband(a) => (a.input_dims().to_vec(), a.output_dims().to_vec()),
        }
    }
}

/// A [`Frontend`] as the [`ChunkPass`] of one demix.
enum Pass<'a> {
    Stft(Transform<'a>),
    Subband(&'a Analytic),
}

enum PassWork {
    Stft(TransformWork),
    Subband(AnalyticWork),
}

impl Pass<'_> {
    fn input_dims(&self) -> Vec<i64> {
        match self {
            Self::Stft(t) => t.spec_dims().to_vec(),
            Self::Subband(a) => a.input_dims().to_vec(),
        }
    }
}

impl ChunkPass for Pass<'_> {
    type Work = PassWork;

    fn work(&self) -> PassWork {
        match self {
            Self::Stft(t) => PassWork::Stft(t.work()),
            Self::Subband(a) => PassWork::Subband(a.work()),
        }
    }

    fn forward(&self, x: &[f32], n: usize, w: &mut PassWork, input: &mut Vec<f32>) {
        match (self, w) {
            (Self::Stft(t), PassWork::Stft(w)) => t.forward(x, n, w, input),
            (Self::Subband(a), PassWork::Subband(w)) => a.forward(x, n, w, input),
            _ => unreachable!("work made by this pass"),
        }
    }

    fn inverse(&self, y: &[f32], n: usize, w: &mut PassWork, out: &mut [f32]) {
        match (self, w) {
            (Self::Stft(t), PassWork::Stft(w)) => t.inverse(y, n, w, out),
            (Self::Subband(a), PassWork::Subband(w)) => a.inverse(y, n, w, out),
            _ => unreachable!("work made by this pass"),
        }
    }
}

/// One chunk's STFT into the graph's spectrogram layout `[2, bins, frames,
/// re/im]` (divided by `norm`) and the stems' iSTFT back (`length = chunk`).
/// With [`Manifest::wave_input`] the input also carries the chunk's waveform
/// after the spectrogram. With STFT layout demucs, demucs' `_spec` / `_ispec`,
/// and the output carries the stems' waveforms after their spectrograms, which
/// add to the iSTFT.
struct Transform<'a> {
    stft: &'a Stft,
    norm: f32,
    bins: usize,
    frames: usize,
    chunk: usize,
    /// Zeros after the chunk before the STFT (SCNet).
    pad_right: usize,
    stems: usize,
    demucs: Option<DemucsLayout>,
    /// The input also carries the chunk's waveform ([`Manifest::wave_input`]).
    wave_input: bool,
}

/// Frame tile size for cache-friendly spectrogram scatter/gather.
const SPEC_TILE: usize = 16;

/// One worker's buffers for [`Transform::inverse`].
struct InverseWorker {
    stft: StftWork,
    wave: Vec<f32>,
    tile: Vec<Complex32>,
}

/// One thread's buffers for a [`Transform`].
struct TransformWork {
    stft: StftWork,
    seg: Vec<f32>,
    tile: Vec<Complex32>,
    workers: Vec<InverseWorker>,
}

impl<'a> Transform<'a> {
    fn new(stft: &'a Stft, norm: f32, m: &Manifest) -> Self {
        let demucs = (m.stft.layout.as_deref() == Some("demucs")).then(|| DemucsLayout::new(stft.hop, m.chunk));
        Self {
            stft,
            norm,
            bins: stft.bins(),
            frames: m.dim_t,
            chunk: m.chunk,
            pad_right: m.pad_right,
            stems: m.stems.len(),
            demucs,
            wave_input: m.wave_input.is_some(),
        }
    }

    fn spec_dims(&self) -> [i64; 5] {
        [1, 2, self.bins as i64, self.frames as i64, 2]
    }
}

/// Flushes `count` buffered frames from `tile` (`[SPEC_TILE, bins]`) into
/// `spec_ch` (`[bins, frames, 2]`) starting at frame `t_base`, tiled in
/// `SPEC_TILE` frequency blocks for L1 locality.
fn scatter_tile(tile: &[Complex32], bins: usize, frames: usize, t_base: usize, count: usize, norm: f32, spec_ch: &mut [f32]) {
    for f0 in (0..bins).step_by(SPEC_TILE) {
        let f1 = (f0 + SPEC_TILE).min(bins);
        for f in f0..f1 {
            let row = &mut spec_ch[(f * frames + t_base) * 2..][..count * 2];
            for dt in 0..count {
                let v = tile[dt * bins + f];
                row[dt * 2] = v.re / norm;
                row[dt * 2 + 1] = v.im / norm;
            }
        }
    }
}

/// Gathers `count` frames starting at `t_base` from `y_ch` (`[bins, frames, 2]`)
/// into `tile` (`[SPEC_TILE, bins]`), tiled in `SPEC_TILE` frequency blocks.
fn gather_tile(y_ch: &[f32], bins: usize, frames: usize, t_base: usize, count: usize, norm: f32, tile: &mut [Complex32]) {
    for f0 in (0..bins).step_by(SPEC_TILE) {
        let f1 = (f0 + SPEC_TILE).min(bins);
        for f in f0..f1 {
            let row = &y_ch[(f * frames + t_base) * 2..][..count * 2];
            for dt in 0..count {
                tile[dt * bins + f] = Complex32::new(row[dt * 2] * norm, row[dt * 2 + 1] * norm);
            }
        }
    }
}

impl ChunkPass for Transform<'_> {
    type Work = TransformWork;

    fn work(&self) -> TransformWork {
        // demucs: the padded chunk in and the padded inverse out; else the chunk plus padRight in
        let (seg, wave) = match self.demucs {
            Some(d) => (d.padded(self.chunk), d.padded(self.chunk)),
            None => (self.chunk + self.pad_right, 0),
        };
        let n_workers = (yojin::runtime::default_cpu_threads() / 2).clamp(1, self.stems * 2);
        let workers = (0..n_workers)
            .map(|_| InverseWorker {
                stft: self.stft.work(),
                wave: vec![0.0; wave],
                tile: vec![Complex32::default(); SPEC_TILE * self.bins],
            })
            .collect();
        TransformWork { stft: self.stft.work(), seg: vec![0.0; seg], tile: vec![Complex32::default(); SPEC_TILE * self.bins], workers }
    }

    fn forward(&self, x: &[f32], n: usize, w: &mut TransformWork, spec: &mut Vec<f32>) {
        let _span = profile::span("mdxc.stft");
        let (bins, frames, chunk, norm) = (self.bins, self.frames, self.chunk, self.norm);
        let ch_len = bins * frames * 2;
        let len = 2 * ch_len;
        if let Some(d) = self.demucs {
            // `_spec`: pad1d(x, (pad, pad + extra), 'reflect'), centred frames, frames 2..2 + T; then the chunks' waveforms
            spec.resize(n * len + n * 2 * chunk, 0.0);
            let (specs, waves) = spec.split_at_mut(n * len);
            for (k, spec) in specs.chunks_exact_mut(len).enumerate() {
                for (c, spec_ch) in spec.chunks_exact_mut(ch_len).enumerate() {
                    let x = &x[(k * 2 + c) * chunk..][..chunk];
                    let right = d.pad + d.extra;
                    for (i, v) in w.seg[..d.pad].iter_mut().enumerate() {
                        *v = x[d.pad - i];
                    }
                    w.seg[d.pad..d.pad + chunk].copy_from_slice(x);
                    for (i, v) in w.seg[d.pad + chunk..].iter_mut().enumerate() {
                        *v = x[chunk - 2 - i];
                    }
                    debug_assert_eq!(w.seg.len(), d.pad + chunk + right);
                    let mut count = 0;
                    let mut t_base = 0;
                    self.stft.forward(&w.seg, &mut w.stft, |t, b| {
                        if !(2..2 + frames).contains(&t) {
                            return;
                        }
                        w.tile[count * bins..][..bins].copy_from_slice(b);
                        count += 1;
                        if count == SPEC_TILE {
                            scatter_tile(&w.tile, bins, frames, t_base, count, norm, spec_ch);
                            t_base += count;
                            count = 0;
                        }
                    });
                    if count > 0 {
                        scatter_tile(&w.tile, bins, frames, t_base, count, norm, spec_ch);
                    }
                }
            }
            waves.copy_from_slice(&x[..n * 2 * chunk]);
            return;
        }
        // Every element is written below; no need to clear what the buffer held.
        spec.resize(n * len + if self.wave_input { n * 2 * chunk } else { 0 }, 0.0);
        let (specs, waves) = spec.split_at_mut(n * len);
        waves.copy_from_slice(&x[..waves.len()]);
        for (k, spec) in specs.chunks_exact_mut(len).enumerate() {
            for (c, spec_ch) in spec.chunks_exact_mut(ch_len).enumerate() {
                let src = &x[(k * 2 + c) * chunk..][..chunk];
                let seg: &[f32] = if self.pad_right == 0 {
                    src
                } else {
                    w.seg[..chunk].copy_from_slice(src);
                    w.seg[chunk..].fill(0.0);
                    &w.seg
                };
                let mut count = 0;
                let mut t_base = 0;
                self.stft.forward(seg, &mut w.stft, |_, b| {
                    w.tile[count * bins..][..bins].copy_from_slice(b);
                    count += 1;
                    if count == SPEC_TILE {
                        scatter_tile(&w.tile, bins, frames, t_base, count, norm, spec_ch);
                        t_base += count;
                        count = 0;
                    }
                });
                if count > 0 {
                    scatter_tile(&w.tile, bins, frames, t_base, count, norm, spec_ch);
                }
            }
        }
    }

    fn inverse(&self, y: &[f32], n: usize, w: &mut TransformWork, out: &mut [f32]) {
        let _span = profile::span("mdxc.istft");
        let (bins, frames, chunk, norm, stems) = (self.bins, self.frames, self.chunk, self.norm, self.stems);
        let ch_len = bins * frames * 2;
        let len = stems * 2 * ch_len;
        let n_sc = stems * 2;
        let run_one = |worker: &mut InverseWorker, y_ch: &[f32], wave_xt: Option<&[f32]>, dst: &mut [f32]| {
            if let Some(d) = self.demucs {
                self.stft.inverse(frames + 4, &mut worker.stft, &mut worker.wave, |t, b| {
                    if !(2..2 + frames).contains(&t) {
                        return;
                    }
                    let te = t - 2;
                    let slot = te % SPEC_TILE;
                    if slot == 0 {
                        gather_tile(y_ch, bins, frames, te, SPEC_TILE.min(frames - te), norm, &mut worker.tile);
                    }
                    b.copy_from_slice(&worker.tile[slot * bins..][..bins]);
                });
                let xt = wave_xt.expect("demucs waveform output");
                for ((o, &t), &x) in dst.iter_mut().zip(xt).zip(&worker.wave[d.pad..]) {
                    *o = t + x;
                }
            } else {
                // `length = chunk`: SCNet's right padding dropped (`[..., :-p]`); Bandit's chunk runs past the last frame centre;
                // SC-Former's left padding cropped (`y[..., pad_left:pad_left + length]`).
                self.stft.inverse(frames, &mut worker.stft, dst, |t, b| {
                    let slot = t % SPEC_TILE;
                    if slot == 0 {
                        gather_tile(y_ch, bins, frames, t, SPEC_TILE.min(frames - t), norm, &mut worker.tile);
                    }
                    b.copy_from_slice(&worker.tile[slot * bins..][..bins]);
                });
            }
        };

        let (specs, waves) = if self.demucs.is_some() { y.split_at(n * len) } else { (y, &[][..]) };
        for k in 0..n {
            let yk = &specs[k * len..][..len];
            let out_k = &mut out[k * n_sc * chunk..][..n_sc * chunk];
            if w.workers.len() <= 1 {
                let worker = &mut w.workers[0];
                for sc in 0..n_sc {
                    let y_ch = &yk[sc * ch_len..][..ch_len];
                    let xt = self.demucs.map(|_| &waves[(k * n_sc + sc) * chunk..][..chunk]);
                    run_one(worker, y_ch, xt, &mut out_k[sc * chunk..][..chunk]);
                }
            } else {
                let per_worker = n_sc.div_ceil(w.workers.len());
                thread::scope(|s| {
                    for (wi, (worker, out_part)) in w.workers.iter_mut().zip(out_k.chunks_mut(per_worker * chunk)).enumerate() {
                        let sc0 = wi * per_worker;
                        let count = out_part.len() / chunk;
                        s.spawn(move || {
                            for j in 0..count {
                                let sc = sc0 + j;
                                let y_ch = &yk[sc * ch_len..][..ch_len];
                                let xt = self.demucs.map(|_| &waves[(k * n_sc + sc) * chunk..][..chunk]);
                                run_one(worker, y_ch, xt, &mut out_part[j * chunk..][..chunk]);
                            }
                        });
                    }
                });
            }
        }
    }
}

/// Start of every chunk the demix loop runs (after the border pad).
fn chunk_starts(len: usize, c: Chunking) -> Vec<usize> {
    let border = c.border();
    if len > 2 * border && border > 0 { padded_starts(len + 2 * border, border, c) } else { padded_starts(len, 0, c) }
}

/// Start of every chunk of a track of `len` samples, border pad (`border` samples on both sides) included.
fn padded_starts(len: usize, border: usize, c: Chunking) -> Vec<usize> {
    let step = (c.chunk / c.overlap).max(1);
    if c.mode == ChunkMode::StemFission {
        // MSST also runs the chunks that hold nothing but the padding after the track
        return (0..len - border).step_by(step).collect();
    }
    if !c.mode.flush() {
        return (0..len).step_by(step).collect();
    }
    // DeFormer's inference.py Separator._window_starts; Stem Fission's pipeline.py _separate_song
    let last = len.saturating_sub(c.chunk);
    let mut starts: Vec<usize> = (0..=last).step_by(step).collect();
    if starts.last().is_some_and(|&s| s < last) {
        starts.push(last);
    }
    starts
}

/// DeFormer's overlap-add weight: `torch.hann_window(chunk, periodic=True).clamp_min(1e-2)`.
fn deformer_window(chunk: usize) -> Vec<f32> {
    (0..chunk).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / chunk as f64).cos()).max(1e-2) as f32).collect()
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
    pub mode: ChunkMode,
}

impl Chunking {
    /// Reflect padding on both sides of the track: `chunk - step` (generic mode and Stem Fission), none in the others.
    fn border(&self) -> usize {
        if self.mode.reflects() { self.chunk - self.chunk / self.overlap } else { 0 }
    }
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
    let reflect = c.mode.reflects();
    // demucs mode: every chunk counts 1.0 everywhere (no fades); DeFormer: one window for every chunk
    let fade = if c.mode.fades() { chunk / 10 } else { 0 };
    let border = c.border();
    let length_init = mix.len();
    let padded = length_init > 2 * border && border > 0;
    let channels: [Cow<'_, [f32]>; 2] = if padded {
        [Cow::Owned(reflect_pad(&mix.l, border, border)), Cow::Owned(reflect_pad(&mix.r, border, border))]
    } else {
        [Cow::Borrowed(&mix.l), Cow::Borrowed(&mix.r)]
    };
    let len = channels[0].len();
    let starts = padded_starts(len, if padded { border } else { 0 }, c);

    let (fadein, fadeout) = if fade > 0 { (linspace(0.0, 1.0, fade), linspace(1.0, 0.0, fade)) } else { (Vec::new(), Vec::new()) };
    let mut window_whole = vec![1.0f32; chunk];
    let mut window_start = vec![1.0f32; chunk];
    let mut window_middle = vec![1.0f32; chunk];
    let mut window_finish = vec![1.0f32; chunk];
    for k in 0..fade {
        window_start[chunk - fade + k] *= fadeout[k];
        window_finish[k] *= fadein[k];
        window_middle[k] *= fadein[k];
        window_middle[chunk - fade + k] *= fadeout[k];
    }
    if c.mode == ChunkMode::Deformer {
        window_middle = deformer_window(chunk);
        window_whole.clone_from(&window_middle);
        window_start.clone_from(&window_middle);
        window_finish.clone_from(&window_middle);
    }

    let (channels, starts) = (&channels, &starts);
    let (in_tx, in_rx) = sync_channel::<(&[usize], Vec<f32>)>(PIPELINE_DEPTH);
    let (out_tx, out_rx) = sync_channel::<(&[usize], Vec<f32>)>(PIPELINE_DEPTH);
    let (free_tx, free_rx) = channel::<Vec<f32>>();
    let (back_tx, back_rx) = channel::<Vec<f32>>();

    let (mut result, counter) = thread::scope(|s| -> Result<_> {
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
                        } else if reflect && length > chunk / 2 {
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
                let want = group.len() * stems * 2 * chunk;
                if out.len() != want {
                    out.resize(want, 0.0);
                }
                pass.inverse(&y, group.len(), &mut w, &mut out);
                let _ = back_tx.send(y);
                let _ola = profile::span("mdxc.ola");
                for (j, &start) in group.iter().enumerate() {
                    let l = (len - start).min(chunk);
                    // Which chunks keep their full weight at the end: MSST's the one no other follows, Stem Fission's all
                    // that reach it.
                    let last = match c.mode {
                        ChunkMode::StemFission | ChunkMode::StemFissionFlush => start + chunk >= len,
                        _ => start + step >= len,
                    };
                    let window = if start == 0 {
                        if last && c.mode != ChunkMode::Generic { &window_whole } else { &window_start }
                    } else if last {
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
    let out_len = to - from;
    for ch in &mut result {
        for (v, &n) in ch[from..to].iter_mut().zip(&counter[from..to]) {
            *v /= n.max(1e-10);
        }
        if from > 0 {
            ch.copy_within(from..to, 0);
        }
        ch.truncate(out_len);
    }
    let mut it = result.into_iter();
    let sources: Vec<Stereo> = (0..stems).map(|_| Stereo { l: it.next().unwrap(), r: it.next().unwrap() }).collect();
    Ok(sources)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `stages` candidate (the fallback when no plan fits) plans with `stagesPoolFactor` on DirectML.
    #[test]
    fn stages_candidate_uses_its_pool_factor() {
        let manifest = |factor: &str| -> Manifest {
            serde_json::from_str(&format!(
                r#"{{"format": 4, "modelType": "htdemucs", "source": {{"file": "m", "hash": "h", "config": "c"}}, "uvrData": {{}},
                "input": "spec", "output": "spec_out", "sampleRate": 44100, "chunk": 4096, "padRight": 0, "dimT": 5,
                "stft": {{"nFft": 1024, "hop": 1024, "window": "hann", "normalized": false}},
                "stems": ["A"], "instruments": ["A"], "targetInstrument": null{factor},
                "stages": [{{"onnx": "s.onnx", "inputs": ["spec"], "outputs": ["spec_out"], "weights": 0,
                    "memory": {{"perRow": 0, "fixed": 1073741824, "widestPerRow": 0, "widestFixed": 0}}}}]}}"#
            ))
            .unwrap()
        };
        let base = yojin::plan::base_memory(Backend::Directml);
        let plain = Plan::fit(&manifest(""), Backend::Directml, 16 << 30).unwrap();
        assert_eq!((plain.coarse, plain.estimate), (None, base + (3 << 30)));
        let measured = Plan::fit(&manifest(r#", "stagesPoolFactor": 6"#), Backend::Directml, 16 << 30).unwrap();
        assert_eq!((measured.coarse, measured.estimate), (None, base + (6 << 30)));
        // under a budget the default bound fits but the measured one does not: refused
        assert!(Plan::fit(&manifest(r#", "stagesPoolFactor": 6"#), Backend::Directml, 5 << 30).is_err());
        assert!(Plan::fit(&manifest(""), Backend::Directml, 5 << 30).is_ok());
    }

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
    fn normalization_uses_the_mono_mix_stats() {
        // mono = [1, 2, 3, 6]: mean 3, population variance (4 + 1 + 0 + 9) / 4 = 3.5
        let mix = Stereo { l: vec![0.0, 2.0, 4.0, 6.0], r: vec![2.0, 2.0, 2.0, 6.0] };
        let n = Normalization::of(&mix);
        assert_eq!(n, Normalization { mean: 3.0, std: 3.5f32.sqrt() });
        let s = 3.5f32.sqrt();
        let x = n.normalize(&mix);
        assert_eq!(x.l, vec![-3.0 / s, -1.0 / s, 1.0 / s, 3.0 / s]);
        assert_eq!(x.r, vec![-1.0 / s, -1.0 / s, -1.0 / s, 3.0 / s]);
        let mut y = Stereo { l: vec![0.0, 1.0], r: vec![-1.0, 2.0] };
        n.denormalize(&mut y);
        assert_eq!(y.l, vec![3.0, s + 3.0]);
        assert_eq!(y.r, vec![3.0 - s, 2.0 * s + 3.0]);
    }

    #[test]
    fn identity_model_returns_the_mix() {
        let len = 100_000;
        let mix = Stereo { l: (0..len).map(|i| (i as f32 * 0.01).sin()).collect(), r: (0..len).map(|i| (i as f32 * 0.02).cos()).collect() };
        for batch in [1, 3] {
            for mode in [ChunkMode::Generic, ChunkMode::Demucs, ChunkMode::Deformer, ChunkMode::StemFission, ChunkMode::StemFissionFlush] {
                let c = Chunking { chunk: 8000, overlap: 4, batch, mode };
                let out = demix(&mix, c, 1, &Identity, &mut |x, _, _| Ok(x.to_vec())).unwrap();
                assert_eq!(out[0].len(), len);
                let err = out[0].l.iter().zip(&mix.l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-5, "batch {batch} {mode:?}: max error {err}");
            }
        }
    }

    #[test]
    fn demucs_mode_averages_unwindowed_chunks() {
        // MSST demix, demucs mode: chunks at 0, step, 2 step, ... (no border pad), each counted 1.0, the short
        // tail zero-padded. A model returning each chunk's index + 1 everywhere averages to the mean index there.
        let (chunk, len) = (100, 230);
        let mix = Stereo { l: vec![0.5; len], r: vec![0.5; len] };
        let c = Chunking { chunk, overlap: 2, batch: 1, mode: ChunkMode::Demucs };
        assert_eq!(chunk_starts(len, c), [0, 50, 100, 150, 200]);
        let mut k = 0.0;
        let out = demix(&mix, c, 1, &Identity, &mut |x, _, _| {
            k += 1.0;
            // the last chunk (30 samples at 200) is zero-padded, not reflected
            if k == 5.0 {
                assert!(x[30..100].iter().all(|&v| v == 0.0));
            }
            Ok(vec![k; x.len()])
        })
        .unwrap();
        assert_eq!(out[0].l[10], 1.0);
        assert_eq!(out[0].l[60], 1.5);
        assert_eq!(out[0].l[120], 2.5);
        assert_eq!(out[0].l[220], 4.5);
    }

    #[test]
    fn deformer_mode_weighs_chunks_by_a_floored_hann() {
        let c = Chunking { chunk: 100, overlap: 2, batch: 1, mode: ChunkMode::Deformer };
        // Separator._window_starts: the last window is flush with the end; one window when the track is shorter
        assert_eq!(chunk_starts(230, c), [0, 50, 100, 130]);
        assert_eq!(chunk_starts(200, c), [0, 50, 100]);
        assert_eq!(chunk_starts(60, c), [0]);
        let w = deformer_window(100);
        assert_eq!((w[0], w[50]), (0.01, 1.0));
        let mix = Stereo { l: vec![0.5; 230], r: vec![0.5; 230] };
        let mut k = 0.0;
        let out = demix(&mix, c, 1, &Identity, &mut |x, _, _| {
            k += 1.0;
            Ok(vec![k; x.len()])
        })
        .unwrap();
        assert_eq!(out[0].l.len(), 230);
        assert!((out[0].l[0] - 1.0).abs() < 1e-6);
        let mean = |i: usize| {
            let (n, d) = [0, 50, 100, 130]
                .iter()
                .enumerate()
                .filter(|&(_, &s)| (s..s + 100).contains(&i))
                .fold((0.0, 0.0), |(n, d), (j, &s)| (n + w[i - s] * (j + 1) as f32, d + w[i - s]));
            n / d
        };
        for i in [60, 135, 149, 199, 229] {
            assert!((out[0].l[i] - mean(i)).abs() < 1e-5, "sample {i}: {} != {}", out[0].l[i], mean(i));
        }
    }

    /// StemSeparator._separate_song's chunks and weights: a model returning each chunk's number, against the same sum
    /// written out from upstream's `_window`.
    #[test]
    fn stem_fission_modes_weigh_chunks_as_upstream() {
        let chunk = 100;
        let fade = linspace(0.0, 1.0, chunk / 10);
        for (mode, overlap, len) in [
            (ChunkMode::StemFission, 2, 330),
            (ChunkMode::StemFission, 4, 330),
            // too short for the border padding: several chunks reach the end
            (ChunkMode::StemFission, 4, 120),
            (ChunkMode::StemFission, 2, 60),
            (ChunkMode::StemFissionFlush, 2, 230),
            (ChunkMode::StemFissionFlush, 4, 120),
            (ChunkMode::StemFissionFlush, 2, 60),
        ] {
            let (hop, extend) = (chunk / overlap, mode == ChunkMode::StemFission);
            let margin = chunk - hop;
            let padding = if extend && len > 2 * margin { margin } else { 0 };
            let total_len = len + 2 * padding;
            let starts: Vec<usize> = if extend {
                (0..padding + len).step_by(hop).collect()
            } else {
                let last = len.saturating_sub(chunk);
                (0..last).step_by(hop).chain([last]).collect()
            };
            let (mut total, mut weight) = (vec![0.0f32; total_len], vec![0.0f32; total_len]);
            for (k, &start) in starts.iter().enumerate() {
                let end = (start + chunk).min(total_len);
                let mut window = vec![1.0f32; end - start];
                if start > 0 {
                    window.iter_mut().zip(&fade).for_each(|(w, f)| *w = *f);
                }
                if end < total_len {
                    window.iter_mut().rev().zip(&fade).for_each(|(w, f)| *w = *f);
                }
                for (i, w) in window.iter().enumerate() {
                    total[start + i] += w * (k + 1) as f32;
                    weight[start + i] += w;
                }
            }
            let c = Chunking { chunk, overlap, batch: 1, mode };
            assert_eq!(chunk_starts(len, c), starts, "{mode:?} overlap {overlap}, {len} samples");
            let mix = Stereo { l: vec![0.5; len], r: vec![0.5; len] };
            let mut k = 0.0;
            let out = demix(&mix, c, 1, &Identity, &mut |x, _, _| {
                k += 1.0;
                Ok(vec![k; x.len()])
            })
            .unwrap();
            assert_eq!(out[0].len(), len);
            for (i, got) in out[0].l.iter().enumerate() {
                let want = total[padding + i] / weight[padding + i];
                assert!((got - want).abs() < 1e-5, "{mode:?} overlap {overlap}, {len} samples, sample {i}: {got} != {want}");
            }
        }
    }

    /// A graph that runs again on other tensors counts once in the plan, and each of its stages gets its slices.
    #[test]
    fn repeated_graphs_are_planned_once() {
        let stage = |onnx: &str, input: &str, output: &str, graph: &str, rows: &str| {
            format!(
                r#"{{"onnx": "{onnx}", "inputs": ["{input}"], "outputs": ["{output}"]{graph}, "weights": 1073741824,
                    "memory": {{"perRow": 1048576, "fixed": 0, "widestPerRow": 0, "widestFixed": 0}}{rows}}}"#
            )
        };
        let rows = |a: &str, b: &str| format!(r#", "rows": {{"size": 64, "axes": {{"{a}": 0, "{b}": 0}}}}"#);
        let manifest = |stages: &[String]| -> Manifest {
            serde_json::from_str(&format!(
                r#"{{"format": 4, "modelType": "stem_fission", "source": {{"file": "m", "hash": "h", "config": "c"}}, "uvrData": {{}},
                "input": "spec", "output": "spec_out", "waveInput": "mix", "chunking": "stemFission",
                "sampleRate": 44100, "chunk": 4096, "padRight": 0, "dimT": 5,
                "stft": {{"nFft": 1024, "hop": 1024, "window": "hann", "normalized": false}},
                "stems": ["A"], "instruments": ["A"], "targetInstrument": null, "stages": [{}]}}"#,
                stages.join(", ")
            ))
            .unwrap()
        };
        let again = r#", "graphInputs": ["spec"], "graphOutputs": ["a"]"#;
        let once = manifest(&[stage("s.onnx", "spec", "a", "", &rows("spec", "a")), stage("t.onnx", "a", "spec_out", "", "")]);
        let twice = manifest(&[
            stage("s.onnx", "spec", "a", "", &rows("spec", "a")),
            stage("s.onnx", "a", "b", again, &rows("a", "b")),
            stage("t.onnx", "b", "spec_out", "", ""),
        ]);
        assert_eq!(twice.chunking, ChunkMode::StemFission);
        for backend in [Backend::Directml, Backend::Webgpu] {
            let (a, b) = (Plan::fit(&once, backend, 8 << 30).unwrap(), Plan::fit(&twice, backend, 8 << 30).unwrap());
            assert_eq!(a.estimate, b.estimate, "{backend:?}");
            assert_eq!(b.rows, [a.rows[0], a.rows[0], None], "{backend:?}");
        }
    }

    /// demucs `_spec` / `_ispec` at n_fft 16, hop 4 (every bin kept, so the inverse can be exact): chunk 41 is
    /// reflect-padded by 6 and 6 + 3 to 56 samples, whose centred frames 2..13 the graph sees.
    #[test]
    fn demucs_layout_frames_and_inverse() {
        let chunk = 41;
        let stft = Stft::with_layout(16, 4, Edges::Centered(Pad::Reflect), Window::Hann, true);
        let d = DemucsLayout::new(4, chunk);
        assert_eq!((d.pad, d.extra, d.frames, d.padded(chunk)), (6, 3, 11, 56));
        let (bins, frames) = (9, 11);
        let t = Transform { stft: &stft, norm: 4.0, bins, frames, chunk, pad_right: 0, stems: 1, demucs: Some(d), wave_input: true };
        let x: Vec<f32> = (0..2 * chunk).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let mut w = t.work();
        let mut input = Vec::new();
        t.forward(&x, 1, &mut w, &mut input);
        let len = 2 * bins * frames * 2;
        assert_eq!(&input[len..], &x[..]);
        // graph frame 0 = centred frame 2 = padded[0..16] = x[6], .., x[1], x[0], .., x[9], windowed; DC / norm
        let padded: Vec<f32> = (1..=6).rev().map(|k| x[k]).chain(x[..10].iter().copied()).collect();
        let hann = (0..16).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / 16.0).cos()) as f32);
        let dc: f32 = padded.iter().zip(hann).map(|(a, b)| a * b).sum::<f32>() / 4.0;
        assert!((input[0] - dc).abs() < 1e-5, "{} != {dc}", input[0]);
        // The graph returns the same spectrogram and waveforms of 1: `_ispec` restores the chunk (plus 1) except
        // where the zero frames 0, 1 and 13, 14 reach (padded index < 12 and >= 44: chunk samples < 6 and >= 38).
        let mut y = input[..len].to_vec();
        y.resize(len + 2 * chunk, 1.0);
        let mut out = vec![0.0; 2 * chunk];
        t.inverse(&y, 1, &mut w, &mut out);
        for c in 0..2 {
            for i in 6..38 {
                let (got, want) = (out[c * chunk + i], x[c * chunk + i] + 1.0);
                assert!((got - want).abs() < 1e-5, "channel {c} sample {i}: {got} != {want}");
            }
            assert!((out[c * chunk] - x[c * chunk] - 1.0).abs() > 1e-3, "the zero frames attenuate the first samples");
        }
    }
}
