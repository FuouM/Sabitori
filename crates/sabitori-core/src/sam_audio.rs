//! SAM-Audio (Meta's Segment Anything Audio, `facebookresearch/sam-audio`)
//! text-prompted separation: one stem per text prompt ("vocals", "drums",
//! "bass", ...) and the mix without it.
//!
//! `tools/convert_sam_audio.py` exports a checkpoint (`facebook/sam-audio-*`)
//! as three graphs plus the prompts' text features:
//!
//! - `codec_encode.onnx`: DACVAE encoder, `wav` `[batch, 1, samples]` (48 kHz,
//!   a whole number of hops) → `features` `[batch, frames, 128]` (the
//!   quantizer's `in_proj` mean, 25 frames/s);
//! - `dit.onnx`: one evaluation of the flow-matching vector field (`SAMAudio.forward`),
//!   `noisy` `[batch, frames, 256]`, `features` `[batch, frames, 128]`, `text`
//!   `[1, tokens, 768]` (T5-base, precomputed), `time` `[1]` → `velocity`
//!   `[batch, frames, 256]`; no video, no anchors (constant terms baked in);
//! - `codec_decode.onnx`: DACVAE decoder, `features` `[batch, frames, 128]` and
//!   `message` `[batch, bits]` → `wav` `[batch, 1, frames * hop]`. The decoder
//!   embeds Meta's audio watermark carrying `message` (upstream: random bits per
//!   call); here the bits come from the seed, the chunk and the stem.
//!
//! The text encoder and tokenizer stay in Python: the converter runs T5 on each
//! prompt and stores the features (`prompts.f32`), so a new prompt is a new export.
//!
//! `SAMAudio.separate` here: the mix resampled to 48 kHz, each channel a batch
//! row (upstream downmixes to mono; [`SamOptions::mono`] does that), padded to
//! a whole number of hops (reflect, as `DACVAEEncoder._pad`). Upstream runs a
//! whole file at once; here the file runs in chunks of
//! [`SamOptions::chunk_seconds`] (the model was trained on ~10 s clips, and
//! attention memory grows with the square of the length) that overlap by
//! [`SamOptions::overlap_seconds`] and are cross-faded linearly; the last chunk
//! is aligned to the file's end, so every chunk is full length. Per chunk: the
//! midpoint ODE of `torchdiffeq.odeint` from t = 0 to 1 in
//! [`SamOptions::steps`] steps (upstream: step size 2/32, 16 steps, 32
//! evaluations) from Gaussian noise, then the 256 output channels decoded as
//! target (first 128) and residual (last 128). The noise is a function of the
//! seed and the absolute frame index, so overlapping chunks and both channels
//! start from the same noise and repeated runs give the same output.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail, ensure};
use ort::{session::RunOptions, value::TensorRef};
use serde::{Deserialize, Serialize};
use yojin::{
    guard::{MemoryGuard, gib},
    memory::Graph,
    plan::{self, DoesNotFit, Factor},
    runtime::{Backend, Model, Runtime, SessionConfig},
};

use crate::{
    audio::{self, MODEL_RATE, Stereo},
    gpu_safety::ProbeGraph,
    mdxc::manifest_json,
    separate::profile,
    uvr,
};

/// `family` of a converted SAM-Audio model's manifest.
pub const FAMILY: &str = "samAudio";
/// Manifest format this reader understands.
pub const FORMAT: u32 = 1;
/// The default chunk: the length of the clips the model was trained on (about 10 s).
pub const DEFAULT_CHUNK_SECONDS: f64 = 10.0;
/// Cross-fade between consecutive chunks.
pub const DEFAULT_OVERLAP_SECONDS: f64 = 2.0;
/// Upstream's ODE: `{"method": "midpoint", "options": {"step_size": 2 / 32}}`, 16 midpoint steps.
pub const DEFAULT_STEPS: usize = 16;
/// Graph dimension names the planner pins (`tools/convert_sam_audio.py`).
const BATCH_DIM: &str = "batch";
const FRAMES_DIM: &str = "frames";
const SAMPLES_DIM: &str = "samples";
const TOKENS_DIM: &str = "tokens";

/// SAM-Audio settings (the converter's prompts are fixed; these are per run).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SamOptions {
    /// Midpoint ODE steps (two model runs each); upstream 16. Fewer is faster and rougher.
    pub steps: usize,
    /// Chunk length, seconds.
    pub chunk_seconds: f64,
    /// Cross-fade between chunks, seconds (less than the chunk).
    pub overlap_seconds: f64,
    /// Seed of the initial noise.
    pub seed: u64,
    /// Separate the mono downmix, as upstream does (half the work; the stems are mono).
    pub mono: bool,
}

impl Default for SamOptions {
    fn default() -> Self {
        Self { steps: DEFAULT_STEPS, chunk_seconds: DEFAULT_CHUNK_SECONDS, overlap_seconds: DEFAULT_OVERLAP_SECONDS, seed: 0, mono: false }
    }
}

impl SamOptions {
    pub fn validate(&self) -> Result<()> {
        ensure!((1..=256).contains(&self.steps), "SAM-Audio steps must be 1..=256, got {}", self.steps);
        ensure!(
            self.chunk_seconds.is_finite() && (1.0..=300.0).contains(&self.chunk_seconds),
            "SAM-Audio chunk must be 1–300 s, got {}",
            self.chunk_seconds
        );
        ensure!(
            self.overlap_seconds.is_finite() && self.overlap_seconds >= 0.0 && self.overlap_seconds < self.chunk_seconds,
            "SAM-Audio overlap must be at least 0 s and shorter than the chunk ({} s), got {}",
            self.chunk_seconds,
            self.overlap_seconds
        );
        Ok(())
    }
}

/// `manifest.json` of a SAM-Audio export (format [`FORMAT`]).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub format: u32,
    pub family: String,
    pub source: ManifestSource,
    /// Codec rate (48000).
    pub sample_rate: u32,
    /// Codec hop, samples per feature frame (1920).
    pub hop: usize,
    /// Codec feature channels (128); the vector field has twice as many (target, residual).
    pub feature_dim: usize,
    /// Text feature channels (T5-base: 768).
    pub text_dim: usize,
    /// Bits of the decoder's watermark message (16).
    pub watermark_bits: usize,
    /// Longest chunk the transformer's rotary table covers, frames.
    pub max_frames: usize,
    /// "fp32" or "fp16" (the graphs' weights and arithmetic; inputs and outputs are fp32 either way).
    pub precision: String,
    /// Backends that can run the graphs (fp16 graphs: the GPU backends).
    pub backends: Vec<Backend>,
    pub graphs: ManifestGraphs,
    /// `prompts.f32`: every prompt's T5 features, `[tokens, text_dim]` f32 little-endian, one after another.
    pub text_features: String,
    pub prompts: Vec<Prompt>,
    /// The SAM License copy the export carries (the weights' licence; redistribution must include it).
    pub license: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestSource {
    /// Hugging Face id or folder of the checkpoint (e.g. `facebook/sam-audio-large`).
    pub model: String,
    /// The export's model name (the checkpoint's last path part), the catalog's model name.
    pub file: String,
    /// Tail MD5 of `checkpoint.pt` (UVR's model hash rule).
    pub hash: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestGraphs {
    pub encode: ManifestGraph,
    pub dit: ManifestGraph,
    pub decode: ManifestGraph,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestGraph {
    pub onnx: String,
    /// External data files next to the graph (large graphs), loaded with it.
    #[serde(default)]
    pub data: Vec<String>,
    /// Bytes of the graph and its data files.
    pub weights: u64,
}

impl ManifestGraph {
    fn files(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.onnx.as_str()).chain(self.data.iter().map(String::as_str))
    }
}

/// One text prompt: its stem name (file tag) and its rows in `prompts.f32`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Prompt {
    /// Stem name, e.g. "Vocals"; the residual is [`uvr::secondary_stem`] of it ("Instrumental", "No Drums").
    pub stem: String,
    /// The text the model was given, e.g. "vocals".
    pub text: String,
    /// First row in `prompts.f32`.
    pub offset: usize,
    /// T5 tokens (rows).
    pub tokens: usize,
}

impl Manifest {
    pub fn read(dir: &Path) -> Result<Self> {
        let (path, v) = manifest_json(dir, Some(FAMILY), FORMAT..=FORMAT, "re-export it with tools/convert_sam_audio.py")?;
        let m: Manifest = serde_json::from_value(v).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(m.hop > 0 && m.feature_dim > 0 && m.text_dim > 0 && m.sample_rate > 0, "{}: empty codec geometry", path.display());
        ensure!(!m.prompts.is_empty(), "{}: no prompts", path.display());
        ensure!(!m.backends.is_empty(), "{}: no backends", path.display());
        for p in &m.prompts {
            ensure!(p.tokens > 0, "{}: prompt {:?} has no tokens", path.display(), p.text);
            ensure!(!p.stem.is_empty(), "{}: prompt {:?} has no stem name", path.display(), p.text);
        }
        Ok(m)
    }

    /// Stem names, in prompt order.
    pub fn stems(&self) -> Vec<String> {
        self.prompts.iter().map(|p| p.stem.clone()).collect()
    }

    /// Every file the export runs (graphs, their data, the prompt features); one set for every backend.
    pub fn files(&self) -> Vec<String> {
        let g = &self.graphs;
        let mut files: Vec<String> = [&g.encode, &g.dit, &g.decode].into_iter().flat_map(ManifestGraph::files).map(str::to_owned).collect();
        files.push(self.text_features.clone());
        files
    }

    /// The three graphs on one second of one channel, for `gpu-safety prove` (proofs do not depend on sizes).
    pub fn probe_graphs(&self) -> Vec<ProbeGraph> {
        let frames = (self.sample_rate as usize).div_ceil(self.hop);
        let graph = |g: &ManifestGraph, dims: &[(&str, usize)]| ProbeGraph {
            file: g.onnx.clone(),
            dims: std::iter::once((BATCH_DIM, 1)).chain(dims.iter().copied()).map(|(n, v)| (n.to_owned(), v as i64)).collect(),
            dml_graph_fusion: true,
        };
        vec![
            graph(&self.graphs.encode, &[(SAMPLES_DIM, frames * self.hop)]),
            graph(&self.graphs.dit, &[(FRAMES_DIM, frames), (TOKENS_DIM, self.prompts[0].tokens)]),
            graph(&self.graphs.decode, &[(FRAMES_DIM, frames)]),
        ]
    }

    /// Precision as bits (32 or 16): the catalog orders a model's exports by it.
    pub fn bits(&self) -> usize {
        if self.precision == "fp16" { 16 } else { 32 }
    }
}

/// A separated prompt: the target stem and the mix without it, each with its file tag.
pub struct SamStem {
    pub stem: String,
    pub target: Stereo,
    pub residual_stem: String,
    pub residual: Stereo,
}

/// The pool factor over the graphs' peak live memory. Not measured yet for these graphs: MDX-Net's
/// (`mdx::pool_factor`), which holds the most of the families measured so far.
fn pool_factor(backend: Backend, dml_fused: bool) -> Factor {
    match backend {
        Backend::Cpu => Factor::new(10, 1),
        Backend::Webgpu => Factor::new(5, 1),
        Backend::Directml if !dml_fused => Factor::new(9, 2),
        Backend::Directml => Factor::new(4, 1),
    }
}

/// A converted SAM-Audio model, loaded.
pub struct SamAudioModel {
    pub manifest: Manifest,
    encode: Model,
    dit: Model,
    decode: Model,
    /// Every prompt's T5 features, `[tokens, text_dim]`, in prompt order.
    text: Vec<Vec<f32>>,
    /// Channels per vector-field run (1 or 2), as the plan allows.
    pub batch: usize,
    /// The chunk length the plan was made for, frames.
    pub chunk_frames: usize,
    /// The memory bound the plan was made with, bytes.
    pub estimate: u64,
    /// Time the last [`separate`](Self::separate) spent inside the model, seconds.
    pub inference_seconds: f64,
}

impl SamAudioModel {
    /// Loads the export in `dir`, planned for `budget` bytes with chunks of `opts.chunk_seconds`:
    /// two channels per vector-field run when the bound allows, else one; refuses before loading
    /// ([`DoesNotFit`]) when one does not fit.
    pub fn load(rt: &Runtime, dir: &Path, cfg: &SessionConfig, guard: &MemoryGuard, budget: u64, opts: &SamOptions) -> Result<Self> {
        opts.validate()?;
        let manifest = Manifest::read(dir)?;
        let m = &manifest;
        ensure!(
            m.backends.contains(&cfg.backend),
            "{}: this {} export runs on {} only; convert it with --precision fp32 for {}",
            dir.display(),
            m.precision,
            m.backends.iter().map(|b| b.label()).collect::<Vec<_>>().join(", "),
            cfg.backend.label()
        );
        let chunk_frames = chunk_frames(m, opts.chunk_seconds);
        ensure!(
            chunk_frames <= m.max_frames,
            "SAM-Audio chunks can be at most {:.0} s",
            m.max_frames as f64 * m.hop as f64 / f64::from(m.sample_rate)
        );
        let tokens = m.prompts.iter().map(|p| p.tokens).max().expect("prompts checked");
        let path = |f: &str| dir.join(f);
        let graphs = [&m.graphs.encode, &m.graphs.dit, &m.graphs.decode].map(|g| Graph::read(&path(&g.onnx)));
        let [encode_g, dit_g, decode_g] = graphs;
        let (encode_g, dit_g, decode_g) = (encode_g?, dit_g?, decode_g?);
        let weights = m.graphs.encode.weights + m.graphs.dit.weights + m.graphs.decode.weights;
        let factor = pool_factor(cfg.backend, cfg.dml_graph_fusion);
        let frames = chunk_frames as i64;
        let samples = (chunk_frames * m.hop) as i64;
        // Every session holds its own pool: the bound adds them.
        let bound = |batch: usize| -> Result<u64> {
            let b = batch as i64;
            let live = encode_g.peak_live(&[(BATCH_DIM, 1), (SAMPLES_DIM, samples)])?
                + dit_g.peak_live(&[(BATCH_DIM, b), (FRAMES_DIM, frames), (TOKENS_DIM, tokens as i64)])?
                + decode_g.peak_live(&[(BATCH_DIM, 1), (FRAMES_DIM, frames)])?;
            Ok(plan::bound(cfg.backend, weights, live, factor))
        };
        let rows = if opts.mono { 1 } else { 2 };
        let Some((batch, estimate)) = plan::largest_fitting(rows, budget, bound)? else {
            let need = anyhow!(
                "SAM-Audio needs {} for {} s chunks even one channel at a time; only {} is available \
                 (shorter chunks or a smaller model need less)",
                gib(bound(1)?),
                opts.chunk_seconds,
                gib(budget)
            );
            return Err(need.context(DoesNotFit(dir.to_owned())));
        };
        let mut cfg = crate::gpu_safety::for_export(cfg, dir)?;
        // Fixed per export: the batch of the vector field. Frames, samples and tokens vary (the last
        // chunk of a short file, each prompt's length).
        let mut dit_cfg = cfg.clone();
        dit_cfg.dimension_overrides.retain(|(n, _)| n != BATCH_DIM);
        dit_cfg.dimension_overrides.push((BATCH_DIM.to_owned(), batch as i64));
        cfg.dimension_overrides.retain(|(n, _)| n != BATCH_DIM);
        cfg.dimension_overrides.push((BATCH_DIM.to_owned(), 1));
        let models = [(path(&m.graphs.encode.onnx), cfg.clone()), (path(&m.graphs.dit.onnx), dit_cfg), (path(&m.graphs.decode.onnx), cfg)];
        let [encode, dit, decode]: [Model; 3] =
            rt.sessions(&models, 3, &|| guard.check())?.try_into().map_err(|_| anyhow!("expected three sessions"))?;
        let text = read_text(&path(&m.text_features), m)?;
        Ok(Self { manifest, encode, dit, decode, text, batch, chunk_frames, estimate, inference_seconds: 0.0 })
    }

    /// The prompts `stem` selects (one by stem name, or every prompt for `None`).
    fn selected(&self, stem: Option<&str>) -> Result<Vec<usize>> {
        let prompts = &self.manifest.prompts;
        match stem {
            None => Ok((0..prompts.len()).collect()),
            Some(s) => {
                let i = prompts.iter().position(|p| p.stem.eq_ignore_ascii_case(s)).with_context(|| {
                    format!("{} has no {s} prompt (it has {})", self.manifest.source.file, self.manifest.stems().join(", "))
                })?;
                Ok(vec![i])
            }
        }
    }

    /// Model runs (progress steps) [`separate`](Self::separate) makes for `len` samples at `rate`.
    pub fn runs(&self, len: usize, rate: u32, stem: Option<&str>, opts: &SamOptions) -> Result<usize> {
        let m = &self.manifest;
        let frames = padded_len(resampled_len(len, rate, m.sample_rate), m.hop) / m.hop;
        let layout = Layout::new(frames, chunk_frames(m, opts.chunk_seconds), overlap_frames(m, opts));
        let rows: usize = if opts.mono { 1 } else { 2 };
        let prompts = self.selected(stem)?.len();
        let per_prompt = rows.div_ceil(self.batch) * 2 * opts.steps + 2 * rows;
        Ok(layout.chunks.len() * (rows + prompts * per_prompt))
    }

    /// Separates `native` (stereo at `rate`) into each selected prompt's target and residual,
    /// returned at 44.1 kHz with `len` samples (the job's mix length). Every model run uses `run`
    /// (the job's [`MemoryGuard`] options); `progress` is called after each.
    #[allow(clippy::too_many_arguments)]
    pub fn separate(
        &mut self,
        native: &Stereo,
        rate: u32,
        len: usize,
        stem: Option<&str>,
        opts: &SamOptions,
        run: &RunOptions,
        progress: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<SamStem>> {
        opts.validate()?;
        ensure!(!native.is_empty(), "no audio");
        let selected = self.selected(stem)?;
        let m = self.manifest.clone();
        let (hop, sr) = (m.hop, m.sample_rate);
        // 48 kHz rows: the two channels, or upstream's mono downmix (`wav.mean(0)`).
        let input = if rate == sr { native.clone() } else { audio::resample(native, rate, sr)? };
        let rows: Vec<Vec<f32>> =
            if opts.mono { vec![input.l.iter().zip(&input.r).map(|(a, b)| (a + b) * 0.5).collect()] } else { vec![input.l, input.r] };
        let n = rows[0].len();
        let padded = padded_len(n, hop);
        let rows: Vec<Vec<f32>> = rows.iter().map(|r| pad_to_hop(r, padded)).collect();
        let frames = padded / hop;
        let layout = Layout::new(frames, chunk_frames(&m, opts.chunk_seconds), overlap_frames(&m, opts));
        let mut inference = 0.0;
        // Per selected prompt: target and residual of every row, 48 kHz, overlap-added.
        let mut acc: Vec<[Vec<Vec<f32>>; 2]> =
            selected.iter().map(|_| [vec![vec![0.0; padded]; rows.len()], vec![vec![0.0; padded]; rows.len()]]).collect();
        let mut weight = vec![0.0f32; padded];
        let c = m.feature_dim;
        for (k, &(start, end)) in layout.chunks.iter().enumerate() {
            let t = end - start;
            // Codec features of each row: [t, c].
            let mut feats: Vec<Vec<f32>> = Vec::with_capacity(rows.len());
            for row in &rows {
                let wav = &row[start * hop..end * hop];
                let f =
                    timed(&mut inference, || run_one(&mut self.encode, "wav", &[1, 1, wav.len()], wav, run, "SAM-Audio codec encoder"))?;
                ensure!(f.len() == t * c, "codec encoder returned {} values for {t} frames of {c}", f.len());
                feats.push(f);
                progress()?;
            }
            let noise = noise(opts.seed, start, t, 2 * c);
            let w = layout.weights(k, hop);
            for (wi, &cell) in w.iter().enumerate() {
                weight[start * hop + wi] += cell;
            }
            for (si, &p) in selected.iter().enumerate() {
                let text = &self.text[p];
                let tokens = m.prompts[p].tokens;
                for group in (0..rows.len()).collect::<Vec<_>>().chunks(self.batch) {
                    let b = group.len();
                    let features: Vec<f32> = group.iter().flat_map(|&r| feats[r].iter().copied()).collect();
                    let mut y: Vec<f32> = (0..b).flat_map(|_| noise.iter().copied()).collect();
                    let dit = &mut self.dit;
                    let shape = [b, t, 2 * c];
                    midpoint(&mut y, opts.steps, &mut |time, x| {
                        let v = timed(&mut inference, || run_dit(dit, shape, x, &features, text, [1, tokens, m.text_dim], time, run))?;
                        progress()?;
                        Ok(v)
                    })?;
                    // Rows of [t, 2c]: the first c channels are the target, the rest the residual.
                    for (gi, &r) in group.iter().enumerate() {
                        let rows_y = &y[gi * t * 2 * c..(gi + 1) * t * 2 * c];
                        for (part, dst) in acc[si].iter_mut().enumerate() {
                            let f: Vec<f32> =
                                rows_y.chunks_exact(2 * c).flat_map(|fr| fr[part * c..(part + 1) * c].iter().copied()).collect();
                            let message = watermark(opts.seed, start, si, r, part, m.watermark_bits);
                            let wav = timed(&mut inference, || run_decode(&mut self.decode, t, c, &f, &message, run))?;
                            ensure!(wav.len() >= t * hop, "codec decoder returned {} samples for {t} frames", wav.len());
                            let ola = profile::span("sam.ola");
                            for ((d, v), w) in dst[r][start * hop..end * hop].iter_mut().zip(&wav).zip(&w) {
                                *d += v * w;
                            }
                            drop(ola);
                            progress()?;
                        }
                    }
                }
            }
        }
        self.inference_seconds = inference;
        // Back to 44.1 kHz, the job's length.
        let mut out = Vec::with_capacity(selected.len());
        for (si, &p) in selected.iter().enumerate() {
            let [target, residual] = std::mem::take(&mut acc[si]);
            let finish = |rows: Vec<Vec<f32>>| -> Result<Stereo> {
                let mut rows: Vec<Vec<f32>> = rows
                    .into_iter()
                    .map(|r| r[..n].iter().zip(&weight[..n]).map(|(v, w)| if *w > 0.0 { v / w } else { 0.0 }).collect())
                    .collect();
                let stereo = if rows.len() == 1 {
                    let l = rows.pop().expect("one row");
                    Stereo { r: l.clone(), l }
                } else {
                    let r = rows.pop().expect("two rows");
                    Stereo { l: rows.pop().expect("two rows"), r }
                };
                let mut s = if sr == MODEL_RATE { stereo } else { audio::resample(&stereo, sr, MODEL_RATE)? };
                for ch in s.channels_mut() {
                    ch.resize(len, 0.0);
                }
                Ok(s)
            };
            let stem = m.prompts[p].stem.clone();
            out.push(SamStem { residual_stem: uvr::secondary_stem(&stem), stem, target: finish(target)?, residual: finish(residual)? });
        }
        Ok(out)
    }
}

/// The model folder's text features, split per prompt.
fn read_text(path: &PathBuf, m: &Manifest) -> Result<Vec<Vec<f32>>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ensure!(bytes.len().is_multiple_of(4), "{}: not f32 data", path.display());
    let all: Vec<f32> = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    m.prompts
        .iter()
        .map(|p| {
            let (from, to) = (p.offset * m.text_dim, (p.offset + p.tokens) * m.text_dim);
            all.get(from..to).map(<[f32]>::to_vec).with_context(|| format!("{}: prompt {:?} is past the end", path.display(), p.text))
        })
        .collect()
}

fn timed<T>(acc: &mut f64, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let t = std::time::Instant::now();
    let r = f();
    *acc += t.elapsed().as_secs_f64();
    r
}

/// One run of a one-input, one-output graph: its output values.
fn run_one(session: &mut Model, input: &str, shape: &[usize], data: &[f32], run: &RunOptions, what: &str) -> Result<Vec<f32>> {
    let tensor = TensorRef::from_array_view((shape.to_vec(), data))?;
    let mut span = profile::span("ort.run");
    let outputs = session.run(ort::inputs![input => tensor], run).with_context(|| format!("{what} inference"))?;
    span.bytes(size_of_val(data));
    drop(span);
    let (_, result) = outputs[0].try_extract_tensor::<f32>().with_context(|| format!("{what} output"))?;
    Ok(result.to_vec())
}

/// The codec decoder on `[1, t, c]` features with the watermark `message`.
fn run_decode(session: &mut Model, t: usize, c: usize, features: &[f32], message: &[f32], run: &RunOptions) -> Result<Vec<f32>> {
    let inputs = ort::inputs![
        "features" => TensorRef::from_array_view(([1usize, t, c], features))?,
        "message" => TensorRef::from_array_view(([1usize, message.len()], message))?,
    ];
    let mut span = profile::span("ort.run");
    let outputs = session.run(inputs, run).context("SAM-Audio codec decoder inference")?;
    span.bytes(size_of_val(features));
    drop(span);
    let (_, wav) = outputs[0].try_extract_tensor::<f32>().context("SAM-Audio codec decoder output")?;
    Ok(wav.to_vec())
}

/// The watermark message (0/1 bits) of one decode: a function of the seed, the chunk's first frame,
/// the prompt, the channel and target/residual.
fn watermark(seed: u64, start: usize, prompt: usize, row: usize, part: usize, bits: usize) -> Vec<f32> {
    let key = splitmix64(seed ^ 0x5741_5445_524d_4b00) ^ ((start as u64) << 24 | (prompt as u64) << 8 | (row as u64) << 4 | part as u64);
    let word = splitmix64(key);
    (0..bits).map(|i| ((word >> (i % 64)) & 1) as f32).collect()
}

/// One evaluation of the vector field at `time`.
#[allow(clippy::too_many_arguments)]
fn run_dit(
    session: &mut Model,
    shape: [usize; 3],
    noisy: &[f32],
    features: &[f32],
    text: &[f32],
    text_shape: [usize; 3],
    time: f32,
    run: &RunOptions,
) -> Result<Vec<f32>> {
    let [b, t, c2] = shape;
    let inputs = ort::inputs![
        "noisy" => TensorRef::from_array_view((shape, noisy))?,
        "features" => TensorRef::from_array_view(([b, t, c2 / 2], features))?,
        "text" => TensorRef::from_array_view((text_shape, text))?,
        "time" => TensorRef::from_array_view(([1usize], std::slice::from_ref(&time)))?,
    ];
    let mut span = profile::span("ort.run");
    let outputs = session.run(inputs, run).context("SAM-Audio vector field inference")?;
    span.bytes(size_of_val(noisy) * 2);
    drop(span);
    let (_, v) = outputs[0].try_extract_tensor::<f32>().context("SAM-Audio vector field output")?;
    ensure!(v.len() == noisy.len(), "the vector field returned {} values, expected {}", v.len(), noisy.len());
    Ok(v.to_vec())
}

/// `torchdiffeq.odeint(method="midpoint")` from t = 0 to 1 in `steps` equal steps:
/// `y += dt · f(t + dt/2, y + dt/2 · f(t, y))`.
/// The vector field: velocity at time `t` and state `y`.
type Field<'a> = dyn FnMut(f32, &[f32]) -> Result<Vec<f32>> + 'a;

fn midpoint(y: &mut [f32], steps: usize, f: &mut Field) -> Result<()> {
    let dt = 1.0 / steps as f32;
    let mut mid = vec![0.0f32; y.len()];
    for k in 0..steps {
        let t = k as f32 * dt;
        let k1 = f(t, y)?;
        for ((m, y), k1) in mid.iter_mut().zip(y.iter()).zip(&k1) {
            *m = y + 0.5 * dt * k1;
        }
        let k2 = f(t + 0.5 * dt, &mid)?;
        for (y, k2) in y.iter_mut().zip(&k2) {
            *y += dt * k2;
        }
    }
    Ok(())
}

/// Standard normal noise `[frames, channels]` for frames `start..start + frames`: a function of
/// the seed and each value's absolute frame and channel (splitmix64, Box–Muller).
fn noise(seed: u64, start: usize, frames: usize, channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * channels);
    for f in start..start + frames {
        for c in 0..channels {
            let key = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((f as u64) << 16 | c as u64);
            let a = splitmix64(key);
            let b = splitmix64(a);
            // (0, 1]: never log(0)
            let u1 = ((a >> 11) as f64 + 1.0) / (1u64 << 53) as f64;
            let u2 = (b >> 11) as f64 / (1u64 << 53) as f64;
            out.push(((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32);
        }
    }
    out
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Chunk length in frames for `seconds`.
fn chunk_frames(m: &Manifest, seconds: f64) -> usize {
    ((seconds * f64::from(m.sample_rate) / m.hop as f64).round() as usize).max(1)
}

fn overlap_frames(m: &Manifest, opts: &SamOptions) -> usize {
    (opts.overlap_seconds * f64::from(m.sample_rate) / m.hop as f64).round() as usize
}

/// `len` samples at `from` resampled to `to` (`audio::resample`'s length: `ceil(len * to / from)`).
fn resampled_len(len: usize, from: u32, to: u32) -> usize {
    if from == to { len } else { (len as u64 * u64::from(to)).div_ceil(u64::from(from)) as usize }
}

/// `len` rounded up to whole hops (at least one).
fn padded_len(len: usize, hop: usize) -> usize {
    len.max(1).div_ceil(hop) * hop
}

/// `DACVAEEncoder._pad`: `F.pad(wav, (0, hop - len % hop), "reflect")`; zeros where the input is
/// too short to reflect.
fn pad_to_hop(x: &[f32], to: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(to);
    out.extend_from_slice(x);
    let pad = to - n;
    if pad > 0 && n > pad {
        out.extend((1..=pad).map(|k| x[n - 1 - k]));
    } else {
        out.resize(to, 0.0);
    }
    out
}

/// Chunks over the file's frames: `(start, end)`, each `chunk` frames long (one shorter chunk when
/// the file is), consecutive starts `chunk - overlap` apart, the last aligned to the end.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Layout {
    chunks: Vec<(usize, usize)>,
}

impl Layout {
    fn new(frames: usize, chunk: usize, overlap: usize) -> Self {
        if frames <= chunk {
            return Self { chunks: vec![(0, frames)] };
        }
        let step = chunk - overlap.min(chunk - 1);
        let mut chunks = Vec::new();
        let mut start = 0;
        while start + chunk < frames {
            chunks.push((start, start + chunk));
            start += step;
        }
        chunks.push((frames - chunk, frames));
        Self { chunks }
    }

    /// Sample weights of chunk `k` (`hop` samples per frame): linear ramps over the samples it
    /// shares with the previous and the next chunk, 1 elsewhere. Two overlapping ramps sum to 1;
    /// [`SamAudioModel::separate`] divides by the summed weights, so deeper overlaps add up too.
    fn weights(&self, k: usize, hop: usize) -> Vec<f32> {
        let (start, end) = self.chunks[k];
        let len = (end - start) * hop;
        let mut w = vec![1.0f32; len];
        if k > 0 {
            let shared = (self.chunks[k - 1].1 - start) * hop;
            for (i, v) in w.iter_mut().take(shared).enumerate() {
                *v *= (i as f32 + 0.5) / shared as f32;
            }
        }
        if let Some(&(next, _)) = self.chunks.get(k + 1) {
            let shared = (end - next) * hop;
            for (i, v) in w.iter_mut().skip(len - shared).enumerate() {
                *v *= 1.0 - (i as f32 + 0.5) / shared as f32;
            }
        }
        w
    }
}

/// Bails when `stem` names no prompt of the export in `dir` (a quick check before a job runs).
pub fn check_stem(dir: &Path, stem: &str) -> Result<()> {
    let m = Manifest::read(dir)?;
    if !m.prompts.iter().any(|p| p.stem.eq_ignore_ascii_case(stem)) {
        bail!("{} has no {stem} prompt (it has {})", m.source.file, m.stems().join(", "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sam_layout_covers_every_frame() {
        for (frames, chunk, overlap) in [(1000, 250, 50), (251, 250, 50), (250, 250, 50), (100, 250, 50), (777, 250, 0), (600, 250, 249)] {
            let l = Layout::new(frames, chunk, overlap);
            assert_eq!(l.chunks.first().unwrap().0, 0);
            assert_eq!(l.chunks.last().unwrap().1, frames);
            assert!(l.chunks.iter().all(|&(s, e)| e - s == chunk.min(frames)), "{l:?}");
            let hop = 4;
            let mut sum = vec![0.0f32; frames * hop];
            for k in 0..l.chunks.len() {
                let s = l.chunks[k].0 * hop;
                for (i, w) in l.weights(k, hop).into_iter().enumerate() {
                    sum[s + i] += w;
                }
            }
            // Where at most two chunks meet, the ramps sum to 1; deeper overlaps are normalized by
            // the summed weight, which only has to be positive.
            for (i, v) in sum.iter().enumerate() {
                if overlap <= chunk / 2 {
                    assert!((v - 1.0).abs() < 1e-5, "frames {frames} chunk {chunk} overlap {overlap}: sample {i} weight {v}");
                } else {
                    assert!(*v > 0.0, "frames {frames} chunk {chunk} overlap {overlap}: sample {i} weight {v}");
                }
            }
        }
    }

    /// The midpoint rule on y' = -y from 1: (1 - h + h²/2)^n.
    #[test]
    fn sam_midpoint_matches_the_rule() {
        let mut y = vec![1.0f32, 2.0];
        midpoint(&mut y, 16, &mut |_, x| Ok(x.iter().map(|v| -v).collect())).unwrap();
        let h = 1.0f64 / 16.0;
        let want = (1.0 - h + h * h / 2.0).powi(16);
        assert!((f64::from(y[0]) - want).abs() < 1e-6, "{} vs {want}", y[0]);
        assert!((f64::from(y[1]) - 2.0 * want).abs() < 1e-6);
        // t enters as t and t + dt/2 per step
        let mut times = Vec::new();
        let mut z = vec![0.0f32];
        midpoint(&mut z, 4, &mut |t, x| {
            times.push(t);
            Ok(x.to_vec())
        })
        .unwrap();
        assert_eq!(times, [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875]);
    }

    #[test]
    fn sam_noise_is_deterministic_per_frame() {
        let a = noise(7, 100, 50, 256);
        let b = noise(7, 120, 30, 256);
        assert_eq!(a[20 * 256..], b[..]);
        assert_ne!(noise(8, 100, 1, 256), a[..256]);
        let all = noise(1, 0, 400, 256);
        let n = all.len() as f64;
        let mean = all.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = all.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
        assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.02, "mean {mean} var {var}");
    }

    #[test]
    fn sam_pad_reflects_like_torch() {
        // F.pad([1, 2, 3, 4, 5], (0, 3), "reflect") = [1, 2, 3, 4, 5, 4, 3, 2]
        assert_eq!(pad_to_hop(&[1.0, 2.0, 3.0, 4.0, 5.0], 8), [1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0]);
        assert_eq!(pad_to_hop(&[1.0, 2.0], 8), [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(padded_len(0, 1920), 1920);
        assert_eq!(padded_len(1921, 1920), 3840);
        assert_eq!(resampled_len(44_100, 44_100, 48_000), 48_000);
    }
}
