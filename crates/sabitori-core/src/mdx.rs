//! MDX-Net (UVR `SeperateMDX`): chunked STFT → ONNX model → iSTFT with
//! Hann-weighted overlap-add, then `compensate`. Ported from UVR's
//! `separate.py` (`demix`, `run_model`) and `lib_v5/tfc_tdf_v3.py` (`STFT`).
//!
//! The chunks flow through three threads joined by bounded channels: the
//! STFT of the next batch and the iSTFT of the previous one run while the
//! model runs the current one. Channel depth bounds memory.

use std::{
    path::{Path, PathBuf},
    sync::mpsc::{channel, sync_channel},
    thread,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use ort::{session::RunOptions, value::TensorRef};
use realfft::num_complex::Complex32;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use yojin::{
    guard::gib,
    memory::Graph,
    plan::{self, DoesNotFit, Factor},
    runtime::{Backend, Model, Runtime, SessionConfig},
};

use crate::{
    audio::Stereo,
    separate::profile,
    stft::{Pad, Stft},
    uvr,
};

/// UVR's fixed MDX-Net hop.
const HOP: usize = 1024;
/// Free batch dimension of UVR's MDX-Net exports.
pub(crate) const BATCH_DIM: &str = "batch_size";
/// Batches queued between pipeline stages.
const PIPELINE_DEPTH: usize = 2;

/// `family` of an MDX-Net package's manifest.
pub const FAMILY: &str = "mdxNet";
/// [`Package::format`] this build reads.
pub const FORMAT: u32 = 1;
/// The packaged graph's file name.
pub const ONNX: &str = "model.onnx";

/// An MDX-Net package (`<name>-mdx/`): UVR's `.onnx`, byte for byte, and its `manifest.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Package {
    pub format: u32,
    pub family: String,
    pub source: Source,
    /// The graph's file name in the package.
    pub onnx: String,
    /// UVR's model data entry of the source `.onnx`, verbatim; holds the MDX parameters.
    pub uvr_data: Map<String, Value>,
}

/// The UVR model a package holds.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Source {
    pub file: String,
    /// UVR's tail MD5 ([`uvr::model_hash`]).
    pub hash: String,
}

impl Package {
    /// The package in `dir`; fails unless its `uvrData` carries the MDX parameters.
    pub fn read(dir: &Path) -> Result<Self> {
        let (path, v) = crate::mdxc::manifest_json(
            dir,
            Some(FAMILY),
            FORMAT..=FORMAT,
            "package it again (sabitori-cli package-mdx) or download it again",
        )?;
        let p: Self = serde_json::from_value(v).with_context(|| format!("parsing {}", path.display()))?;
        p.params().with_context(|| format!("{}", path.display()))?;
        Ok(p)
    }

    pub fn params(&self) -> Result<MdxParams> {
        MdxParams::from_uvr(&self.uvr_data)
    }

    pub fn onnx_path(&self, dir: &Path) -> PathBuf {
        dir.join(&self.onnx)
    }
}

/// Model parameters from UVR's `model_data.json`.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MdxParams {
    pub n_fft: usize,
    pub dim_f: usize,
    pub dim_t: usize,
    pub compensate: f32,
    pub primary_stem: String,
    pub is_karaoke: bool,
}

impl MdxParams {
    pub fn from_uvr(map: &Map<String, Value>) -> Result<Self> {
        let int = |k: &str| map.get(k).and_then(Value::as_u64).with_context(|| format!("model data lacks {k}"));
        Ok(Self {
            n_fft: int("mdx_n_fft_scale_set")? as usize,
            dim_f: int("mdx_dim_f_set")? as usize,
            dim_t: 1usize << int("mdx_dim_t_set")?,
            compensate: map.get("compensate").and_then(Value::as_f64).context("model data lacks compensate")? as f32,
            primary_stem: map.get("primary_stem").and_then(Value::as_str).context("model data lacks primary_stem")?.to_owned(),
            is_karaoke: map.get("is_karaoke").and_then(Value::as_bool).unwrap_or(false),
        })
    }

    pub fn secondary_stem(&self) -> String {
        uvr::secondary_stem(&self.primary_stem)
    }
}

/// Separation options, named as in UVR's MDX-Net settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MdxOptions {
    /// Fraction of each chunk shared with the next; `None` is UVR's "Default"
    /// (chunks overlap by `n_fft` samples).
    pub overlap: Option<f32>,
    /// Chunks per model run. Changes speed and memory, never the result.
    pub batch: usize,
    /// UVR "Denoise Output: Standard": average `model(x)` and `-model(-x)`; two runs per chunk.
    pub denoise: bool,
    /// Overrides the model's volume compensation.
    pub compensate: Option<f32>,
    /// UVR "Spectral Inversion": derive the secondary stem in the spectrogram
    /// instead of subtracting waveforms.
    pub invert_spec: bool,
}

impl Default for MdxOptions {
    fn default() -> Self {
        Self { overlap: None, batch: 1, denoise: false, compensate: None, invert_spec: false }
    }
}

pub struct MdxModel {
    session: Model,
    input: String,
    stft: Stft,
    pub params: MdxParams,
    pub hash: String,
    /// Chunks per model run: the asked batch, or the largest smaller one whose bound fits.
    pub batch: usize,
    /// The model's memory bound at `batch`, bytes ([`MdxModel::bound`]).
    pub estimate: u64,
    /// Time the last [`demix`](Self::demix) spent inside the model, seconds.
    pub inference_seconds: f64,
}

/// What a backend's allocator holds over an MDX-Net graph's peak live memory
/// ([`Graph::peak_live`]), as a ratio. Measured on seven UVR
/// models (dim_f 2048-3072, dim_t 256-512, 28-64 MB of weights) at batch 1-4:
/// DirectML grows in power-of-two steps (Kim_Vocal_2 batch 3 holds what batch 4
/// does, 4.3 GiB), at most 3.3x the peak live memory over the base and weights
/// (UVR_MDXNET_KARA_2 batch 4, kuielab_a_vocals batch 3); a step's top stays
/// under 4x. DirectML without graph fusion: up to 3.7x (Kim_Vocal_2 batch 4,
/// 6.75 GiB). WebGPU's buffer cache: up to 4.05x (Kim_Vocal_2 batch 2,
/// 4.23 GiB; tensors past the cache's buckets are not reused within a run).
/// CPU: ONNX Runtime's arena grows in power-of-two regions, so the private
/// commit a run adds (peak minus the commit right before the load) is not
/// monotonic in the batch: Kim_Vocal_2 adds 4.26 GiB at batch 1, 7.39 GiB at
/// batch 2, 4.29 GiB at batch 3; up to 10.1x the peak live memory (Kim_Vocal_2
/// batch 1). 10x keeps every measured run's commit + 10% under the bound.
fn pool_factor(backend: Backend, dml_fused: bool) -> Factor {
    match backend {
        Backend::Cpu => Factor::new(10, 1),
        Backend::Webgpu => Factor::new(5, 1),
        Backend::Directml if !dml_fused => Factor::new(9, 2),
        Backend::Directml => Factor::new(4, 1),
    }
}

impl MdxModel {
    /// Memory bound of `graph` (an MDX-Net file of `weights` bytes) with `batch` chunks per run:
    /// runtime base ([`plan::base_memory`]) + the file's weights + the backend's pool
    /// factor ([`pool_factor`]) x the graph's peak live memory at that batch.
    fn bound(graph: &Graph, weights: u64, cfg: &SessionConfig, batch: usize) -> Result<u64> {
        let live = graph.peak_live(&[(BATCH_DIM, batch as i64)])?;
        Ok(plan::bound(cfg.backend, weights, live, pool_factor(cfg.backend, cfg.dml_graph_fusion)))
    }

    /// Loads the package in `dir` ([`Package`]) with its free batch dimension pinned to the largest
    /// batch up to `batch` whose memory bound ([`MdxModel::bound`]) fits `budget`
    /// bytes; refuses before loading ([`DoesNotFit`]) when even batch 1 does not.
    pub fn load(rt: &Runtime, dir: &Path, cfg: &SessionConfig, batch: usize, budget: u64) -> Result<Self> {
        ensure!(batch >= 1, "batch size must be at least 1");
        let package = Package::read(dir)?;
        let params = package.params()?;
        let path = &package.onnx_path(dir);
        let hash = package.source.hash;
        let graph = Graph::read(path)?;
        let weights = std::fs::metadata(path).with_context(|| format!("{}", path.display()))?.len();
        let Some((batch, estimate)) = plan::largest_fitting(batch, budget, |b| Self::bound(&graph, weights, cfg, b))? else {
            let need = anyhow!(
                "the model needs {} even at batch 1; only {} is available",
                gib(Self::bound(&graph, weights, cfg, 1)?),
                gib(budget)
            );
            return Err(need.context(DoesNotFit(dir.to_owned())));
        };
        let mut cfg = crate::gpu_safety::for_export(cfg, dir)?;
        cfg.dimension_overrides.retain(|(n, _)| n != BATCH_DIM);
        cfg.dimension_overrides.push((BATCH_DIM.to_owned(), batch as i64));
        let session = rt.session(path, &cfg)?;
        let [input] = session.inputs() else { bail!("{}: expected one input", path.display()) };
        let shape: Vec<i64> = input.dtype().tensor_shape().context("model input is not a tensor")?.iter().copied().collect();
        let want = [batch as i64, 4, params.dim_f as i64, params.dim_t as i64];
        ensure!(shape == want, "{}: input shape {shape:?}, but UVR's model data implies {want:?}", path.display());
        let input = input.name().to_owned();
        let stft = Stft::new(params.n_fft, HOP, Pad::Reflect);
        Ok(Self { session, input, stft, params, hash, batch, estimate, inference_seconds: 0.0 })
    }

    fn chunk(&self) -> usize {
        HOP * (self.params.dim_t - 1)
    }

    /// Model runs (progress steps) [`demix`](Self::demix) makes for `len` samples.
    pub fn runs(&self, len: usize, opts: &MdxOptions) -> usize {
        let g = Geometry::new(len, self.params.n_fft, self.chunk(), opts.overlap, self.chunk());
        g.starts.len().div_ceil(self.batch) * if opts.denoise { 2 } else { 1 }
    }

    /// The primary stem of `mix` (UVR `demix`), compensation applied.
    /// `progress()` runs after every model run; an error from it stops the job.
    /// Every model run uses `run` (the job's [`yojin::guard::MemoryGuard`] options).
    pub fn demix(&mut self, mix: &Stereo, opts: &MdxOptions, run: &RunOptions, progress: &mut dyn FnMut() -> Result<()>) -> Result<Stereo> {
        let p = self.params.clone();
        let geometry = Geometry::new(mix.len(), p.n_fft, self.chunk(), opts.overlap, self.chunk());
        let (session, input, denoise) = (&mut self.session, self.input.as_str(), opts.denoise);
        let shape = [self.batch, 4, p.dim_f, p.dim_t];
        let (mut scratch, mut negated) = (Vec::new(), Vec::new());
        let mut inference = 0.0;
        let mut model = |data: &mut Vec<f32>| -> Result<()> {
            let started = std::time::Instant::now();
            if denoise {
                // spec_pred = -model(-spek) * 0.5 + model(spek) * 0.5
                negated.clear();
                negated.extend(data.iter().map(|v| -v));
                run_session(session, input, shape, &negated, &mut scratch, run)?;
                std::mem::swap(&mut negated, &mut scratch);
                progress()?;
                run_session(session, input, shape, data, &mut scratch, run)?;
                for (d, (a, b)) in data.iter_mut().zip(scratch.iter().zip(&negated)) {
                    *d = 0.5 * a - 0.5 * b;
                }
            } else {
                run_session(session, input, shape, data, &mut scratch, run)?;
                std::mem::swap(data, &mut scratch);
            }
            inference += started.elapsed().as_secs_f64();
            progress()
        };
        let source = run_chunks(mix, &geometry, &self.stft, p.dim_f, p.dim_t, self.batch, &mut model);
        self.inference_seconds = inference;
        let mut source = source?;
        let compensate = opts.compensate.unwrap_or(p.compensate);
        for ch in source.channels_mut() {
            ch.iter_mut().for_each(|v| *v *= compensate);
        }
        Ok(source)
    }

    /// The mix as the model sees it: through the STFT with bins above `dim_f`
    /// (and 0–2) removed, then back (UVR `demix(..., is_match_mix=True)`).
    /// Spectral inversion subtracts the stem from this, so both share the cut-off.
    pub fn band_limited_mix(&self, mix: &Stereo) -> Result<Stereo> {
        let p = &self.params;
        let geometry = Geometry::new(mix.len(), p.n_fft, HOP * (256 - 1), Some(0.02), self.chunk());
        run_chunks(mix, &geometry, &self.stft, p.dim_f, 256, 1, &mut |_| Ok(()))
    }
}

/// Runs the model on `data`, writing its output to `out` (resized to match).
fn run_session(session: &mut Model, input: &str, shape: [usize; 4], data: &[f32], out: &mut Vec<f32>, run: &RunOptions) -> Result<()> {
    let tensor = TensorRef::from_array_view((shape, data))?;
    let mut span = profile::span("ort.run");
    let outputs = session.run(ort::inputs![input => tensor], run).context("MDX-Net inference")?;
    span.bytes(size_of_val(data));
    drop(span);
    let mut copy = profile::span("ort.out");
    let (_, result) = outputs[0].try_extract_tensor::<f32>().context("MDX-Net output")?;
    copy.bytes(size_of_val(result));
    ensure!(result.len() == data.len(), "MDX-Net output has {} values, expected {}", result.len(), data.len());
    out.clear();
    out.extend_from_slice(result);
    Ok(())
}

/// Chunk layout of UVR's `demix` for one pass.
struct Geometry {
    trim: usize,
    chunk: usize,
    /// Length of the zero-padded mixture.
    padded: usize,
    starts: Vec<usize>,
    /// False for overlap 0: chunks are summed unweighted.
    windowed: bool,
    len: usize,
}

impl Geometry {
    /// `model_chunk` is the model's own chunk size, which UVR's "Default"
    /// overlap uses even when `chunk` differs.
    fn new(len: usize, n_fft: usize, chunk: usize, overlap: Option<f32>, model_chunk: usize) -> Self {
        let trim = n_fft / 2;
        let gen_size = chunk - 2 * trim;
        let pad = gen_size + trim - len % gen_size;
        let padded = trim + len + pad;
        let step = match overlap {
            None => model_chunk - n_fft,
            Some(o) => ((1.0 - o as f64) * chunk as f64) as usize,
        }
        .max(1);
        Self { trim, chunk, padded, starts: (0..padded).step_by(step).collect(), windowed: overlap != Some(0.0), len }
    }
}

/// `np.hanning(m)`: the symmetric Hann window.
fn hanning(m: usize) -> Vec<f32> {
    if m == 1 {
        return vec![1.0];
    }
    (0..m).map(|n| (0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / (m - 1) as f64).cos()) as f32).collect()
}

struct Batch {
    first: usize,
    count: usize,
    data: Vec<f32>,
}

/// Frame tile size for cache-friendly `[dim_f, dim_t]` scatter/gather.
const SPEC_TILE: usize = 16;

/// Flushes `count` buffered frames from `tile` (`[SPEC_TILE, dim_f]`) into
/// `re_plane`/`im_plane` (`[dim_f, dim_t]`) starting at frame `t_base`,
/// skipping bins `0..3` (which UVR zeros).
fn scatter_mdx_tile(
    tile: &[Complex32],
    dim_f: usize,
    dim_t: usize,
    t_base: usize,
    count: usize,
    re_plane: &mut [f32],
    im_plane: &mut [f32],
) {
    for f0 in (3..dim_f).step_by(SPEC_TILE) {
        let f1 = (f0 + SPEC_TILE).min(dim_f);
        for f in f0..f1 {
            let re_row = &mut re_plane[f * dim_t + t_base..][..count];
            let im_row = &mut im_plane[f * dim_t + t_base..][..count];
            for dt in 0..count {
                let b = tile[dt * dim_f + f];
                re_row[dt] = b.re;
                im_row[dt] = b.im;
            }
        }
    }
}

/// Gathers `count` frames starting at `t_base` from `re_plane`/`im_plane`
/// (`[dim_f, dim_t]`) into `tile` (`[SPEC_TILE, dim_f]`).
fn gather_mdx_tile(re_plane: &[f32], im_plane: &[f32], dim_f: usize, dim_t: usize, t_base: usize, count: usize, tile: &mut [Complex32]) {
    for f0 in (0..dim_f).step_by(SPEC_TILE) {
        let f1 = (f0 + SPEC_TILE).min(dim_f);
        for f in f0..f1 {
            let re_row = &re_plane[f * dim_t + t_base..][..count];
            let im_row = &im_plane[f * dim_t + t_base..][..count];
            for dt in 0..count {
                tile[dt * dim_f + f] = Complex32::new(re_row[dt], im_row[dt]);
            }
        }
    }
}

/// Runs every chunk of `mix` through `model` (which rewrites a
/// `[batch, 4, dim_f, dim_t]` spectrogram tensor in place) and overlap-adds the
/// inverse transforms.
fn run_chunks(
    mix: &Stereo,
    g: &Geometry,
    stft: &Stft,
    dim_f: usize,
    dim_t: usize,
    batch: usize,
    model: &mut dyn FnMut(&mut Vec<f32>) -> Result<()>,
) -> Result<Stereo> {
    ensure!(stft.frames(g.chunk) == dim_t, "chunk of {} samples gives {} frames, model takes {dim_t}", g.chunk, stft.frames(g.chunk));
    ensure!(dim_f <= stft.bins(), "dim_f {dim_f} exceeds {} STFT bins", stft.bins());
    let plane = dim_f * dim_t;
    let tensor_len = batch * 4 * plane;
    let mut mixture = Stereo::zeros(g.padded);
    for (dst, src) in mixture.channels_mut().into_iter().zip(mix.channels()) {
        dst[g.trim..g.trim + src.len()].copy_from_slice(src);
    }
    let mixture = &mixture;

    let (in_tx, in_rx) = sync_channel::<Batch>(PIPELINE_DEPTH);
    let (out_tx, out_rx) = sync_channel::<Batch>(PIPELINE_DEPTH);
    let (free_tx, free_rx) = channel::<Vec<f32>>();

    thread::scope(|s| -> Result<Stereo> {
        // STFT of each batch's chunks into the model's input layout.
        s.spawn(move || {
            let mut w = stft.work();
            let mut seg = vec![0.0f32; g.chunk];
            let mut tile = vec![Complex32::default(); SPEC_TILE * dim_f];
            for first in (0..g.starts.len()).step_by(batch) {
                let count = batch.min(g.starts.len() - first);
                let stft_span = profile::span("mdx.stft");
                let mut data = free_rx.try_recv().unwrap_or_else(|_| vec![0.0; tensor_len]);
                for slot in 0..count {
                    let start = g.starts[first + slot];
                    let end = (start + g.chunk).min(g.padded);
                    for (c, ch) in mixture.channels().into_iter().enumerate() {
                        seg[..end - start].copy_from_slice(&ch[start..end]);
                        seg[end - start..].fill(0.0);
                        let re = (slot * 4 + 2 * c) * plane;
                        let (re_plane, im_plane) = data[re..re + 2 * plane].split_at_mut(plane);
                        // spek[:, :, :3, :] *= 0
                        let zero_bins = 3.min(dim_f) * dim_t;
                        re_plane[..zero_bins].fill(0.0);
                        im_plane[..zero_bins].fill(0.0);
                        let mut tile_n = 0;
                        let mut t_base = 0;
                        stft.forward(&seg, &mut w, |_, bins| {
                            tile[tile_n * dim_f..][..dim_f].copy_from_slice(&bins[..dim_f]);
                            tile_n += 1;
                            if tile_n == SPEC_TILE {
                                scatter_mdx_tile(&tile, dim_f, dim_t, t_base, tile_n, re_plane, im_plane);
                                t_base += tile_n;
                                tile_n = 0;
                            }
                        });
                        if tile_n > 0 {
                            scatter_mdx_tile(&tile, dim_f, dim_t, t_base, tile_n, re_plane, im_plane);
                        }
                    }
                }
                if count < batch {
                    data[count * 4 * plane..].fill(0.0);
                }
                drop(stft_span);
                if in_tx.send(Batch { first, count, data }).is_err() {
                    return;
                }
            }
        });

        // iSTFT and Hann-weighted overlap-add.
        let post = s.spawn(move || {
            let mut w = stft.work();
            let mut result = Stereo::zeros(g.padded);
            let mut divider = vec![0.0f32; g.padded];
            let full_window = hanning(g.chunk);
            let mut wave = vec![0.0f32; g.chunk];
            let mut tile = vec![Complex32::default(); SPEC_TILE * dim_f];
            for b in out_rx {
                let _istft = profile::span("mdx.istft_ola");
                for slot in 0..b.count {
                    let start = g.starts[b.first + slot];
                    let actual = (start + g.chunk).min(g.padded) - start;
                    let short_window;
                    let window: &[f32] = if actual == g.chunk {
                        &full_window
                    } else {
                        short_window = hanning(actual);
                        &short_window
                    };
                    for (c, out) in result.channels_mut().into_iter().enumerate() {
                        let re = (slot * 4 + 2 * c) * plane;
                        let im = re + plane;
                        let re_plane = &b.data[re..re + plane];
                        let im_plane = &b.data[im..im + plane];
                        stft.inverse(dim_t, &mut w, &mut wave, |t, bins| {
                            let slot_t = t % SPEC_TILE;
                            if slot_t == 0 {
                                gather_mdx_tile(re_plane, im_plane, dim_f, dim_t, t, SPEC_TILE.min(dim_t - t), &mut tile);
                            }
                            bins[..dim_f].copy_from_slice(&tile[slot_t * dim_f..][..dim_f]);
                        });
                        let dst = &mut out[start..start + actual];
                        if g.windowed {
                            for ((o, v), win) in dst.iter_mut().zip(&wave).zip(window) {
                                *o += v * win;
                            }
                        } else {
                            dst.iter_mut().zip(&wave).for_each(|(o, v)| *o += v);
                        }
                    }
                    let div = &mut divider[start..start + actual];
                    if g.windowed {
                        div.iter_mut().zip(window).for_each(|(d, win)| *d += win);
                    } else {
                        div.iter_mut().for_each(|d| *d += 1.0);
                    }
                }
                let _ = free_tx.send(b.data);
            }
            let mut source = Stereo::zeros(g.len);
            for (dst, src) in source.channels_mut().into_iter().zip(result.channels()) {
                for (i, d) in dst.iter_mut().enumerate() {
                    let div = divider[g.trim + i];
                    *d = if div > 0.0 { src[g.trim + i] / div } else { 0.0 };
                }
            }
            source
        });

        // Model runs on this thread (the session is not shared).
        let outcome = (move || -> Result<()> {
            loop {
                let wait = profile::span("mdx.wait_in");
                let Ok(mut b) = in_rx.recv() else { break };
                drop(wait);
                model(&mut b.data)?;
                let _wait = profile::span("mdx.wait_out");
                if out_tx.send(b).is_err() {
                    bail!("overlap-add stage stopped");
                }
            }
            Ok(())
        })();
        let source = post.join().expect("overlap-add thread panicked");
        outcome.map(|()| source)
    })
}

/// UVR `spec_utils.invert_stem`: the secondary stem as the mix spectrum with
/// the stem's magnitude removed (n_fft 2048, hop 1024, librosa padding). The
/// result is `hop * floor(len / hop)` samples long, as in UVR.
pub fn invert_stem(mixture: &Stereo, stem: &Stereo) -> Stereo {
    let stft = Stft::new(2048, 1024, Pad::Zeros);
    let frames = stft.frames(mixture.len()).min(stft.frames(stem.len()));
    let mut out = Stereo::zeros(stft.hop * (frames - 1));
    let run_ch = |x: &[f32], y: &[f32], dst: &mut [f32]| {
        let (mut wx, mut wy, mut wi) = (stft.work(), stft.work(), stft.work());
        stft.inverse(frames, &mut wi, dst, |t, out_bins| {
            let xf = stft.forward_frame(x, t, &mut wx);
            let yf = stft.forward_frame(y, t, &mut wy);
            for ((b, &xb), &yb) in out_bins.iter_mut().zip(xf).zip(yf) {
                let (xm, ym) = (xb.norm(), yb.norm());
                // max_mag · e^{i·angle(X)}, with angle(0) = 0.
                let rot = if xm > 0.0 { xb / xm } else { Complex32::new(1.0, 0.0) };
                // v = Y − max_mag·e^{iφ}; UVR returns −istft(v).
                *b = rot * xm.max(ym) - yb;
            }
        });
    };
    let (dl, dr) = (&mut out.l, &mut out.r);
    thread::scope(|s| {
        s.spawn(|| run_ch(&mixture.l, &stem.l, dl));
        run_ch(&mixture.r, &stem.r, dr);
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_overlap_geometry_matches_uvr() {
        // Kim_Vocal_2: n_fft 7680, dim_t 256 → chunk 261120, step chunk - n_fft.
        let g = Geometry::new(1_000_000, 7680, HOP * 255, None, HOP * 255);
        let gen_size = 261_120 - 7680;
        let pad = gen_size + 3840 - 1_000_000 % gen_size;
        assert_eq!(g.padded, 3840 + 1_000_000 + pad);
        assert_eq!(g.starts[1], 261_120 - 7680);
        assert_eq!(g.starts.len(), g.padded.div_ceil(261_120 - 7680));
    }

    #[test]
    fn identity_model_reconstructs_the_mix() {
        // Every bin kept: chunking + overlap-add gives the input back, up to
        // the bins 0-2 UVR zeroes, which carry the reflect-padded chunk edges.
        // A misplaced chunk or a wrong divider shows up as errors near 0.25.
        let n_fft = 2048;
        let dim_t = 32;
        let chunk = HOP * (dim_t - 1);
        let len = chunk * 3 + 1234;
        let tone = |i: usize| (i as f32 * 0.3).sin() * 0.25;
        let mix = Stereo { l: (0..len).map(tone).collect(), r: (0..len).map(|i| tone(i + 17)).collect() };
        for overlap in [None, Some(0.25), Some(0.0)] {
            let g = Geometry::new(len, n_fft, chunk, overlap, chunk);
            let out = run_chunks(&mix, &g, &Stft::new(n_fft, HOP, Pad::Reflect), n_fft / 2 + 1, dim_t, 2, &mut |_| Ok(())).unwrap();
            assert_eq!(out.len(), len);
            let err = out.l.iter().zip(&mix.l).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 5e-3, "{overlap:?}: max error {err}");
        }
    }

    /// The liveness walk ([`Graph::peak_live`]) on installed UVR models equals
    /// `stage_memory`'s (onnx shape inference in Python): set `SABITORI_UVR_DIR`.
    #[test]
    #[ignore]
    fn matches_the_python_walk_on_uvr_models() {
        let uvr = std::path::PathBuf::from(std::env::var("SABITORI_UVR_DIR").expect("SABITORI_UVR_DIR"));
        for (name, one, three) in [
            ("Kim_Vocal_2", 452_984_832, 1_358_954_496),
            ("UVR_MDXNET_KARA_2", 301_989_888, 905_969_664),
            ("kuielab_a_vocals", 402_653_184, 1_207_959_552),
        ] {
            let g = Graph::read(&uvr.join("models/MDX_Net_Models").join(format!("{name}.onnx"))).unwrap();
            assert_eq!(g.peak_live(&[(BATCH_DIM, 1)]).unwrap(), one, "{name} batch 1");
            assert_eq!(g.peak_live(&[(BATCH_DIM, 3)]).unwrap(), three, "{name} batch 3");
        }
    }

    /// Measured peaks (GiB; VRAM: the CLI's `vramPeak` of a guarded 10 s
    /// `separate` run, load and runs; CPU: the private commit the run adds,
    /// `PeakPagefileUsage` minus the commit when the load starts), RTX 3060
    /// 12 GB, ORT 1.24.4. The bound
    /// must not be lower for any of them (CPU: not lower than the commit + 10%).
    /// Set `SABITORI_UVR_DIR`; prints the table.
    #[test]
    #[ignore]
    fn bounds_cover_measured_peaks() {
        const DML: &[(&str, &[f64])] = &[
            ("Kim_Vocal_2", &[1.219, 2.260, 4.322, 4.322]),
            ("UVR-MDX-NET-Inst_HQ_3", &[1.219, 2.260, 0.0, 4.322]),
            ("kuielab_a_vocals", &[1.138, 2.171, 4.247, 4.247]),
            ("UVR_MDXNET_KARA_2", &[1.192, 2.206, 2.243, 4.243]),
            ("UVR_MDXNET_1_9703", &[0.622, 1.138, 2.170, 2.170]),
            ("UVR-MDX-NET_Crowd_HQ_1", &[1.212, 2.244, 2.251, 4.313]),
            ("Reverb_HQ_By_FoxJoy", &[2.270, 4.333]),
        ];
        const WEBGPU: &[(&str, &[f64])] = &[
            ("Kim_Vocal_2", &[1.735, 4.231, 4.188, 5.517]),
            ("UVR-MDX-NET-Inst_HQ_3", &[1.735, 4.231, 0.0, 5.517]),
            ("kuielab_a_vocals", &[1.214, 2.387, 3.769, 4.746]),
            ("UVR_MDXNET_KARA_2", &[1.169, 2.808, 2.766, 3.749]),
            ("UVR_MDXNET_1_9703", &[0.640, 1.222, 1.952, 2.403]),
            ("UVR-MDX-NET_Crowd_HQ_1", &[1.250, 3.519, 3.597, 4.533]),
            ("Reverb_HQ_By_FoxJoy", &[4.231, 5.517]),
        ];
        const DML_UNFUSED: &[(&str, &[f64])] = &[
            ("Kim_Vocal_2", &[1.779, 3.447, 0.0, 6.750]),
            ("UVR_MDXNET_KARA_2", &[0.994, 1.871, 0.0, 3.633]),
            ("kuielab_a_vocals", &[0.985, 1.870, 0.0, 3.679]),
        ];
        const CPU: &[(&str, &[f64])] = &[
            ("Kim_Vocal_2", &[4.264, 7.387, 4.287, 5.344]),
            ("UVR_MDXNET_KARA_2", &[2.169, 4.251, 3.217, 4.267]),
            ("Reverb_HQ_By_FoxJoy", &[7.391, 5.348, 7.462]),
            ("UVR_MDXNET_1_9703", &[1.116, 2.163, 2.164, 2.180]),
            ("kuielab_a_vocals", &[2.168, 2.184, 4.283, 4.314]),
        ];
        let uvr = std::path::PathBuf::from(std::env::var("SABITORI_UVR_DIR").expect("SABITORI_UVR_DIR"));
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let mut low = Vec::new();
        for (label, backend, fused, table, margin) in [
            ("directml", Backend::Directml, true, DML, 1.0),
            ("directml unfused", Backend::Directml, false, DML_UNFUSED, 1.0),
            ("webgpu", Backend::Webgpu, true, WEBGPU, 1.0),
            ("cpu", Backend::Cpu, true, CPU, 1.1),
        ] {
            let mut cfg = SessionConfig::new(backend);
            cfg.dml_graph_fusion = fused;
            for (model, peaks) in table {
                let path = uvr.join("models/MDX_Net_Models").join(format!("{model}.onnx"));
                let graph = Graph::read(&path).unwrap();
                let weights = std::fs::metadata(&path).unwrap().len();
                for (i, &peak) in peaks.iter().enumerate().filter(|(_, p)| **p > 0.0) {
                    let bound = gib(MdxModel::bound(&graph, weights, &cfg, i + 1).unwrap());
                    println!(
                        "{label:16} {model:24} batch {} bound {bound:.3} peak {peak:.3} GiB ({:+.0}%)",
                        i + 1,
                        (bound / peak - 1.0) * 100.0
                    );
                    if bound < peak * margin {
                        low.push(format!("{label} {model} batch {}", i + 1));
                    }
                }
            }
        }
        assert!(low.is_empty(), "bound below the measured peak: {low:?}");
    }
}
