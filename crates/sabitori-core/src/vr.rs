//! VR Architecture (UVR v5 `CascadedASPPNet` / v5.1 `CascadedNet`), ported
//! from UVR's `separate.py` (`SeperateVR.loading_mix`, `inference_vr`,
//! `spec_to_wav`) and `lib_v5/spec_utils.py`, with the network exported by
//! `tools/convert_vr.py` (`predict_mask` on a batch of windows).
//!
//! The input is loaded per band at the band's rate (librosa 0.9 resamplers,
//! [`crate::resample`]), each band's STFT is cropped into one combined
//! spectrogram, its magnitude goes through the network window by window, and
//! each stem's masked spectrogram is split back into bands, inverted, and
//! summed, with the bands resampled up (`sinc_fastest`, UVR on Windows) as
//! they are recombined. Arithmetic follows UVR's float32 numpy.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, ensure};
use ort::session::RunOptions;
use realfft::num_complex::Complex32;
use serde::{Deserialize, Serialize};
use yojin::{
    guard::MemoryGuard,
    plan::DoesNotFit,
    runtime::{Backend, Runtime, SessionConfig},
};

use crate::{
    audio::{MODEL_RATE, Stereo},
    resample,
    separate::{StemChoice, profile},
    stages::{self, Candidate, Part, Runner, Stage, StageMemory, Tensors},
    stft::{Pad, Stft},
};

/// Free batch axis of the exported graph.
pub(crate) const BATCH_DIM: &str = "batch";
/// UVR on Windows: `spec_utils.wav_resolution`, the resampler that recombines bands.
const RECOMBINE_RES_TYPE: &str = "sinc_fastest";
/// separate.py `vr_denoiser`'s `cropsize`: the window the deverb/denoise chain's exports are converted at.
pub const DENOISER_WINDOW: usize = 256;
/// `vr_denoiser(is_deverber=True)` loads `4band_v3.json`.
const DEVERBER_PARAM: &str = "4band_v3";
/// `vr_denoiser` without a parameter file: `wave_to_spectrogram_old(X, 1024, 2048)`.
const DENOISER_N_FFT: usize = 2048;
const DENOISER_HOP: usize = 1024;
/// gui_data/constants.py `NON_ACCOM_STEMS`: primaries whose aggressiveness is inverted.
const NON_ACCOM_STEMS: [&str; 11] =
    ["Vocals", "Other", "Bass", "Drums", "Guitar", "Piano", "Synthesizer", "Strings", "Woodwinds", "Brass", "Wind Inst"];

/// One band of a UVR model parameter file (`lib_v5/vr_network/modelparams`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Band {
    pub sr: u32,
    pub hl: usize,
    pub n_fft: usize,
    pub crop_start: usize,
    pub crop_stop: usize,
    #[serde(default)]
    pub lpf_start: Option<i64>,
    #[serde(default)]
    pub lpf_stop: Option<i64>,
    #[serde(default)]
    pub hpf_start: Option<i64>,
    #[serde(default)]
    pub hpf_stop: Option<i64>,
    pub res_type: String,
    #[serde(default)]
    pub convert_channels: Option<String>,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub struct AggrCorrection {
    pub left: f64,
    pub right: f64,
}

/// A UVR VR model parameter file (`model_param_init.ModelParameters`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelParam {
    #[serde(alias = "n_bins")]
    pub bins: usize,
    pub sr: u32,
    pub pre_filter_start: i64,
    pub pre_filter_stop: i64,
    pub band: BTreeMap<String, Band>,
    #[serde(default)]
    pub mid_side: bool,
    #[serde(default)]
    pub mid_side_b2: bool,
    #[serde(default)]
    pub reverse: bool,
    #[serde(default)]
    pub aggr_correction: Option<AggrCorrection>,
}

impl ModelParam {
    /// Bands 1..=n in order.
    pub fn bands(&self) -> Result<Vec<&Band>> {
        (1..=self.band.len()).map(|d| self.band.get(&d.to_string()).with_context(|| format!("band {d} missing"))).collect()
    }
}

/// [`Manifest::format`] this build reads; older exports list as stale.
pub const FORMAT: u32 = 2;

/// `manifest.json` of a converted VR model.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Manifest {
    pub format: u32,
    pub family: String,
    pub source: Source,
    /// UVR's model data entry of the source `.pth`, verbatim (`{}` when UVR has none).
    pub uvr_data: serde_json::Map<String, serde_json::Value>,
    pub param: ModelParam,
    pub primary_stem: String,
    pub secondary_stem: String,
    pub vr51: bool,
    pub window: usize,
    pub offset: usize,
    pub roi: usize,
    pub input: String,
    pub output: String,
    pub onnx: String,
    pub memory: StageMemory,
    pub weights: u64,
    #[serde(default)]
    pub onnx_webgpu: Option<String>,
    #[serde(default)]
    pub webgpu_memory: Option<StageMemory>,
    #[serde(default)]
    pub webgpu_weights: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Source {
    pub file: String,
    pub hash: String,
    pub param: String,
}

impl Manifest {
    pub fn read(dir: &Path) -> Result<Self> {
        let (path, v) =
            crate::mdxc::manifest_json(dir, Some("vr"), FORMAT..=FORMAT, "re-export it (tools/convert_vr.py) or download it again")?;
        let m: Self = serde_json::from_value(v).with_context(|| format!("parsing {}", path.display()))?;
        ensure!(
            m.roi > 0 && m.window == m.roi + 2 * m.offset,
            "{}: window {} != roi {} + 2 x offset {}",
            path.display(),
            m.window,
            m.roi,
            m.offset
        );
        m.param.bands()?;
        Ok(m)
    }

    /// Graph, activation bound per batch item, weight bytes on `backend`.
    pub(crate) fn for_backend(&self, backend: Backend) -> (&str, StageMemory, u64) {
        match (backend, &self.onnx_webgpu) {
            (Backend::Webgpu, Some(g)) => (g, self.webgpu_memory.unwrap_or(self.memory), self.webgpu_weights.unwrap_or(self.weights)),
            _ => (&self.onnx, self.memory, self.weights),
        }
    }
}

/// UVR's VR settings (defaults: aggression 5, no TTA, post-process or
/// high-end mirroring, threshold 0.2, batch 1). The window size is the export's.
/// Absent fields take these defaults (the app sends no `batch`: `StartJob.batch` sets it).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct VrOptions {
    /// UVR "Aggression Setting", 0–50 (sent to the mask as `value / 100`).
    pub aggression: i32,
    pub tta: bool,
    pub post_process: bool,
    pub post_process_threshold: f64,
    /// High-end process "mirroring".
    pub high_end: bool,
    pub batch: usize,
}

impl Default for VrOptions {
    fn default() -> Self {
        Self { aggression: 5, tta: false, post_process: false, post_process_threshold: 0.2, high_end: false, batch: 1 }
    }
}

pub struct VrModel {
    /// The network as one stage, its batch axis pinned.
    runner: Runner,
    pub manifest: Manifest,
    pub dir: PathBuf,
    /// Windows per model run.
    pub batch: usize,
    /// The model's memory bound at `batch`, bytes.
    pub estimate: u64,
    pub inference_seconds: f64,
}

impl VrModel {
    /// Loads the export in `dir` with the largest batch up to `batch` whose
    /// memory bound fits `budget` bytes ([`stages::fit`], the batch axis as
    /// the stage's rows); `guard` is checked after the load.
    pub fn load(rt: &Runtime, dir: &Path, cfg: &SessionConfig, guard: &MemoryGuard, batch: usize, budget: u64) -> Result<Self> {
        ensure!(batch >= 1, "batch size must be at least 1");
        let manifest = Manifest::read(dir)?;
        let (graph, memory, weights) = manifest.for_backend(cfg.backend);
        // The batch is the user's speed knob: no WebGPU cache cap on it.
        let candidate = Candidate {
            parts: vec![Part { graph: &manifest.onnx, rows: Some(batch), memory, weights, webgpu_pool_factor: None }],
            dml_fused: true,
            pool_factor: None,
            cache_slices: false,
        };
        let fit = stages::fit(&[candidate], cfg.backend, budget).with_context(|| DoesNotFit(dir.to_owned()))?;
        let (batch, estimate) = (fit.rows[0].context("VR batch not planned")?, fit.estimate);
        let stage = Stage {
            graph: graph.to_owned(),
            name: manifest.onnx.clone(),
            inputs: vec![manifest.input.clone()],
            outputs: vec![manifest.output.clone()],
            graph_inputs: vec![manifest.input.clone()],
            graph_outputs: vec![manifest.output.clone()],
            slices: None,
            dims: vec![(BATCH_DIM.to_owned(), batch as i64)],
            dml_graph_fusion: true,
        };
        let runner = Runner::load(rt, dir, cfg, guard, "VR", vec![stage], &[manifest.output.as_str()], |_, _| Ok(()))?;
        Ok(Self { runner, estimate, manifest, dir: dir.to_owned(), batch, inference_seconds: 0.0 })
    }

    /// Model runs [`separate`](Self::separate) makes for `len` samples at `sr`.
    pub fn runs(&self, len: usize, sr: u32, opts: &VrOptions) -> Result<usize> {
        let frames = self.combined_frames(len, sr)?;
        let roi = self.manifest.roi;
        let patches = (frames + roi - frames % roi) / roi;
        let mut runs = patches.div_ceil(self.batch);
        if opts.tta {
            runs += ((frames + roi - frames % roi + 2 * (roi / 2)) / roi).div_ceil(self.batch);
        }
        Ok(runs)
    }

    /// Frames of the combined spectrogram for `len` input samples at `sr`.
    fn combined_frames(&self, len: usize, sr: u32) -> Result<usize> {
        let bands = self.manifest.param.bands()?;
        let mut n = len;
        let mut rate = sr;
        let mut frames = usize::MAX;
        for b in bands.iter().rev() {
            n = (n as f64 * b.sr as f64 / rate as f64).ceil() as usize;
            rate = b.sr;
            frames = frames.min(1 + n / b.hl);
        }
        Ok(frames)
    }

    /// The stems of `mix` (stereo at `sr` Hz, the file's own rate) as UVR's
    /// `SeperateVR` writes them (44.1 kHz): primary, secondary or both.
    pub fn separate(
        &mut self,
        mix: &Stereo,
        sr: u32,
        opts: &VrOptions,
        stems: StemChoice,
        run: &RunOptions,
        progress: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<(String, Stereo)>> {
        ensure!((0..=50).contains(&opts.aggression), "aggression must be 0..=50, got {}", opts.aggression);
        let m = self.manifest.clone();
        let p = &m.param;
        let load_mix = profile::span("vr.load_mix");
        let (spec, high_end) = loading_mix(mix, sr, p, LoadMode::model(m.vr51), opts.high_end)?;
        let mag: Vec<f32> = spec.data.iter().map(|c| c.norm()).collect();
        drop(load_mix);
        let n_frame = spec.frames;
        let rows = 2 * spec.bins;
        let mut inference = 0.0;
        let mut mask = self.masks(&mag, rows, n_frame, 0, run, &mut inference, progress)?;
        if opts.tta {
            let half = m.roi / 2;
            let tta = self.masks(&mag, rows, n_frame, half, run, &mut inference, progress)?;
            // mask_tta[:, :, roi // 2:] averaged with the first pass
            let width = n_frame + half;
            for r in 0..rows {
                for t in 0..n_frame {
                    let i = r * n_frame + t;
                    mask[i] = (mask[i] + tta[r * width + half + t]) * 0.5;
                }
            }
        }
        self.inference_seconds = inference;
        let _post = profile::span("vr.post");
        let is_non_accom = NON_ACCOM_STEMS.contains(&m.primary_stem.as_str());
        adjust_aggr(&mut mask, spec.bins, n_frame, is_non_accom, opts.aggression, p)?;
        if opts.post_process {
            merge_artifacts(&mut mask, n_frame, opts.post_process_threshold as f32);
        }
        let mut wanted = Vec::new();
        if stems != StemChoice::Secondary {
            wanted.push((m.primary_stem.clone(), false));
        }
        if stems != StemChoice::Primary {
            wanted.push((m.secondary_stem.clone(), true));
        }
        std::thread::scope(|s| {
            let jobs: Vec<_> = wanted
                .into_iter()
                .map(|(name, inverse)| {
                    let (mask, spec_data, high_end, m) = (&mask, &spec.data, &high_end, &m);
                    s.spawn(move || -> Result<(String, Stereo)> {
                        // y_spec = mask * X; v_spec = (1 - mask) * X
                        let data = spec_data.iter().zip(mask).map(|(&c, &k)| c * if inverse { 1.0 - k } else { k }).collect();
                        let stem = Spec { bins: spec.bins, frames: n_frame, data };
                        let wave = spec_to_wav(&stem, &m.param, m.vr51, high_end.as_ref())?;
                        let wave = if m.param.sr == MODEL_RATE {
                            wave
                        } else {
                            let _resample = profile::span("vr.resample.output");
                            let mut w = resample::librosa_resample(&wave, m.param.sr, MODEL_RATE, "kaiser_best")?;
                            [w.remove(0), w.remove(0)]
                        };
                        let [l, r] = wave;
                        Ok((name, Stereo { l, r }))
                    })
                })
                .collect();
            jobs.into_iter().map(|j| j.join().expect("stem thread panicked")).collect()
        })
    }

    /// Model runs [`denoise`](Self::denoise) makes for `len` samples.
    pub fn denoise_runs(&self, len: usize, deverber: bool) -> Result<usize> {
        let frames = if deverber { self.combined_frames(len, MODEL_RATE)? } else { 1 + len / DENOISER_HOP };
        let roi = self.manifest.roi;
        Ok(((frames + roi - frames % roi) / roi).div_ceil(self.batch))
    }

    /// separate.py `vr_denoiser(X, device, is_deverber, model_path)` on a stem
    /// at 44.1 kHz, with this export (window [`DENOISER_WINDOW`], UVR's
    /// `cropsize`). The deverber (`UVR-DeEcho-DeReverb`, `4band_v3`) returns
    /// the deverbed stem and the reverb (`mask` and `1 - mask`), each as long
    /// as its band recombination comes out (UVR's `match_array_shapes` on the
    /// `[samples, 2]` arrays changes nothing). The denoiser
    /// (`UVR-DeNoise-Lite`: one STFT, n_fft 2048, hop 1024) returns the stem
    /// minus its noise (`1 - mask`), cut or zero-padded to the input length.
    pub fn denoise(
        &mut self,
        x: &Stereo,
        deverber: bool,
        run: &RunOptions,
        progress: &mut dyn FnMut() -> Result<()>,
    ) -> Result<(Stereo, Option<Stereo>)> {
        let m = self.manifest.clone();
        ensure!(
            m.window == DENOISER_WINDOW,
            "{}: UVR's deverb/denoise chain runs the network on {DENOISER_WINDOW}-frame windows; this export uses {} \
             (convert it with tools/convert_vr.py --window {DENOISER_WINDOW})",
            m.source.file,
            m.window
        );
        let spec = if deverber {
            ensure!(m.source.param == DEVERBER_PARAM, "{}: the deverber runs with {DEVERBER_PARAM}, not {}", m.source.file, m.source.param);
            loading_mix(x, MODEL_RATE, &m.param, LoadMode::DEVERBER, false)?.0
        } else {
            ensure!(
                m.param.bins + 1 == DENOISER_N_FFT / 2 + 1,
                "{}: the denoiser's network takes {} bins, not {}",
                m.source.file,
                DENOISER_N_FFT / 2 + 1,
                m.param.bins + 1
            );
            // spec_utils.wave_to_spectrogram_old
            let stft_plan = Stft::new(DENOISER_N_FFT, DENOISER_HOP, Pad::Zeros);
            let (frames, mut data) = stft_with(&stft_plan, &x.l);
            data.extend(stft_with(&stft_plan, &x.r).1);
            Spec { bins: DENOISER_N_FFT / 2 + 1, frames, data }
        };
        let mag: Vec<f32> = spec.data.iter().map(|c| c.norm()).collect();
        let mut inference = 0.0;
        let mask = self.masks(&mag, 2 * spec.bins, spec.frames, 0, run, &mut inference, progress)?;
        self.inference_seconds = inference;
        // `k * X` with k = mask or 1 - mask
        let masked = |inverse: bool| Spec {
            bins: spec.bins,
            frames: spec.frames,
            data: spec.data.iter().zip(&mask).map(|(&c, &k)| c * if inverse { 1.0 - k } else { k }).collect(),
        };
        if deverber {
            let [l, r] = spec_to_wav(&masked(false), &m.param, true, None)?;
            let [l2, r2] = spec_to_wav(&masked(true), &m.param, true, None)?;
            Ok((Stereo { l, r }, Some(Stereo { l: l2, r: r2 })))
        } else {
            // spec_utils.spectrogram_to_wave_old, then match_array_shapes(wave, X) on [2, samples]
            let v = masked(true);
            let stft_plan = Stft::new(DENOISER_N_FFT, DENOISER_HOP, Pad::Zeros);
            let fit = |mut w: Vec<f32>| {
                w.resize(x.len(), 0.0);
                w
            };
            let l = fit(istft_with(&stft_plan, &v, 0));
            let r = fit(istft_with(&stft_plan, &v, 1));
            Ok((Stereo { l, r }, None))
        }
    }

    /// `inference_vr._execute`: the normalized, padded magnitude cut into
    /// windows, the network run per batch, masks laid side by side and cut to
    /// `width` frames. `extra` pads both ends further (the TTA pass).
    #[allow(clippy::too_many_arguments)]
    fn masks(
        &mut self,
        mag: &[f32],
        rows: usize,
        n_frame: usize,
        extra: usize,
        run: &RunOptions,
        inference: &mut f64,
        progress: &mut dyn FnMut() -> Result<()>,
    ) -> Result<Vec<f32>> {
        let (window, offset, roi) = (self.manifest.window, self.manifest.offset, self.manifest.roi);
        // spec_utils.make_padding
        let pad_l = offset + extra;
        let pad_r = roi - n_frame % roi + offset + extra;
        let padded = n_frame + pad_l + pad_r;
        let max = mag.iter().fold(0.0f32, |m, &v| m.max(v));
        let mut x = vec![0.0f32; rows * padded];
        for r in 0..rows {
            for (t, v) in mag[r * n_frame..(r + 1) * n_frame].iter().enumerate() {
                x[r * padded + pad_l + t] = v / max;
            }
        }
        let patches = (padded - 2 * offset) / roi;
        let width = n_frame + extra;
        let mut out = vec![0.0f32; rows * width];
        let mut input = vec![0.0f32; self.batch * rows * window];
        let mut tensors = Tensors::default();
        for first in (0..patches).step_by(self.batch) {
            let n = self.batch.min(patches - first);
            input.fill(0.0);
            for b in 0..n {
                let start = (first + b) * roi;
                for r in 0..rows {
                    input[(b * rows + r) * window..][..window].copy_from_slice(&x[r * padded + start..][..window]);
                }
            }
            let started = std::time::Instant::now();
            let shape = [self.batch as i64, 2, (rows / 2) as i64, window as i64];
            self.runner.run(&[(self.manifest.input.as_str(), &shape, &input)], &mut tensors, run)?;
            let result = tensors.get(&self.manifest.output).context("VR output")?;
            ensure!(result.len() == self.batch * rows * roi, "VR output has {} values, expected {}", result.len(), self.batch * rows * roi);
            *inference += started.elapsed().as_secs_f64();
            for b in 0..n {
                let t0 = (first + b) * roi;
                for r in 0..rows {
                    let src = &result[(b * rows + r) * roi..][..roi];
                    let take = roi.min(width.saturating_sub(t0));
                    out[r * width + t0..][..take].copy_from_slice(&src[..take]);
                }
            }
            progress()?;
        }
        Ok(out)
    }
}

/// A stereo spectrogram: `data[(ch * bins + bin) * frames + t]`.
#[derive(Clone)]
struct Spec {
    bins: usize,
    frames: usize,
    data: Vec<Complex32>,
}

impl Spec {
    fn zeros(bins: usize, frames: usize) -> Self {
        Self { bins, frames, data: vec![Complex32::default(); 2 * bins * frames] }
    }

    fn row(&self, ch: usize, bin: usize) -> &[Complex32] {
        &self.data[(ch * self.bins + bin) * self.frames..][..self.frames]
    }

    fn row_mut(&mut self, ch: usize, bin: usize) -> &mut [Complex32] {
        let f = self.frames;
        &mut self.data[(ch * self.bins + bin) * f..][..f]
    }

    fn scale_bin(&mut self, bin: usize, g: f32) {
        for ch in 0..2 {
            self.row_mut(ch, bin).iter_mut().for_each(|v| *v *= g);
        }
    }
}

/// librosa 0.9 `stft(y, n_fft, hop_length=hl)` (Hann, centred, zero padding).
fn stft_with(s: &Stft, x: &[f32]) -> (usize, Vec<Complex32>) {
    let (bins, frames) = (s.bins(), s.frames(x.len()));
    let mut data = vec![Complex32::default(); bins * frames];
    let mut w = s.work();
    s.forward(x, &mut w, |t, spec| {
        for (b, v) in spec.iter().enumerate() {
            data[b * frames + t] = *v;
        }
    });
    (frames, data)
}

/// librosa 0.9 `istft(spec, hop_length=hl)` of one channel.
fn istft_with(s: &Stft, spec: &Spec, ch: usize) -> Vec<f32> {
    let mut out = vec![0.0; s.hop * (spec.frames - 1)];
    let mut w = s.work();
    s.inverse(spec.frames, &mut w, &mut out, |t, bins| {
        for (b, v) in bins.iter_mut().enumerate() {
            *v = spec.data[(ch * spec.bins + b) * spec.frames + t];
        }
    });
    out
}

/// `spec_utils.wave_to_spectrogram`.
fn wave_to_spectrogram(wave: &[Vec<f32>; 2], band: &Band, p: &ModelParam, vr51: bool) -> Spec {
    let [l, r] = wave;
    let (left, right): (Cow<[f32]>, Cow<[f32]>) = if vr51 {
        (Cow::Borrowed(l), Cow::Borrowed(r))
    } else if p.reverse {
        (Cow::Owned(l.iter().rev().copied().collect()), Cow::Owned(r.iter().rev().copied().collect()))
    } else if p.mid_side {
        (Cow::Owned(l.iter().zip(r).map(|(a, b)| (a + b) / 2.0).collect()), Cow::Owned(l.iter().zip(r).map(|(a, b)| a - b).collect()))
    } else if p.mid_side_b2 {
        (Cow::Owned(l.iter().zip(r).map(|(a, b)| b + a * 0.5).collect()), Cow::Owned(l.iter().zip(r).map(|(a, b)| a - b * 0.5).collect()))
    } else {
        (Cow::Borrowed(l), Cow::Borrowed(r))
    };
    let s = Stft::new(band.n_fft, band.hl, Pad::Zeros);
    let ((frames, mut data), (_, sr)) = std::thread::scope(|sc| {
        let j = sc.spawn(|| stft_with(&s, &left));
        let sr = stft_with(&s, &right);
        (j.join().expect("vr stft thread panicked"), sr)
    });
    let bins = band.n_fft / 2 + 1;
    data.extend(sr);
    let mut spec = Spec { bins, frames, data };
    if vr51 {
        convert_channels(&mut spec, band);
    }
    spec
}

/// `spec_utils.convert_channels` (v5.1).
fn convert_channels(spec: &mut Spec, band: &Band) {
    let half = spec.data.len() / 2;
    let (s0, s1) = spec.data.split_at_mut(half);
    match band.convert_channels.as_deref() {
        Some("mid_side_c") => s0.iter_mut().zip(s1.iter_mut()).for_each(|(a, b)| (*a, *b) = (*a + *b * 0.25, *b - *a * 0.25)),
        Some("mid_side") => s0.iter_mut().zip(s1.iter_mut()).for_each(|(a, b)| (*a, *b) = ((*a + *b) / 2.0, *a - *b)),
        Some("stereo_n") => {
            s0.iter_mut().zip(s1.iter_mut()).for_each(|(a, b)| (*a, *b) = ((*a + *b * 0.25) / 0.9375, (*b + *a * 0.25) / 0.9375))
        }
        _ => {}
    }
}

/// `spec_utils.spectrogram_to_wave`.
fn spectrogram_to_wave(spec: &Spec, band: &Band, p: &ModelParam, vr51: bool) -> [Vec<f32>; 2] {
    let s = Stft::new(band.n_fft, band.hl, Pad::Zeros);
    let (wl, wr) = std::thread::scope(|sc| {
        let j = sc.spawn(|| istft_with(&s, spec, 0));
        let wr = istft_with(&s, spec, 1);
        (j.join().expect("vr istft thread panicked"), wr)
    });
    let zip = |f: &dyn Fn(f32, f32) -> f32, g: &dyn Fn(f32, f32) -> f32| {
        [wl.iter().zip(&wr).map(|(&a, &b)| f(a, b)).collect(), wl.iter().zip(&wr).map(|(&a, &b)| g(a, b)).collect()]
    };
    if vr51 {
        match band.convert_channels.as_deref() {
            Some("mid_side_c") => return zip(&|a, b| a / 1.0625 - b / 4.25, &|a, b| b / 1.0625 + a / 4.25),
            Some("mid_side") => return zip(&|a, b| a + b / 2.0, &|a, b| a - b / 2.0),
            Some("stereo_n") => return zip(&|a, b| a - b * 0.25, &|a, b| b - a * 0.25),
            _ => {}
        }
    } else if p.reverse {
        return [wl.into_iter().rev().collect(), wr.into_iter().rev().collect()];
    } else if p.mid_side {
        return zip(&|a, b| a + b / 2.0, &|a, b| a - b / 2.0);
    } else if p.mid_side_b2 {
        return zip(&|a, b| b / 1.25 + 0.4 * a, &|a, b| a / 1.25 - 0.4 * b);
    }
    [wl, wr]
}

/// The high-end bins of the top band kept for mirroring (`loading_mix`).
struct HighEnd {
    h: usize,
    bins: Spec,
}

/// How [`loading_mix`] builds the bands.
#[derive(Clone, Copy)]
struct LoadMode {
    /// `wave_to_spectrogram(..., is_v51_model)`.
    vr51: bool,
    /// `combine_spectrograms(..., is_v51_model)`.
    combine_v51: bool,
    /// Every band's resampler; `None`: each band's own `res_type`.
    res_type: Option<&'static str>,
}

impl LoadMode {
    /// `SeperateVR.loading_mix` of a model (Windows: each band's `res_type`).
    fn model(vr51: bool) -> Self {
        Self { vr51, combine_v51: vr51, res_type: None }
    }

    /// separate.py's module-level `loading_mix(X, mp)` that `vr_denoiser` calls for the deverber:
    /// `wav_resolution = 'polyphase'` and `combine_spectrograms` without `is_v51_model`.
    const DEVERBER: Self = Self { vr51: true, combine_v51: false, res_type: Some("polyphase") };
}

/// `SeperateVR.loading_mix`: per-band waves from the top band down, their
/// spectrograms, `spec_utils.combine_spectrograms`.
fn loading_mix(mix: &Stereo, sr: u32, p: &ModelParam, mode: LoadMode, high_end: bool) -> Result<(Spec, Option<HighEnd>)> {
    let bands = p.bands()?;
    let n = bands.len();
    let mut specs: Vec<Option<Spec>> = vec![None; n];
    let mut wave = [mix.l.clone(), mix.r.clone()];
    let mut rate = sr;
    let mut high = None;
    for d in (0..n).rev() {
        let b = bands[d];
        // top band: librosa.load(path, bp['sr'], res_type); lower bands: resample from the band above
        let resampling = profile::span("vr.resample.load");
        let mut w = resample::librosa_resample(&wave, rate, b.sr, mode.res_type.unwrap_or(&b.res_type))?;
        drop(resampling);
        wave = [w.remove(0), w.remove(0)];
        rate = b.sr;
        let stft = profile::span("vr.stft");
        let spec = wave_to_spectrogram(&wave, b, p, mode.vr51);
        drop(stft);
        if d == n - 1 && high_end {
            let h = (b.n_fft / 2 - b.crop_stop) as i64 + (p.pre_filter_stop - p.pre_filter_start);
            let h = usize::try_from(h).context("high-end band width")?;
            let mut bins = Spec::zeros(h, spec.frames);
            for ch in 0..2 {
                for k in 0..h {
                    bins.row_mut(ch, k).copy_from_slice(spec.row(ch, b.n_fft / 2 - h + k));
                }
            }
            if h > 0 {
                high = Some(HighEnd { h, bins });
            }
        }
        specs[d] = Some(spec);
    }
    let specs: Vec<Spec> = specs.into_iter().map(|s| s.expect("every band")).collect();
    // combine_spectrograms
    let l = specs.iter().map(|s| s.frames).min().unwrap_or(0);
    let mut c = Spec::zeros(p.bins + 1, l);
    let mut offset = 0;
    for (b, s) in bands.iter().zip(&specs) {
        let h = b.crop_stop - b.crop_start;
        ensure!(offset + h <= p.bins + 1, "too many bins");
        for ch in 0..2 {
            for k in 0..h {
                c.row_mut(ch, offset + k).copy_from_slice(&s.row(ch, b.crop_start + k)[..l]);
            }
        }
        offset += h;
    }
    ensure!(offset <= p.bins, "too many bins");
    if p.pre_filter_start > 0 {
        let (start, stop) = (p.pre_filter_start as usize, p.pre_filter_stop as usize);
        if mode.combine_v51 {
            let mask = lp_filter_mask(c.bins, start, stop);
            for (bin, g) in mask.iter().enumerate() {
                c.scale_bin(bin, *g as f32);
            }
        } else if n == 1 {
            fft_lp_filter(&mut c, start, stop);
        } else {
            let mut gp = 1.0f64;
            for b in start + 1..stop {
                let g = 10f64.powf(-((b - start) as f64) * (3.5 - gp) / 20.0);
                gp = g;
                c.scale_bin(b, g as f32);
            }
        }
    }
    Ok((c, high))
}

/// `np.linspace(a, b, n)`.
fn linspace(a: f64, b: f64, n: usize) -> impl Iterator<Item = f64> {
    let step = if n > 1 { (b - a) / (n - 1) as f64 } else { 0.0 };
    (0..n).map(move |i| if i + 1 == n && n > 1 { b } else { a + step * i as f64 })
}

/// `spec_utils.get_lp_filter_mask`.
fn lp_filter_mask(n_bins: usize, start: usize, stop: usize) -> Vec<f64> {
    let mut m = vec![1.0; start - 1];
    m.extend(linspace(1.0, 0.0, stop - start + 1));
    m.resize(n_bins, 0.0);
    m
}

/// `spec_utils.get_hp_filter_mask`.
fn hp_filter_mask(n_bins: usize, start: usize, stop: usize) -> Vec<f64> {
    let mut m = vec![0.0; stop + 1];
    m.extend(linspace(0.0, 1.0, 1 + start - stop));
    m.resize(n_bins, 1.0);
    m
}

/// `spec_utils.fft_lp_filter`.
fn fft_lp_filter(spec: &mut Spec, start: usize, stop: usize) {
    let mut g = 1.0f64;
    for b in start..stop {
        g -= 1.0 / (stop - start) as f64;
        spec.scale_bin(b, g as f32);
    }
    for b in stop..spec.bins {
        spec.scale_bin(b, 0.0);
    }
}

/// `spec_utils.fft_hp_filter`.
fn fft_hp_filter(spec: &mut Spec, start: usize, stop: usize) {
    let mut g = 1.0f64;
    for b in (stop + 1..=start).rev() {
        g -= 1.0 / (start - stop) as f64;
        spec.scale_bin(b, g as f32);
    }
    for b in 0..=stop {
        spec.scale_bin(b, 0.0);
    }
}

fn idx(v: Option<i64>, name: &str) -> Result<usize> {
    let v = v.with_context(|| format!("band has no {name}"))?;
    usize::try_from(v).with_context(|| format!("{name} {v}"))
}

/// `SeperateVR.spec_to_wav` / `spec_utils.cmb_spectrogram_to_wave`.
fn spec_to_wav(spec_m: &Spec, p: &ModelParam, vr51: bool, high_end: Option<&HighEnd>) -> Result<[Vec<f32>; 2]> {
    let bands = p.bands()?;
    let n = bands.len();
    // mirroring: the high end rebuilt from the mask's own spectrum below the pre-filter
    let extra = high_end.map(|he| mirroring(spec_m, he, p)).transpose()?;
    let mut offsets = Vec::with_capacity(n);
    let mut offset = 0;
    for b in &bands {
        offsets.push(offset);
        offset += b.crop_stop - b.crop_start;
    }
    let band_waves: Vec<[Vec<f32>; 2]> = std::thread::scope(|sc| {
        let jobs: Vec<_> = bands
            .iter()
            .zip(&offsets)
            .enumerate()
            .map(|(d, (b, &off))| {
                let extra = &extra;
                sc.spawn(move || -> Result<[Vec<f32>; 2]> {
                    let mut s = Spec::zeros(b.n_fft / 2 + 1, spec_m.frames);
                    let h = b.crop_stop - b.crop_start;
                    for ch in 0..2 {
                        for k in 0..h {
                            s.row_mut(ch, b.crop_start + k).copy_from_slice(spec_m.row(ch, off + k));
                        }
                    }
                    if d == n - 1 {
                        if let (Some(he), Some(extra)) = (high_end, extra) {
                            let max_bin = b.n_fft / 2;
                            for ch in 0..2 {
                                for k in 0..he.h {
                                    s.row_mut(ch, max_bin - he.h + k).copy_from_slice(extra.row(ch, k));
                                }
                            }
                        }
                        if b.hpf_start.unwrap_or(-1) > 0 {
                            let (start, stop) = (idx(b.hpf_start, "hpf_start")?, idx(b.hpf_stop, "hpf_stop")? - 1);
                            if vr51 {
                                for (bin, g) in hp_filter_mask(s.bins, start, stop).iter().enumerate() {
                                    s.scale_bin(bin, *g as f32);
                                }
                            } else {
                                fft_hp_filter(&mut s, start, stop);
                            }
                        }
                    } else {
                        let (lps, lpe) = (idx(b.lpf_start, "lpf_start")?, idx(b.lpf_stop, "lpf_stop")?);
                        if d > 0 {
                            let (start, stop) = (idx(b.hpf_start, "hpf_start")?, idx(b.hpf_stop, "hpf_stop")? - 1);
                            if vr51 {
                                for (bin, g) in hp_filter_mask(s.bins, start, stop).iter().enumerate() {
                                    s.scale_bin(bin, *g as f32);
                                }
                            } else {
                                fft_hp_filter(&mut s, start, stop);
                            }
                        }
                        if vr51 {
                            for (bin, g) in lp_filter_mask(s.bins, lps, lpe).iter().enumerate() {
                                s.scale_bin(bin, *g as f32);
                            }
                        } else {
                            fft_lp_filter(&mut s, lps, lpe);
                        }
                    }
                    let _istft = profile::span("vr.istft");
                    Ok(spectrogram_to_wave(&s, b, p, vr51))
                })
            })
            .collect();
        jobs.into_iter().map(|j| j.join().expect("band istft thread panicked")).collect::<Result<_>>()
    })?;

    let mut wave: Option<[Vec<f32>; 2]> = None;
    for (d, (b, w)) in bands.iter().zip(band_waves).enumerate() {
        let summed = match wave.take() {
            None => w,
            Some(acc) => add(acc, w)?,
        };
        if d == n - 1 {
            wave = Some(summed);
        } else {
            let next_sr = bands[d + 1].sr;
            let _resample = profile::span("vr.resample.recombine");
            let mut r = resample::librosa_resample(&summed, b.sr, next_sr, RECOMBINE_RES_TYPE)?;
            wave = Some([r.remove(0), r.remove(0)]);
        }
    }
    wave.context("model has no bands")
}

/// `np.add` of two stereo waves (UVR's band lengths line up exactly).
fn add(mut a: [Vec<f32>; 2], b: [Vec<f32>; 2]) -> Result<[Vec<f32>; 2]> {
    ensure!(a[0].len() == b[0].len(), "band waves differ in length: {} vs {}", a[0].len(), b[0].len());
    for (x, y) in a.iter_mut().zip(&b) {
        x.iter_mut().zip(y).for_each(|(u, v)| *u += v);
    }
    Ok(a)
}

/// `spec_utils.mirroring('mirroring', ...)`.
fn mirroring(spec_m: &Spec, he: &HighEnd, p: &ModelParam) -> Result<Spec> {
    let h = he.h;
    let top = usize::try_from(p.pre_filter_start - 10).context("pre_filter_start")?;
    ensure!(top >= h, "mirroring reads below bin 0");
    // numpy broadcasts the two only when the frame counts match; UVR raises otherwise.
    ensure!(spec_m.frames == he.bins.frames, "high-end mirroring: {} frames vs {} in the top band", spec_m.frames, he.bins.frames);
    let frames = spec_m.frames;
    let mut out = Spec::zeros(h, frames);
    for ch in 0..2 {
        for k in 0..h {
            // np.flip over the band [top - h, top): row k mirrors bin top - 1 - k
            let src = spec_m.row(ch, top - 1 - k);
            let input = he.bins.row(ch, k);
            for t in 0..frames {
                let mirror = Complex32::from_polar(src[t].norm(), input[t].arg());
                out.row_mut(ch, k)[t] = if input[t].norm() <= mirror.norm() { input[t] } else { mirror };
            }
        }
    }
    Ok(out)
}

/// `spec_utils.adjust_aggr`.
fn adjust_aggr(mask: &mut [f32], bins: usize, frames: usize, is_non_accom: bool, aggression: i32, p: &ModelParam) -> Result<()> {
    let mut aggr = (aggression as f64 / 100.0) * 2.0;
    if aggr == 0.0 {
        return Ok(());
    }
    if is_non_accom {
        aggr = 1.0 - aggr;
    }
    let mut per = [aggr, aggr];
    if let Some(c) = p.aggr_correction {
        per[0] += c.left;
        per[1] += c.right;
    }
    let split = p.bands()?[0].crop_stop.min(bins);
    let parts = (yojin::runtime::default_cpu_threads() / 2).clamp(1, bins);
    let bins_per_part = bins.div_ceil(parts).max(1);
    let (m0, m1) = mask.split_at_mut(bins * frames);
    std::thread::scope(|s| {
        for (ch_mask, &a) in [m0, m1].into_iter().zip(&per) {
            let (low, high) = ((1.0 + a / 3.0) as f32, (1.0 + a) as f32);
            for (chunk_idx, part) in ch_mask.chunks_mut(bins_per_part * frames).enumerate() {
                let bin0 = chunk_idx * bins_per_part;
                s.spawn(move || {
                    for (local_bin, row) in part.chunks_exact_mut(frames).enumerate() {
                        let e = if bin0 + local_bin < split { low } else { high };
                        row.iter_mut().for_each(|v| *v = v.powf(e));
                    }
                });
            }
        }
    });
    Ok(())
}

/// `spec_utils.merge_artifacts(mask, thres)` (min_range 64, fade_size 32):
/// runs of frames where every bin of both channels passes `thres` fade to 1.
/// UVR catches every error and keeps the mask unchanged; so does this.
fn merge_artifacts(mask: &mut [f32], frames: usize, thres: f32) {
    const MIN_RANGE: i64 = 64;
    const FADE: i64 = 32;
    let rows = mask.len() / frames;
    let idx: Vec<i64> = (0..frames).filter(|&t| (0..rows).all(|r| mask[r * frames + t] > thres)).map(|t| t as i64).collect();
    if idx.is_empty() {
        return; // idx[0] raises in UVR
    }
    let mut starts = vec![idx[0]];
    let mut ends = Vec::new();
    for w in idx.windows(2) {
        if w[1] - w[0] != 1 {
            ends.push(w[0]);
            starts.push(w[1]);
        }
    }
    ends.push(*idx.last().unwrap());
    let runs: Vec<(i64, i64)> = starts.into_iter().zip(ends).filter(|(s, e)| e - s > MIN_RANGE).collect();
    let n = frames as i64;
    // Python slice bounds (negative indices count from the end).
    let bounds = |a: i64, b: i64| -> (usize, usize) {
        let norm = |i: i64| if i < 0 { (i + n).max(0) } else { i.min(n) } as usize;
        let (a, b) = (norm(a), norm(b));
        (a, b.max(a))
    };
    let mut weight = vec![0.0f32; frames];
    let mut old_e: Option<i64> = None;
    for (mut s, mut e) in runs {
        if let Some(o) = old_e
            && s - o < FADE
        {
            s = o - FADE * 2;
        }
        if s != 0 {
            let (a, b) = bounds(s, s + FADE);
            if b - a != FADE as usize {
                return; // numpy cannot broadcast the fade: UVR keeps the mask
            }
            for (w, v) in weight[a..b].iter_mut().zip(linspace(0.0, 1.0, FADE as usize)) {
                *w = v as f32;
            }
        } else {
            s -= FADE;
        }
        if e != n {
            let (a, b) = bounds(e - FADE, e);
            if b - a != FADE as usize {
                return;
            }
            for (w, v) in weight[a..b].iter_mut().zip(linspace(1.0, 0.0, FADE as usize)) {
                *w = v as f32;
            }
        } else {
            e += FADE;
        }
        let (a, b) = bounds(s + FADE, e - FADE);
        weight[a..b].fill(1.0);
        old_e = Some(e);
    }
    for r in 0..rows {
        for (t, w) in weight.iter().enumerate() {
            let v = &mut mask[r * frames + t];
            *v += w * (1.0 - *v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// UVR's filter masks have exactly `n_bins` entries and ramp as linspace.
    #[test]
    fn filter_masks_match_numpy_shapes() {
        let lp = lp_filter_mask(673, 668, 672);
        assert_eq!(lp.len(), 673);
        assert_eq!(&lp[665..673], &[1.0, 1.0, 1.0, 0.75, 0.5, 0.25, 0.0, 0.0]);
        let hp = hp_filter_mask(481, 130, 85);
        assert_eq!(hp.len(), 481);
        assert_eq!(hp[85], 0.0);
        assert_eq!(hp[86], 0.0);
        assert!((hp[87] - 1.0 / 45.0).abs() < 1e-12);
        assert_eq!(hp[131], 1.0);
    }
}
