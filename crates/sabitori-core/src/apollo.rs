//! Apollo audio restoration (UVR Audio Tools → Apollo Restore), ported from
//! the installed UVR's `lib_v5/apollo_inference.restore_process` (recovered
//! from bytecode; `tools/sabiconv/apollo_uvr.py` is the Python port the golden runs).
//!
//! `tools/convert_apollo.py` exports the network between its STFT and iSTFT
//! as an MDX-C manifest (`modelType` `"Apollo"`, one stem, STFT
//! n_fft 882 / hop 441, periodic Hann, reflect pad, unnormalized), so one
//! chunk runs through [`MdxcModel::chunk_model`] (planner, stages, guard).
//! One export per UVR chunk size (`<hash>-c<seconds>`): the graphs' frame
//! axis is static.
//!
//! The chunk loop is UVR's, quirks included: `step = C / overlap` (or `C`
//! when overlap is 0), a window of ones whose last `fade` samples are zero
//! (`linspace(1, 1)` fade-in, `linspace(0, 0)` fade-out, `fade` = 3 s or the
//! whole chunk below 3 s), one window shared by every chunk and edited in
//! place (the first chunk sets `window[..fade] = 1`, every chunk from the one
//! reaching the end sets `window[C - fade..] = 1`; both persist), reflect
//! border pad of `C - step`, `result / counter` without a clamp and
//! `np.nan_to_num` on the quotient.

use std::path::Path;

use anyhow::{Result, ensure};
use ort::session::RunOptions;
use yojin::{
    guard::MemoryGuard,
    runtime::{Runtime, SessionConfig},
};

use crate::{
    audio::{MODEL_RATE, Stereo},
    mdxc::MdxcModel,
    separate::profile,
};

/// `modelType` of a converted Apollo model's manifest.
pub const MODEL_TYPE: &str = "Apollo";
/// The output's stem name in job results (the file is `<base>_restored.<ext>`, [`output_name`]).
pub const STEM: &str = "Restored";
/// UVR's default "Overlap" (`apollo_overlap`, GUI range 0–50).
pub const DEFAULT_OVERLAP: usize = 2;
/// UVR's default "Chunk Size" in seconds (`apollo_chunk_size`, GUI range 1–50).
pub const DEFAULT_CHUNK_SECONDS: usize = 5;
/// UVR's GUI range for the overlap.
pub const MAX_OVERLAP: usize = 50;

/// A converted Apollo model, loaded.
pub struct ApolloModel {
    pub model: MdxcModel,
    /// Time the last [`restore`](Self::restore) spent inside the model, seconds.
    pub inference_seconds: f64,
}

/// `restore_process`'s chunk layout, samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    chunk: usize,
    step: usize,
    fade: usize,
    border: usize,
}

impl Layout {
    fn new(chunk: usize, overlap: usize) -> Self {
        // step = C // N if overlap else C
        let step = chunk.checked_div(overlap).unwrap_or(chunk);
        let seconds = chunk / MODEL_RATE as usize;
        // fade_sec = 3 if chunk_size >= 3 else chunk_size; fade_size = fade_sec * 44100
        let fade = seconds.min(3) * MODEL_RATE as usize;
        Self { chunk, step, fade, border: chunk - step }
    }

    /// Whether the input gets the reflect border pad (and its output the cut).
    fn padded(&self, len: usize) -> bool {
        len > 2 * self.border && self.border > 0
    }

    /// Model runs for `len` input samples.
    fn runs(&self, len: usize) -> usize {
        let len = if self.padded(len) { len + 2 * self.border } else { len };
        len.div_ceil(self.step)
    }
}

impl ApolloModel {
    /// Loads the export in `dir` as [`MdxcModel::load`] does (planned for `budget` bytes, `guard` checked
    /// after every stage).
    pub fn load(rt: &Runtime, dir: &Path, cfg: &SessionConfig, guard: &MemoryGuard, budget: u64) -> Result<Self> {
        let model = MdxcModel::load(rt, dir, cfg, guard, budget)?;
        let m = &model.manifest;
        ensure!(m.model_type == MODEL_TYPE, "{}: not an Apollo export ({})", dir.display(), m.model_type);
        ensure!(m.stems.len() == 1 && m.pad_right == 0, "{}: Apollo exports have one output and no right padding", dir.display());
        ensure!(
            m.chunk > 0 && m.chunk.is_multiple_of(MODEL_RATE as usize),
            "{}: chunk {} is not whole seconds (UVR's chunk size)",
            dir.display(),
            m.chunk
        );
        Ok(Self { model, inference_seconds: 0.0 })
    }

    /// Model runs (progress steps) [`restore`](Self::restore) makes for `len` samples.
    pub fn runs(&self, len: usize, overlap: usize) -> usize {
        Layout::new(self.model.manifest.chunk, overlap).runs(len)
    }

    /// `restore_process` on `mix` (stereo, 44.1 kHz). Every model run uses `run` (the job's
    /// [`MemoryGuard`] options); `progress` is called after each.
    pub fn restore(&mut self, mix: &Stereo, overlap: usize, run: &RunOptions, progress: &mut dyn FnMut() -> Result<()>) -> Result<Stereo> {
        ensure!(overlap <= MAX_OVERLAP, "Apollo overlap must be 0..={MAX_OVERLAP}, got {overlap}");
        let layout = Layout::new(self.model.manifest.chunk, overlap);
        let mut inference = 0.0;
        let result = {
            let mut model = self.model.chunk_model(run, &mut inference);
            restore(mix, layout, &mut |x, out| {
                model(x, 1, out)?;
                progress()
            })
        };
        self.inference_seconds = inference;
        result
    }
}

/// `F.pad(x, (left, right), mode='reflect')` for one channel.
fn reflect_pad(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let n = x.len();
    let mut out = Vec::with_capacity(left + n + right);
    out.extend((1..=left).rev().map(|k| x[k]));
    out.extend_from_slice(x);
    out.extend((1..=right).map(|k| x[n - 1 - k]));
    out
}

/// One chunk through the model: `[2, chunk]` in, `[2, chunk]` out.
type ChunkFn<'a> = dyn FnMut(&[f32], &mut [f32]) -> Result<()> + 'a;

/// The chunk loop of `restore_process`.
fn restore(mix: &Stereo, l: Layout, model: &mut ChunkFn) -> Result<Stereo> {
    ensure!(l.chunk > 0 && l.step > 0 && l.fade <= l.chunk, "invalid Apollo chunking {l:?}");
    let padded = l.padded(mix.len());
    ensure!(!mix.is_empty(), "no audio");
    let channels: [Vec<f32>; 2] = if padded {
        [reflect_pad(&mix.l, l.border, l.border), reflect_pad(&mix.r, l.border, l.border)]
    } else {
        [mix.l.clone(), mix.r.clone()]
    };
    let len = channels[0].len();
    let c = l.chunk;
    // _getWindowingArray: ones, the last `fade` samples times linspace(0, 0) (zero), the first times linspace(1, 1).
    let mut window = vec![1.0f32; c];
    window[c - l.fade..].fill(0.0);
    let mut result = [vec![0.0f32; len], vec![0.0f32; len]];
    let mut counter = vec![0.0f32; len];
    let mut part = vec![0.0f32; 2 * c];
    let mut out = vec![0.0f32; 2 * c];
    let mut i = 0;
    while i < len {
        let length = (len - i).min(c);
        for (ch, src) in channels.iter().enumerate() {
            let dst = &mut part[ch * c..(ch + 1) * c];
            let s = &src[i..i + length];
            if length == c {
                dst.copy_from_slice(s);
            } else if length > c / 2 + 1 {
                dst.copy_from_slice(&reflect_pad(s, 0, c - length));
            } else {
                dst[..length].copy_from_slice(s);
                dst[length..].fill(0.0);
            }
        }
        model(&part, &mut out)?;
        let ola = profile::span("apollo.ola");
        // The shared window: these edits persist for every later chunk.
        if i == 0 {
            window[..l.fade].fill(1.0);
        } else if i + c >= len {
            window[c - l.fade..].fill(1.0);
        }
        for (ch, dst) in result.iter_mut().enumerate() {
            let y = &out[ch * c..][..length];
            for ((d, v), w) in dst[i..i + length].iter_mut().zip(y).zip(&window) {
                *d += v * w;
            }
        }
        for (d, w) in counter[i..i + length].iter_mut().zip(&window) {
            *d += w;
        }
        drop(ola);
        i += l.step;
    }
    let (from, to) = if padded { (l.border, len - l.border) } else { (0, len) };
    // result / counter, then np.nan_to_num(nan=0.0): NaN -> 0, ±inf -> ±max float32.
    let finish = |r: &[f32]| -> Vec<f32> {
        r[from..to]
            .iter()
            .zip(&counter[from..to])
            .map(|(v, n)| {
                let q = v / n;
                if q.is_nan() {
                    0.0
                } else if q.is_infinite() {
                    f32::MAX.copysign(q)
                } else {
                    q
                }
            })
            .collect()
    };
    let [rl, rr] = &result;
    Ok(Stereo { l: finish(rl), r: finish(rr) })
}

/// Output file name of a restored input: UVR's `<base>_restored.<ext>`.
pub fn output_name(base: &str, ext: &str) -> String {
    format!("{base}_restored.{ext}")
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: usize = MODEL_RATE as usize;

    /// UVR's default chunk (5 s) with overlap 2 or more: the first chunk widens the shared window to its first
    /// 3 s, longer than the step, so no sample is left uncovered; an identity model returns the input.
    #[test]
    fn identity_model_returns_the_input() {
        let len = 23 * SR + 1234;
        let mix = Stereo { l: (0..len).map(|i| (i as f32 * 0.01).sin()).collect(), r: (0..len).map(|i| (i as f32 * 0.02).cos()).collect() };
        for overlap in [2, 3, 4] {
            let l = Layout::new(5 * SR, overlap);
            let mut calls = 0;
            let out = restore(&mix, l, &mut |x, y| {
                calls += 1;
                y.copy_from_slice(x);
                Ok(())
            })
            .unwrap();
            assert_eq!(calls, l.runs(len), "overlap {overlap}");
            assert_eq!(out.len(), len);
            let err = out.l.iter().zip(&mix.l).chain(out.r.iter().zip(&mix.r)).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-6, "overlap {overlap}: max error {err}");
        }
    }

    /// Overlap 0 (step = chunk): every chunk but the last keeps only its first 3 s; the rest is 0/0, which
    /// nan_to_num turns into silence.
    #[test]
    fn overlap_zero_leaves_silent_gaps() {
        let len = 17 * SR;
        let mix = Stereo { l: vec![0.5; len], r: vec![0.25; len] };
        let out = restore(&mix, Layout::new(5 * SR, 0), &mut |x, y| {
            y.copy_from_slice(x);
            Ok(())
        })
        .unwrap();
        // Chunks at 0, 5, 10, 15 s. From chunk 0 on the window is ones over [0, 3 s), zero after; the chunk at
        // 15 s reaches the end and turns the whole window to ones.
        assert_eq!(out.l[2 * SR], 0.5);
        assert_eq!(out.l[4 * SR], 0.0);
        assert_eq!(out.l[9 * SR], 0.0);
        assert_eq!(out.l[14 * SR], 0.0);
        assert_eq!(out.l[11 * SR], 0.5);
        assert_eq!(out.r[16 * SR], 0.25);
    }
}
