//! The host half of SubRoformer's waveform-subband frontend (MSST `sub_roformer`,
//! `frontend/subband/dsp`): each chunk's analytic signal
//! (`analytic.py` `real_to_analytic`: FFT over the chunk, bins `1..L/2` doubled,
//! bins past `L/2` zeroed, inverse FFT) split into its `factor` polyphase
//! components. The graph runs the rest: the band filters on those phases, the
//! demodulation, the network and the synthesis back to one waveform per stem
//! and channel.

use std::sync::Arc;

use anyhow::{Result, ensure};
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex64};
use serde::{Deserialize, Serialize};

use crate::{mdxc::ChunkPass, separate::profile};

/// Manifest `subband`: the model takes the chunk's analytic signal as
/// `[1, 2 channels, 2 (re, im), factor, chunk / factor]` (sample `t1 * factor + t2`
/// at `[.., t2, t1]`) and returns `[stems * 2, chunk]` (stem-major) waveforms.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ManifestSubband {
    /// Decimation factor of the subbands (`subband_factor`, `sample_rate // 800`).
    pub factor: usize,
}

/// One chunk's analytic signal into the graph input, the graph's waveforms out.
pub(crate) struct Analytic {
    chunk: usize,
    factor: usize,
    stems: usize,
    fwd: Arc<dyn RealToComplex<f64>>,
    inv: Arc<dyn ComplexToReal<f64>>,
}

/// One channel's buffers for [`Analytic::hilbert`].
struct AnalyticBuf {
    wave: Vec<f64>,
    spec: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

/// One thread's buffers for an [`Analytic`] (one per stereo channel).
pub(crate) struct AnalyticWork([AnalyticBuf; 2]);

impl Analytic {
    pub(crate) fn new(sb: &ManifestSubband, chunk: usize, stems: usize) -> Result<Self> {
        ensure!(sb.factor > 0 && chunk.is_multiple_of(sb.factor), "subband factor {} does not divide the chunk {chunk}", sb.factor);
        ensure!(chunk.is_multiple_of(2), "subband chunk {chunk} must be even");
        let mut planner = RealFftPlanner::<f64>::new();
        Ok(Self { chunk, factor: sb.factor, stems, fwd: planner.plan_fft_forward(chunk), inv: planner.plan_fft_inverse(chunk) })
    }

    /// Graph input dims for one chunk.
    pub(crate) fn input_dims(&self) -> [i64; 5] {
        [1, 2, 2, self.factor as i64, (self.chunk / self.factor) as i64]
    }

    /// Graph output dims for one chunk.
    pub(crate) fn output_dims(&self) -> [i64; 2] {
        [(self.stems * 2) as i64, self.chunk as i64]
    }

    /// Imaginary part of `x`'s analytic signal into `w.wave`: the Hilbert transform,
    /// spectrum `-j X[f]` on bins `1..L/2`, zero at DC and Nyquist. (The real part is `x`.)
    fn hilbert(&self, x: &[f32], w: &mut AnalyticBuf) {
        let n = self.chunk;
        for (d, &s) in w.wave.iter_mut().zip(x) {
            *d = f64::from(s);
        }
        self.fwd.process_with_scratch(&mut w.wave, &mut w.spec, &mut w.scratch).expect("FFT buffer sizes match the plan");
        let scale = 1.0 / n as f64;
        w.spec[0] = Complex64::default();
        w.spec[n / 2] = Complex64::default();
        for v in &mut w.spec[1..n / 2] {
            *v = Complex64::new(v.im * scale, -v.re * scale);
        }
        self.inv.process_with_scratch(&mut w.spec, &mut w.wave, &mut w.scratch).expect("FFT buffer sizes match the plan");
    }
}

impl ChunkPass for Analytic {
    type Work = AnalyticWork;

    fn work(&self) -> AnalyticWork {
        let scratch = self.fwd.get_scratch_len().max(self.inv.get_scratch_len());
        let buf =
            || AnalyticBuf { wave: vec![0.0; self.chunk], spec: self.fwd.make_output_vec(), scratch: vec![Complex64::default(); scratch] };
        AnalyticWork([buf(), buf()])
    }

    fn forward(&self, x: &[f32], n: usize, w: &mut AnalyticWork, input: &mut Vec<f32>) {
        let _span = profile::span("mdxc.analytic");
        let (chunk, factor) = (self.chunk, self.factor);
        let frames = chunk / factor;
        // Every element is written below.
        input.resize(n * 2 * 2 * chunk, 0.0);
        let [w0, w1] = &mut w.0;
        for (k, chunk_out) in input[..n * 4 * chunk].chunks_exact_mut(4 * chunk).enumerate() {
            let x0 = &x[k * 2 * chunk..][..chunk];
            let x1 = &x[(k * 2 + 1) * chunk..][..chunk];
            let (out0, out1) = chunk_out.split_at_mut(2 * chunk);
            let run_ch = |xc: &[f32], buf: &mut AnalyticBuf, out: &mut [f32]| {
                self.hilbert(xc, buf);
                let (re, im) = out.split_at_mut(chunk);
                for t1 in 0..frames {
                    for t2 in 0..factor {
                        let i = t1 * factor + t2;
                        let at = t2 * frames + t1;
                        re[at] = xc[i];
                        im[at] = buf.wave[i] as f32;
                    }
                }
            };
            std::thread::scope(|s| {
                s.spawn(|| run_ch(x0, w0, out0));
                run_ch(x1, w1, out1);
            });
        }
    }

    fn inverse(&self, y: &[f32], n: usize, _: &mut AnalyticWork, out: &mut [f32]) {
        // `[n, stems * 2, chunk]` is the `[n, stems, 2, chunk]` the overlap-add reads.
        out.copy_from_slice(&y[..n * self.stems * 2 * self.chunk]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The analytic signal of `cos(w t)` is `exp(j w t)` (an integer number of periods per chunk).
    #[test]
    fn analytic_signal_of_a_cosine_is_the_complex_exponential() {
        let (chunk, factor) = (960, 60);
        let a = Analytic::new(&ManifestSubband { factor }, chunk, 1).unwrap();
        let w = std::f64::consts::TAU * 7.0 / chunk as f64;
        let x: Vec<f32> = (0..2 * chunk).map(|i| ((i % chunk) as f64 * w).cos() as f32).collect();
        let mut input = Vec::new();
        a.forward(&x, 1, &mut a.work(), &mut input);
        assert_eq!(input.len(), 4 * chunk);
        let frames = chunk / factor;
        for c in 0..2 {
            for t in 0..chunk {
                let at = (t % factor) * frames + t / factor;
                let (re, im) = (input[c * 2 * chunk + at], input[c * 2 * chunk + chunk + at]);
                let phase = t as f64 * w;
                assert!((f64::from(re) - phase.cos()).abs() < 1e-6, "re at {t}");
                assert!((f64::from(im) - phase.sin()).abs() < 1e-6, "im at {t}");
            }
        }
    }
}
