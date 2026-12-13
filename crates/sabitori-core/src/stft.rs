//! Short-time Fourier transform matching `torch.stft` / `torch.istft`
//! (`center=True`, unnormalized forward, `1/n` inverse; periodic Hann or
//! rectangular window) and `librosa.stft` / `librosa.istft`, which differ only
//! in how the signal is padded at the edges. Callers apply normalization
//! (`1/sqrt(n_fft)`, or torchaudio's [`window_norm`](Stft::window_norm)).

use std::sync::Arc;

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};

/// Edge padding for the centred frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pad {
    /// `torch.stft` default.
    Reflect,
    /// `librosa.stft` (0.9+) default.
    Zeros,
}

/// Analysis/synthesis window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Window {
    /// `torch.hann_window(periodic=True)`, scipy `hann` with `fftbins=True`.
    Hann,
    /// `torch.stft(window=None)`: all ones.
    Rect,
}

pub struct Stft {
    pub n_fft: usize,
    pub hop: usize,
    pad: Pad,
    window: Vec<f32>,
    fwd: Arc<dyn RealToComplex<f32>>,
    inv: Arc<dyn ComplexToReal<f32>>,
}

/// Reusable buffers for one thread's transforms.
pub struct StftWork {
    frame: Vec<f32>,
    spec: Vec<Complex32>,
    scratch: Vec<Complex32>,
    ola: Vec<f32>,
    env: Vec<f32>,
}

impl Stft {
    /// Periodic Hann window.
    pub fn new(n_fft: usize, hop: usize, pad: Pad) -> Self {
        Self::with_window(n_fft, hop, pad, Window::Hann)
    }

    pub fn with_window(n_fft: usize, hop: usize, pad: Pad, window: Window) -> Self {
        assert!(n_fft.is_multiple_of(2) && hop > 0 && hop <= n_fft, "n_fft must be even and hop in 1..=n_fft");
        let mut planner = RealFftPlanner::<f32>::new();
        let window = match window {
            Window::Hann => (0..n_fft).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n_fft as f64).cos()) as f32).collect(),
            Window::Rect => vec![1.0; n_fft],
        };
        Self { n_fft, hop, pad, window, fwd: planner.plan_fft_forward(n_fft), inv: planner.plan_fft_inverse(n_fft) }
    }

    pub fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Frames for a signal of `len` samples.
    pub fn frames(&self, len: usize) -> usize {
        1 + len / self.hop
    }

    /// torchaudio's `normalized=True` factor (`window.pow(2).sum().sqrt()`):
    /// its spectrogram divides by it, its inverse multiplies by it.
    pub fn window_norm(&self) -> f32 {
        self.window.iter().map(|&w| f64::from(w) * f64::from(w)).sum::<f64>().sqrt() as f32
    }

    pub fn work(&self) -> StftWork {
        let scratch = self.fwd.get_scratch_len().max(self.inv.get_scratch_len());
        StftWork {
            frame: vec![0.0; self.n_fft],
            spec: vec![Complex32::default(); self.bins()],
            scratch: vec![Complex32::default(); scratch],
            ola: Vec::new(),
            env: Vec::new(),
        }
    }

    /// Calls `emit(frame_index, bins)` for every frame of `x`.
    pub fn forward(&self, x: &[f32], w: &mut StftWork, mut emit: impl FnMut(usize, &[Complex32])) {
        let half = (self.n_fft / 2) as isize;
        let len = x.len() as isize;
        assert!(self.pad == Pad::Zeros || len > half, "reflect padding needs more than n_fft/2 samples");
        for t in 0..self.frames(x.len()) {
            let start = (t * self.hop) as isize - half;
            for (k, (dst, win)) in w.frame.iter_mut().zip(&self.window).enumerate() {
                let mut i = start + k as isize;
                let v = if (0..len).contains(&i) {
                    x[i as usize]
                } else {
                    match self.pad {
                        Pad::Zeros => 0.0,
                        Pad::Reflect => {
                            if i < 0 {
                                i = -i;
                            } else {
                                i = 2 * (len - 1) - i;
                            }
                            x[i as usize]
                        }
                    }
                };
                *dst = v * win;
            }
            self.fwd.process_with_scratch(&mut w.frame, &mut w.spec, &mut w.scratch).expect("buffer sizes come from the plan");
            emit(t, &w.spec);
        }
    }

    /// Inverts `frames` frames into `out`: the centred signal, as
    /// `torch.istft(length=out.len())`; `hop * (frames - 1)` is the length
    /// without `length`, and `out` may run up to half a frame past it.
    /// `fill(t, bins)` writes frame `t`'s spectrum; bins it leaves untouched
    /// are zero.
    pub fn inverse(&self, frames: usize, w: &mut StftWork, out: &mut [f32], mut fill: impl FnMut(usize, &mut [Complex32])) {
        let n = self.n_fft;
        let span = n + self.hop * (frames - 1);
        assert!(out.len() <= self.hop * (frames - 1) + n / 2, "inverse output past the last frame");
        w.ola.clear();
        w.ola.resize(span, 0.0);
        w.env.clear();
        w.env.resize(span, 0.0);
        let scale = 1.0 / n as f32;
        for t in 0..frames {
            w.spec.fill(Complex32::default());
            fill(t, &mut w.spec);
            // irfft ignores the imaginary part of DC and Nyquist; realfft insists they are zero.
            w.spec[0].im = 0.0;
            w.spec[n / 2].im = 0.0;
            self.inv.process_with_scratch(&mut w.spec, &mut w.frame, &mut w.scratch).expect("buffer sizes come from the plan");
            let off = t * self.hop;
            for (k, (v, win)) in w.frame.iter().zip(&self.window).enumerate() {
                w.ola[off + k] += v * scale * win;
                w.env[off + k] += win * win;
            }
        }
        let half = n / 2;
        for (i, o) in out.iter_mut().enumerate() {
            let e = w.env[half + i];
            *o = if e > 1e-11 { w.ola[half + i] / e } else { 0.0 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_reconstructs_the_signal() {
        for pad in [Pad::Reflect, Pad::Zeros] {
            let stft = Stft::new(1024, 256, pad);
            let len = 256 * 40;
            let x: Vec<f32> = (0..len).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
            let mut w = stft.work();
            let mut frames = Vec::new();
            stft.forward(&x, &mut w, |_, s| frames.push(s.to_vec()));
            let mut y = vec![0.0; 256 * (frames.len() - 1)];
            stft.inverse(frames.len(), &mut w, &mut y, |t, s| s.copy_from_slice(&frames[t]));
            let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-5, "{pad:?}: max error {err}");
        }
    }

    #[test]
    fn reflect_padding_matches_torch_layout() {
        // torch.stft(center=True) of x=[0..8) with n_fft=4, hop=2: frame 0 is
        // reflect-padded [2, 1, 0, 1] · window; its DC bin is Σ x·w.
        let stft = Stft::new(4, 2, Pad::Reflect);
        let x: Vec<f32> = (0..8).map(|i| i as f32).collect();
        let mut w = stft.work();
        let mut dc = Vec::new();
        stft.forward(&x, &mut w, |_, s| dc.push(s[0].re));
        // periodic Hann n=4: [0, 0.5, 1, 0.5]
        assert_eq!(dc.len(), 5);
        assert!((dc[0] - (1.0 * 0.5 + 0.0 * 1.0 + 1.0 * 0.5)).abs() < 1e-6);
        // Last frame centred on sample 8 = len: reflect gives [6, 7, 6, 5].
        assert!((dc[4] - (7.0 * 0.5 + 6.0 * 1.0 + 5.0 * 0.5)).abs() < 1e-6);
    }

    #[test]
    fn inverse_length_runs_past_the_last_frame_centre() {
        // Bandit: 264600 samples, hop 512 -> 517 frames whose centres end at 264192;
        // torch.istft(length=264600) keeps the half frame after it.
        let stft = Stft::new(1024, 256, Pad::Zeros);
        let len = 256 * 40 + 300;
        let x: Vec<f32> = (0..len).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let mut w = stft.work();
        let mut frames = Vec::new();
        stft.forward(&x, &mut w, |_, s| frames.push(s.to_vec()));
        assert_eq!(frames.len(), 42); // centres end at 256 * 41 = 10496 < 10540
        let mut y = vec![0.0; len];
        stft.inverse(frames.len(), &mut w, &mut y, |t, s| s.copy_from_slice(&frames[t]));
        let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-5, "max error {err}");
    }

    #[test]
    fn window_norm_is_torchaudios() {
        // periodic Hann: sum w^2 = 3n/8 (768 for n_fft 2048)
        assert!((Stft::new(2048, 512, Pad::Zeros).window_norm() - 768f32.sqrt()).abs() < 1e-5);
    }
}
