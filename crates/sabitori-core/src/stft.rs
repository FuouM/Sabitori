//! Short-time Fourier transform matching `torch.stft` / `torch.istft`
//! (`center=True`, unnormalized forward, `1/n` inverse; periodic Hann or
//! rectangular window) and `librosa.stft` / `librosa.istft`, which differ only
//! in how the signal is padded at the edges. Callers apply normalization
//! (`1/sqrt(n_fft)`, or torchaudio's [`window_norm`](Stft::window_norm)).
//!
//! [`Edges::Explicit`] frames the signal as `torch.stft(center=False)` after
//! an explicit zero pad on the left (SC-Former); its inverse is the same
//! windowed overlap-add divided by the summed squared window, cropped after
//! that pad. Either layout may drop the Nyquist bin (the inverse reads it as
//! zero).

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
    /// MATLAB's `hanning(n)`: the symmetric Hann window of `n + 2` points
    /// without its two zero ends, `0.5 * (1 - cos(2π (k + 1) / (n + 1)))`
    /// (SC-Former's, computed in f64 and rounded to f32 as it does).
    HannInterior,
}

/// Where the frames sit on the signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Edges {
    /// `center=True`: frame `t` is centred on sample `t * hop`, the signal
    /// padded by `n_fft / 2` on both sides.
    Centered(Pad),
    /// `center=False` after `left` zeros: frame `t` starts at sample
    /// `t * hop - left`; samples past the end are zeros (the caller pads the
    /// right side explicitly); the inverse crops from `left`.
    Explicit { left: usize },
}

pub struct Stft {
    pub n_fft: usize,
    pub hop: usize,
    pad: Pad,
    /// Samples before the signal's start where frame 0 begins.
    left: usize,
    /// Padding the frame count assumes after the signal's end.
    right: usize,
    /// Bins per frame: `n_fft / 2 + 1`, or `n_fft / 2` without Nyquist.
    bins: usize,
    window: Vec<f32>,
    inv_window: Vec<f32>,
    window_sq: Vec<f32>,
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
    env_frames: usize,
}

impl Stft {
    /// Periodic Hann window.
    pub fn new(n_fft: usize, hop: usize, pad: Pad) -> Self {
        Self::with_window(n_fft, hop, pad, Window::Hann)
    }

    /// Centred frames with every bin.
    pub fn with_window(n_fft: usize, hop: usize, pad: Pad, window: Window) -> Self {
        Self::with_layout(n_fft, hop, Edges::Centered(pad), window, true)
    }

    /// `nyquist = false` drops bin `n_fft / 2` from every frame.
    pub fn with_layout(n_fft: usize, hop: usize, edges: Edges, window: Window, nyquist: bool) -> Self {
        assert!(n_fft.is_multiple_of(2) && hop > 0 && hop <= n_fft, "n_fft must be even and hop in 1..=n_fft");
        let mut planner = RealFftPlanner::<f32>::new();
        let window = match window {
            Window::Hann => (0..n_fft).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n_fft as f64).cos()) as f32).collect(),
            Window::Rect => vec![1.0; n_fft],
            // sc_former.py: 0.5 * (1 - cos(2 * pi * (arange(n) + 1) / (n + 1))) in float64, then .float()
            Window::HannInterior => {
                (0..n_fft).map(|i| (0.5 * (1.0 - (std::f64::consts::TAU * (i + 1) as f64 / (n_fft + 1) as f64).cos())) as f32).collect()
            }
        };
        let (pad, left, right) = match edges {
            Edges::Centered(pad) => (pad, n_fft / 2, n_fft / 2),
            Edges::Explicit { left } => (Pad::Zeros, left, 0),
        };
        let bins = n_fft / 2 + usize::from(nyquist);
        let scale = 1.0 / n_fft as f32;
        let inv_window = window.iter().map(|&w| w * scale).collect();
        let window_sq = window.iter().map(|&w| w * w).collect();
        Self {
            n_fft,
            hop,
            pad,
            left,
            right,
            bins,
            window,
            inv_window,
            window_sq,
            fwd: planner.plan_fft_forward(n_fft),
            inv: planner.plan_fft_inverse(n_fft),
        }
    }

    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Frames for a signal of `len` samples.
    pub fn frames(&self, len: usize) -> usize {
        let padded = self.left + len + self.right;
        assert!(padded >= self.n_fft, "a signal of {len} samples has no full frame");
        1 + (padded - self.n_fft) / self.hop
    }

    /// The longest output [`inverse`](Self::inverse) writes for `frames`
    /// frames: up to the end of the last frame, after the left padding.
    pub fn inverse_len_max(&self, frames: usize) -> usize {
        (self.n_fft + self.hop * (frames - 1)).saturating_sub(self.left)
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
            spec: vec![Complex32::default(); self.n_fft / 2 + 1],
            scratch: vec![Complex32::default(); scratch],
            ola: Vec::new(),
            env: Vec::new(),
            env_frames: 0,
        }
    }

    /// Computes frame `t` of `x` into `w.spec` and returns its [`bins`](Self::bins) bins.
    pub fn forward_frame<'w>(&self, x: &[f32], t: usize, w: &'w mut StftWork) -> &'w [Complex32] {
        let left = self.left as isize;
        let len = x.len() as isize;
        assert!(self.pad == Pad::Zeros || len > left, "reflect padding needs more than n_fft/2 samples");
        let start = (t * self.hop) as isize - left;
        if start >= 0 && (start as usize) + self.n_fft <= x.len() {
            let src = &x[start as usize..start as usize + self.n_fft];
            for ((dst, &v), &win) in w.frame.iter_mut().zip(src).zip(&self.window) {
                *dst = v * win;
            }
        } else {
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
        }
        self.fwd.process_with_scratch(&mut w.frame, &mut w.spec, &mut w.scratch).expect("buffer sizes come from the plan");
        &w.spec[..self.bins]
    }

    /// Calls `emit(frame_index, bins)` for every frame of `x` ([`bins`](Self::bins) bins).
    pub fn forward(&self, x: &[f32], w: &mut StftWork, mut emit: impl FnMut(usize, &[Complex32])) {
        for t in 0..self.frames(x.len()) {
            emit(t, self.forward_frame(x, t, w));
        }
    }

    /// Inverts `frames` frames into `out`: the windowed overlap-add divided
    /// by the summed squared window, from the signal's first sample. Centred,
    /// as `torch.istft(length=out.len())`: `hop * (frames - 1)` is the length
    /// without `length`, and `out` may run up to half a frame past it
    /// ([`inverse_len_max`](Self::inverse_len_max)).
    /// `fill(t, bins)` writes frame `t`'s spectrum ([`bins`](Self::bins)
    /// bins); bins it leaves untouched, and a dropped Nyquist bin, are zero.
    pub fn inverse(&self, frames: usize, w: &mut StftWork, out: &mut [f32], mut fill: impl FnMut(usize, &mut [Complex32])) {
        let n = self.n_fft;
        let span = n + self.hop * (frames - 1);
        assert!(out.len() <= self.inverse_len_max(frames), "inverse output past the last frame");
        w.ola.clear();
        w.ola.resize(span, 0.0);
        if w.env_frames != frames {
            w.env.clear();
            w.env.resize(span, 0.0);
            for t in 0..frames {
                let off = t * self.hop;
                for (e, &w2) in w.env[off..off + n].iter_mut().zip(&self.window_sq) {
                    *e += w2;
                }
            }
            w.env_frames = frames;
        }
        for t in 0..frames {
            w.spec.fill(Complex32::default());
            fill(t, &mut w.spec[..self.bins]);
            // irfft ignores the imaginary part of DC and Nyquist; realfft insists they are zero.
            w.spec[0].im = 0.0;
            w.spec[n / 2].im = 0.0;
            self.inv.process_with_scratch(&mut w.spec, &mut w.frame, &mut w.scratch).expect("buffer sizes come from the plan");
            let off = t * self.hop;
            for ((o, &v), &win) in w.ola[off..off + n].iter_mut().zip(&w.frame).zip(&self.inv_window) {
                *o += v * win;
            }
        }
        let left = self.left;
        let out_len = out.len();
        for ((o, &ola), &e) in out.iter_mut().zip(&w.ola[left..left + out_len]).zip(&w.env[left..left + out_len]) {
            *o = if e > 1e-11 { ola / e } else { 0.0 };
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

    /// SC-Former's layout at n_fft 4, hop 2: zeros on the left, frames
    /// without centring, the interior Hann window, no Nyquist bin.
    fn explicit(left: usize) -> Stft {
        Stft::with_layout(4, 2, Edges::Explicit { left }, Window::HannInterior, false)
    }

    #[test]
    fn hann_interior_is_matlabs_hanning() {
        // 0.5 * (1 - cos(2π k / 5)), k = 1..=4
        let a = 0.5 * (1.0 - (0.4 * std::f64::consts::PI).cos());
        let b = 0.5 * (1.0 - (0.8 * std::f64::consts::PI).cos());
        assert_eq!(explicit(2).window, [a as f32, b as f32, b as f32, a as f32]);
        assert!((a - 0.345_491_502_8).abs() < 1e-9 && (b - 0.904_508_497_2).abs() < 1e-9);
    }

    #[test]
    fn explicit_frames_start_after_the_left_pad() {
        // x = [0..8), left 2: padded [0, 0, 0, 1, .., 7]; frames 1 + (2 + 8 - 4) / 2 = 4,
        // frame t = padded[2t..2t + 4], bins 0 and 1 only.
        let stft = explicit(2);
        let (a, b) = (stft.window[0], stft.window[1]);
        let x: Vec<f32> = (0..8).map(|i| i as f32).collect();
        assert_eq!(stft.frames(x.len()), 4);
        let mut w = stft.work();
        let mut frames = Vec::new();
        stft.forward(&x, &mut w, |_, s| frames.push(s.to_vec()));
        assert_eq!(frames.len(), 4);
        assert!(frames.iter().all(|f| f.len() == 2));
        let close = |got: f32, want: f32| assert!((got - want).abs() < 1e-5, "{got} != {want}");
        // frame 0 = [0, 0, 0, 1] · w: DC = w3, bin 1 = Σ v_k e^{-iπk/2} = w3 · e^{-3iπ/2} = i·w3
        close(frames[0][0].re, a);
        close(frames[0][0].im, 0.0);
        close(frames[0][1].re, 0.0);
        close(frames[0][1].im, a);
        // frame 1 = [0, 1, 2, 3] · w: DC = b + 2b + 3a
        close(frames[1][0].re, 3.0 * b + 3.0 * a);
        // frame 3 = [4, 5, 6, 7] · w: DC = 11 (a + b)
        close(frames[3][0].re, 11.0 * (a + b));
    }

    #[test]
    fn explicit_layout_counts_sc_formers_frames() {
        // sc_former.py at chunk 352800: frames = ceil(L / hop) + n_fft / hop - 1 = 348 (even),
        // pad_left = n_fft - hop, pad_right = (frames - 1) * hop + n_fft - pad_left - L = 3552.
        let stft = Stft::with_layout(4096, 1024, Edges::Explicit { left: 3072 }, Window::HannInterior, false);
        assert_eq!(stft.bins(), 2048);
        assert_eq!(stft.frames(352_800 + 3552), 348);
        assert_eq!(stft.inverse_len_max(348), 352_800 + 3552);
    }

    #[test]
    fn explicit_round_trip_reconstructs_the_signal() {
        let stft = Stft::with_layout(1024, 256, Edges::Explicit { left: 768 }, Window::HannInterior, true);
        let len = 256 * 40;
        let x: Vec<f32> = (0..len).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let mut padded = x.clone();
        padded.resize(len + 256, 0.0); // right pad to the end of the last frame
        let mut w = stft.work();
        let mut frames = Vec::new();
        stft.forward(&padded, &mut w, |_, s| frames.push(s.to_vec()));
        assert_eq!(frames.len(), stft.frames(padded.len()));
        let mut y = vec![0.0; len];
        stft.inverse(frames.len(), &mut w, &mut y, |t, s| s.copy_from_slice(&frames[t]));
        let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-5, "max error {err}");
    }

    #[test]
    fn dropped_nyquist_is_a_zero_bin() {
        // Forward: the full transform's first n_fft / 2 bins. Inverse: the full inverse with Nyquist zeroed
        // (sc_former.py istft: F.pad(x, (0, 0, 0, 1)) before irfft).
        let full = Stft::with_layout(1024, 256, Edges::Explicit { left: 768 }, Window::HannInterior, true);
        let cut = Stft::with_layout(1024, 256, Edges::Explicit { left: 768 }, Window::HannInterior, false);
        let x: Vec<f32> = (0..256 * 41).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let (mut wf, mut wc) = (full.work(), cut.work());
        let (mut a, mut b) = (Vec::new(), Vec::new());
        full.forward(&x, &mut wf, |_, s| a.push(s.to_vec()));
        cut.forward(&x, &mut wc, |_, s| b.push(s.to_vec()));
        assert!(a.iter().zip(&b).all(|(a, b)| b.len() == 512 && a[..512] == b[..]));
        let mut ya = vec![0.0; 256 * 40];
        let mut yb = ya.clone();
        full.inverse(a.len(), &mut wf, &mut ya, |t, s| {
            s[..512].copy_from_slice(&a[t][..512]);
        });
        cut.inverse(b.len(), &mut wc, &mut yb, |t, s| s.copy_from_slice(&b[t]));
        assert_eq!(ya, yb);
    }

    #[test]
    fn window_norm_is_torchaudios() {
        // periodic Hann: sum w^2 = 3n/8 (768 for n_fft 2048)
        assert!((Stft::new(2048, 512, Pad::Zeros).window_norm() - 768f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn inverse_reuses_cached_env_and_updates_on_frame_change() {
        let stft = Stft::new(16, 4, Pad::Reflect);
        let mut w = stft.work();
        for frames in [8usize, 8, 12, 8] {
            let len = 4 * (frames - 1);
            let x: Vec<f32> = (0..len).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
            let mut specs = Vec::new();
            stft.forward(&x, &mut w, |_, s| specs.push(s.to_vec()));
            let mut y = vec![0.0; len];
            stft.inverse(specs.len(), &mut w, &mut y, |t, s| s.copy_from_slice(&specs[t]));
            let err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-5, "frames={frames}: max error {err}");
        }
    }
}
