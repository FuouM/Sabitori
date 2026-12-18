//! UVR's ensemble and secondary-model blending (`lib_v5/spec_utils.py`):
//! `ensemble_inputs` with its `average_audio` / `ensembling` paths, `to_shape`,
//! `normalize` and `average_dual_sources`, on in-memory stems instead of the
//! temporary wav files UVR reads back.
//!
//! Min/Max Spec run `librosa.stft` (n_fft 2048, hop 1024, centred, zero
//! padding, periodic Hann) like librosa: the frames are transformed in f64 and
//! rounded to complex64, and bins are compared by [`magnitude`], `np.abs` of
//! complex64 as UVR's numpy computes it, so the same bins are picked as in UVR.
//! The inverse is [`Stft::inverse`].

use std::sync::Arc;

use anyhow::{Result, ensure};
use realfft::{
    RealFftPlanner, RealToComplex,
    num_complex::{Complex32, Complex64},
};

use crate::{
    audio::Stereo,
    stft::{Pad, Stft},
};

/// `ensemble_inputs`' spectrogram parameters (`wave_to_spectrogram_no_mp`).
const N_FFT: usize = 2048;
const HOP: usize = 1024;

/// One ensemble algorithm (`gui_data/constants.py` `MAX_SPEC`, `MIN_SPEC`,
/// `AUDIO_AVERAGE`; `ENSEMBLE_TYPE_4_STEM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Algorithm {
    MaxSpec,
    MinSpec,
    Average,
}

impl Algorithm {
    pub const ALL: [Self; 3] = [Self::MaxSpec, Self::MinSpec, Self::Average];

    /// UVR's name, as stored in its settings.
    pub const fn uvr_name(self) -> &'static str {
        match self {
            Self::MaxSpec => "Max Spec",
            Self::MinSpec => "Min Spec",
            Self::Average => "Average",
        }
    }

    pub fn from_uvr(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|a| a.uvr_name() == name)
    }

    /// An `ENSEMBLE_TYPE` pair `"<primary stem>/<secondary stem>"` (e.g.
    /// `"Max Spec/Min Spec"`), split as `Ensembler` does with `partition("/")`.
    pub fn from_uvr_pair(pair: &str) -> Option<(Self, Self)> {
        let (primary, secondary) = pair.split_once('/')?;
        Some((Self::from_uvr(primary)?, Self::from_uvr(secondary)?))
    }
}

/// Which input wins per bin (spectrogram) or per sample (waveform).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Select {
    /// `np.where(|x_i| <= |acc|, x_i, acc)`
    Min,
    /// `np.where(|x_i| >= |acc|, x_i, acc)`
    Max,
}

impl Select {
    /// Whether the new input `x` replaces the running pick `acc`; ties go to `x`.
    fn takes(self, x: f32, acc: f32) -> bool {
        match self {
            Self::Min => x <= acc,
            Self::Max => x >= acc,
        }
    }
}

/// `spec_utils.ensemble_inputs` without the file I/O and `normalize`: Average
/// is [`average`]; Min/Max Spec are [`spec_ensemble`], or [`wave_ensemble`]
/// when `wave` (UVR's "Ensemble Wavforms" option; Average ignores it, as in
/// UVR). UVR only ensembles two or more outputs.
pub fn ensemble(inputs: &[&Stereo], algorithm: Algorithm, wave: bool) -> Result<Stereo> {
    ensure!(inputs.len() >= 2, "an ensemble needs at least two inputs, got {}", inputs.len());
    let select = match algorithm {
        Algorithm::Average => return Ok(average(inputs)),
        Algorithm::MaxSpec => Select::Max,
        Algorithm::MinSpec => Select::Min,
    };
    Ok(if wave { wave_ensemble(inputs, select) } else { spec_ensemble(inputs, select) })
}

/// `spec_utils.average_audio`: every input zero-padded to the longest, summed
/// in f32 starting from the (first) longest input, then the others in order,
/// and divided by the count.
fn average(inputs: &[&Stereo]) -> Stereo {
    let Some(longest) = longest(inputs) else { return Stereo::default() };
    let mut sum = inputs[longest].clone();
    let n = inputs.len() as f32;
    for (i, x) in inputs.iter().enumerate() {
        if i == longest {
            continue;
        }
        for (acc, src) in sum.channels_mut().into_iter().zip(x.channels()) {
            // Past `src`'s end the padded input adds 0.0, which leaves the sum unchanged.
            for (a, &s) in acc.iter_mut().zip(src) {
                *a += s;
            }
        }
    }
    for c in sum.channels_mut() {
        for v in c.iter_mut() {
            *v /= n;
        }
    }
    sum
}

/// `ensembling(a, specs, is_wavs=True)` + `to_shape`: per sample, over the
/// shortest input's length, the input with the smallest/largest |value|;
/// zero-padded to the longest input.
fn wave_ensemble(inputs: &[&Stereo], select: Select) -> Stereo {
    let Some(longest) = longest(inputs) else { return Stereo::default() };
    let len = inputs.iter().map(|x| x.len()).min().unwrap_or(0);
    let mut out = Stereo::zeros(inputs[longest].len());
    for (ch, dst) in out.channels_mut().into_iter().enumerate() {
        for (j, d) in dst[..len].iter_mut().enumerate() {
            let mut acc = inputs[0].channels()[ch][j];
            for x in &inputs[1..] {
                let v = x.channels()[ch][j];
                if select.takes(v.abs(), acc.abs()) {
                    acc = v;
                }
            }
            *d = acc;
        }
    }
    out
}

/// `spectrogram_to_wave_no_mp(ensembling(a, specs))` + `to_shape`: per STFT
/// bin, over the shortest input's frames, the input with the smallest/largest
/// magnitude; the inverse is `hop * (frames - 1)` samples, zero-padded to the
/// longest input.
fn spec_ensemble(inputs: &[&Stereo], select: Select) -> Stereo {
    let Some(longest) = longest(inputs) else { return Stereo::default() };
    let stft = Stft::new(N_FFT, HOP, Pad::Zeros);
    let frames = inputs.iter().map(|x| stft.frames(x.len())).min().unwrap_or(1);
    let mut out = Stereo::zeros(inputs[longest].len());
    let stft = &stft;
    std::thread::scope(|s| {
        for (ch, dst) in out.channels_mut().into_iter().enumerate() {
            s.spawn(move || {
                let mut analysis = Analysis::new();
                let mut w = stft.work();
                let mut other = vec![Complex32::default(); stft.bins()];
                stft.inverse(frames, &mut w, &mut dst[..HOP * (frames - 1)], |t, bins| {
                    analysis.frame(inputs[0].channels()[ch], t, bins);
                    for x in &inputs[1..] {
                        analysis.frame(x.channels()[ch], t, &mut other);
                        for (acc, &v) in bins.iter_mut().zip(&other) {
                            if select.takes(magnitude(v), magnitude(*acc)) {
                                *acc = v;
                            }
                        }
                    }
                });
            });
        }
    });
    out
}

/// `spec_utils.to_shape` for stereo: zero-pads `x` to `len` samples (UVR's
/// `np.pad` fails on a negative pad; so does this).
pub fn to_shape(x: &Stereo, len: usize) -> Stereo {
    assert!(len >= x.len(), "to_shape pads only: {} samples to {len}", x.len());
    let mut out = x.clone();
    for c in out.channels_mut() {
        c.resize(len, 0.0);
    }
    out
}

/// `spec_utils.normalize`: with `enabled` (UVR's "Normalize output"), a peak
/// above 1.0 is scaled to 1.0 (`wave /= max|wave|` in f32); otherwise unchanged.
pub fn normalize(x: &mut Stereo, enabled: bool) {
    let peak = x.peak();
    if peak > 1.0 && enabled {
        for c in x.channels_mut() {
            for v in c.iter_mut() {
                *v /= peak;
            }
        }
    }
}

/// `spec_utils.average_dual_sources(stem, secondary, value)`: the secondary
/// model blend `stem * value + secondary * (1 - value)` (numpy: f32 arrays
/// times the f32-rounded Python floats), the shorter zero-padded to the longer.
pub fn average_dual_sources(stem: &Stereo, secondary: &Stereo, value: f64) -> Stereo {
    let len = stem.len().max(secondary.len());
    let (va, vb) = (value as f32, (1.0 - value) as f32);
    let mut out = Stereo::zeros(len);
    let blend = |dst: &mut [f32], x: &[f32], y: &[f32]| {
        let common = x.len().min(y.len());
        for ((d, &a), &b) in dst[..common].iter_mut().zip(&x[..common]).zip(&y[..common]) {
            *d = a * va + b * vb;
        }
        for (d, &a) in dst[common..x.len()].iter_mut().zip(&x[common..]) {
            *d = a * va;
        }
        for (d, &b) in dst[common..y.len()].iter_mut().zip(&y[common..]) {
            *d = b * vb;
        }
    };
    blend(&mut out.l, &stem.l, &secondary.l);
    blend(&mut out.r, &stem.r, &secondary.r);
    out
}

/// `np.abs` of a complex64 value in UVR's numpy 1.22.4: `npy_hypotf`, i.e. the
/// C runtime's `hypotf` (UCRT: a double-precision hypot rounded to f32). On
/// AVX-512F CPUs numpy 1.22, and numpy >= 2 always, use
/// `max * sqrt(1 + (min / max)^2)` instead, which rounds differently in about
/// a third of the bins.
pub fn magnitude(z: Complex32) -> f32 {
    f64::from(z.re).hypot(f64::from(z.im)) as f32
}

/// Index of the first longest input (`wave_shapes.index(max(wave_shapes))`).
fn longest(inputs: &[&Stereo]) -> Option<usize> {
    let max = inputs.iter().map(|x| x.len()).max()?;
    inputs.iter().position(|x| x.len() == max)
}

/// librosa's forward STFT for one frame: f32 samples times the f64 periodic
/// Hann window (`scipy.signal.get_window('hann', 2048, fftbins=True)`), an
/// f64 real FFT, rounded to complex64.
struct Analysis {
    fft: Arc<dyn RealToComplex<f64>>,
    window: Vec<f64>,
    frame: Vec<f64>,
    spec: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

impl Analysis {
    fn new() -> Self {
        let fft = RealFftPlanner::<f64>::new().plan_fft_forward(N_FFT);
        // scipy `general_cosine(N + 1, [0.5, 0.5])[:N]`: 0.5 + 0.5·cos(fac), fac = linspace(-π, π, N + 1).
        let step = 2.0 * std::f64::consts::PI / N_FFT as f64;
        let window = (0..N_FFT).map(|n| 0.5 + 0.5 * (n as f64 * step - std::f64::consts::PI).cos()).collect();
        let scratch = vec![Complex64::default(); fft.get_scratch_len()];
        Self { window, frame: vec![0.0; N_FFT], spec: vec![Complex64::default(); N_FFT / 2 + 1], scratch, fft }
    }

    /// Frame `t` of `x` (centred: it starts at `t * hop - n_fft / 2`, zeros outside `x`).
    fn frame(&mut self, x: &[f32], t: usize, out: &mut [Complex32]) {
        let start = (t * HOP) as isize - (N_FFT / 2) as isize;
        if start >= 0 && (start as usize) + N_FFT <= x.len() {
            let src = &x[start as usize..start as usize + N_FFT];
            for ((dst, &v), &win) in self.frame.iter_mut().zip(src).zip(&self.window) {
                *dst = win * v as f64;
            }
        } else {
            for (k, (dst, &win)) in self.frame.iter_mut().zip(&self.window).enumerate() {
                let i = start + k as isize;
                let v = if (0..x.len() as isize).contains(&i) { x[i as usize] } else { 0.0 };
                *dst = win * v as f64;
            }
        }
        self.fft.process_with_scratch(&mut self.frame, &mut self.spec, &mut self.scratch).expect("buffer sizes come from the plan");
        for (o, s) in out.iter_mut().zip(&self.spec) {
            *o = Complex32::new(s.re as f32, s.im as f32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stereo(l: &[f32], r: &[f32]) -> Stereo {
        Stereo { l: l.to_vec(), r: r.to_vec() }
    }

    fn noise(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).max(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                s as f32 / u32::MAX as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn pair_names_parse_like_uvr() {
        assert_eq!(Algorithm::from_uvr_pair("Max Spec/Min Spec"), Some((Algorithm::MaxSpec, Algorithm::MinSpec)));
        assert_eq!(Algorithm::from_uvr_pair("Average/Average"), Some((Algorithm::Average, Algorithm::Average)));
        assert_eq!(Algorithm::from_uvr("Min Spec"), Some(Algorithm::MinSpec));
        assert_eq!(Algorithm::from_uvr_pair("Max Spec"), None);
    }

    #[test]
    fn average_pads_and_divides() {
        let a = stereo(&[1.0, 2.0], &[3.0, 4.0]);
        let b = stereo(&[1.0, 1.0, 1.0], &[0.0, 0.0, 3.0]);
        let out = average(&[&a, &b]);
        assert_eq!(out, stereo(&[1.0, 1.5, 0.5], &[1.5, 2.0, 1.5]));
    }

    #[test]
    fn wave_ensemble_trims_then_pads_and_ties_go_to_later_inputs() {
        let a = stereo(&[1.0, -2.0, 3.0, 9.0], &[0.5, 0.5, 0.5, 9.0]);
        let b = stereo(&[-1.0, 1.0, -4.0], &[0.25, -0.5, 1.0]);
        assert_eq!(wave_ensemble(&[&a, &b], Select::Max), stereo(&[-1.0, -2.0, -4.0, 0.0], &[0.5, -0.5, 1.0, 0.0]));
        assert_eq!(wave_ensemble(&[&a, &b], Select::Min), stereo(&[-1.0, 1.0, 3.0, 0.0], &[0.25, -0.5, 0.5, 0.0]));
    }

    #[test]
    fn spec_ensemble_of_one_signal_reconstructs_it() {
        let len = HOP * 20 + 300;
        let x = stereo(&noise(len, 1), &noise(len, 2));
        let out = spec_ensemble(&[&x, &x], Select::Min);
        assert_eq!(out.len(), len);
        // The inverse covers hop * floor(len / hop) samples; the rest is padding.
        let n = HOP * 20;
        for (o, i) in out.channels().into_iter().zip(x.channels()) {
            let err = o[..n].iter().zip(i).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-5, "max error {err}");
            assert!(o[n..].iter().all(|&v| v == 0.0));
        }
    }

    #[test]
    fn dual_sources_blend_with_padding() {
        let a = stereo(&[1.0, 1.0], &[2.0, 2.0]);
        let b = stereo(&[0.0, 0.0, 4.0], &[1.0, 1.0, 1.0]);
        let out = average_dual_sources(&a, &b, 0.75);
        assert_eq!(out, stereo(&[0.75, 0.75, 1.0], &[1.75, 1.75, 0.25]));
    }

    #[test]
    fn normalize_only_when_enabled_and_clipping() {
        let mut x = stereo(&[2.0, -1.0], &[0.5, -4.0]);
        normalize(&mut x, false);
        assert_eq!(x, stereo(&[2.0, -1.0], &[0.5, -4.0]));
        normalize(&mut x, true);
        assert_eq!(x, stereo(&[0.5, -0.25], &[0.125, -1.0]));
        let mut quiet = stereo(&[0.5], &[-1.0]);
        normalize(&mut quiet, true);
        assert_eq!(quiet, stereo(&[0.5], &[-1.0]));
    }
}
