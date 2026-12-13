//! The resamplers UVR reaches through `librosa.resample` (librosa 0.9.2),
//! each ported or built so the output matches to float rounding:
//!
//! - `kaiser_best` / `kaiser_fast`: resampy 0.2.2 (`resampy` here), a
//!   Kaiser-windowed sinc tabulated at 512 points per zero crossing and
//!   linearly interpolated.
//! - `polyphase`: `scipy.signal.resample_poly` (`poly`), a Kaiser (β 5)
//!   windowed FIR through `upfirdn`.
//! - `sinc_best` / `sinc_medium` / `sinc_fastest`: libsamplerate 0.1.9
//!   ([`crate::samplerate`]).
//!
//! librosa pads or trims every result to `ceil(len * to / from)` samples.

use anyhow::{Result, bail, ensure};

use crate::samplerate;

/// resampy 0.2.2's filters (`resampy/data/<name>.npz` in UVR's install; the
/// tables are this formula to 1e-10).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kaiser {
    Best,
    Fast,
}

impl Kaiser {
    /// (zero crossings, rolloff, β)
    fn params(self) -> (usize, f64, f64) {
        match self {
            Kaiser::Best => (64, 0.947_593_716_739_959_6, 14.769_656_459_379_492),
            Kaiser::Fast => (16, 0.85, 8.555_504_641_634_386),
        }
    }
}

/// resampy 0.2.2 `resample` for one channel, padded or trimmed to
/// `ceil(len * to / from)` as librosa does.
pub fn resampy(x: &[f32], from: u32, to: u32, filter: Kaiser) -> Vec<f32> {
    let ratio = to as f64 / from as f64;
    let table = KaiserTable::new(filter, ratio);
    // resampy produces int(len * ratio) samples; librosa's fix_length pads to the ceiling.
    let produced = (x.len() as f64 * ratio) as usize;
    let mut y = vec![0.0; (x.len() as f64 * ratio).ceil() as usize];
    table.apply(x, &mut y[..produced], ratio);
    y
}

/// A resampy filter's half-window table and its forward differences.
struct KaiserTable {
    win: Vec<f64>,
    delta: Vec<f64>,
}

impl KaiserTable {
    /// Table entries per zero crossing.
    const TABLE: usize = 512;

    fn new(filter: Kaiser, ratio: f64) -> Self {
        let (zeros, rolloff, beta) = filter.params();
        let n = zeros * Self::TABLE;
        let i0_beta = bessel_i0(beta);
        // Downsampling scales the window by the ratio (resampy: `interp_win *= sample_ratio`).
        let gain = ratio.min(1.0);
        let win: Vec<f64> = (0..=n)
            .map(|k| {
                let x = rolloff * (k as f64 / Self::TABLE as f64);
                let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                // Right half of a symmetric Kaiser window of 2n + 1 points.
                let u = k as f64 / n as f64;
                let taper = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0_beta;
                rolloff * sinc * taper * gain
            })
            .collect();
        let mut delta = vec![0.0; win.len()];
        for k in 0..n {
            delta[k] = win[k + 1] - win[k];
        }
        Self { win, delta }
    }

    /// resampy 0.2 `resample_f`, one channel; accumulates in f32 like resampy on f32 input.
    fn apply(&self, x: &[f32], y: &mut [f32], ratio: f64) {
        let scale = ratio.min(1.0);
        let time_increment = 1.0 / ratio;
        let index_step = (scale * Self::TABLE as f64) as usize;
        let nwin = self.win.len();
        let n_orig = x.len();
        let mut time_register = 0.0f64;
        for out in y.iter_mut() {
            let n = time_register as usize;
            let mut acc = 0.0f32;
            // Left wing: x[n], x[n-1], ...
            let frac = scale * (time_register - n as f64);
            let index_frac = frac * Self::TABLE as f64;
            let offset = index_frac as usize;
            let eta = index_frac - offset as f64;
            let i_max = (n + 1).min((nwin - offset) / index_step);
            for i in 0..i_max {
                let at = offset + i * index_step;
                let weight = self.win[at] + eta * self.delta[at];
                acc = (acc as f64 + weight * x[n - i] as f64) as f32;
            }
            // Right wing: x[n+1], x[n+2], ...
            let frac = scale - frac;
            let index_frac = frac * Self::TABLE as f64;
            let offset = index_frac as usize;
            let eta = index_frac - offset as f64;
            let k_max = (n_orig - n - 1).min((nwin - offset) / index_step);
            for k in 0..k_max {
                let at = offset + k * index_step;
                let weight = self.win[at] + eta * self.delta[at];
                acc = (acc as f64 + weight * x[n + k + 1] as f64) as f32;
            }
            *out = acc;
            time_register += time_increment;
        }
    }
}

/// Modified Bessel function of the first kind, order 0 (power series).
fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let (mut sum, mut term, mut k) = (1.0, 1.0, 1.0);
    while term > sum * 1e-17 {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// `scipy.signal.resample_poly(x, up, down)` (window ('kaiser', 5.0), zero
/// padding) after librosa reduces `to / from` by their gcd; output length
/// `ceil(len * up / down)`. The filter is `firwin(20 * max(up, down) + 1,
/// 1 / max(up, down))` scaled by `up`; the sums run in f64. Every output
/// sample is its own sum, so long outputs are split across half the CPU
/// threads ([`librosa_resample`] runs the two channels side by side).
pub fn poly(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    let g = gcd(from as u64, to as u64);
    let (up, down) = ((to as u64 / g) as usize, (from as u64 / g) as usize);
    if up == 1 && down == 1 {
        return x.to_vec();
    }
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let h = firwin_kaiser(2 * half_len + 1, 1.0 / max_rate as f64, 5.0);
    let h: Vec<f64> = h.iter().map(|v| v * up as f64).collect();
    // resample_poly: pre-pad the filter so output samples sit at its centre.
    let n_pre_pad = down - half_len % down;
    let n_pre_remove = (half_len + n_pre_pad) / down;
    let n_out = (x.len() * up).div_ceil(down);
    let mut hp = vec![0.0; n_pre_pad];
    hp.extend_from_slice(&h);
    // upfirdn: y[m] = sum_j hp[j] * xu[m * down - j], xu = x upsampled by zero insertion.
    let n_in = x.len();
    let sample = |m: usize| {
        let t = m * down;
        let mut acc = 0.0f64;
        let mut j = t % up;
        while j < hp.len() && j <= t {
            let i = (t - j) / up;
            if i < n_in {
                acc += hp[j] * x[i] as f64;
            }
            j += up;
        }
        acc as f32
    };
    let mut y = vec![0.0f32; n_out];
    let parts = (yojin::runtime::default_cpu_threads() / 2).clamp(1, n_out.div_ceil(PARALLEL_MIN).max(1));
    let len = n_out.div_ceil(parts).max(1);
    std::thread::scope(|s| {
        for (k, part) in y.chunks_mut(len).enumerate() {
            let sample = &sample;
            s.spawn(move || {
                for (o, v) in part.iter_mut().enumerate() {
                    *v = sample(n_pre_remove + k * len + o);
                }
            });
        }
    });
    y
}

/// Output samples per thread below which [`poly`] stays on one thread.
const PARALLEL_MIN: usize = 1 << 16;

/// `scipy.signal.firwin(numtaps, cutoff, window=('kaiser', beta))`, lowpass,
/// cutoff relative to Nyquist, scaled to unit gain at DC.
fn firwin_kaiser(numtaps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = 0.5 * (numtaps - 1) as f64;
    let i0_beta = bessel_i0(beta);
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
    let mut h: Vec<f64> = (0..numtaps)
        .map(|n| {
            let m = n as f64 - alpha;
            let r = m / alpha;
            let win = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
            cutoff * sinc(cutoff * m) * win
        })
        .collect();
    let s: f64 = h.iter().sum();
    for v in &mut h {
        *v /= s;
    }
    h
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `librosa.resample(y, orig_sr=from, target_sr=to, res_type=res_type)` for
/// planar channels (librosa 0.9.2 as UVR's VR pipeline calls it).
pub fn librosa_resample(channels: &[Vec<f32>], from: u32, to: u32, res_type: &str) -> Result<Vec<Vec<f32>>> {
    ensure!(from > 0 && to > 0, "sample rates must be positive");
    if from == to {
        return Ok(channels.to_vec());
    }
    if let Some(c) = samplerate::Converter::from_res_type(res_type) {
        return samplerate::resample(channels, from, to, c);
    }
    let one = |x: &Vec<f32>| -> Result<Vec<f32>> {
        Ok(match res_type {
            "kaiser_best" => resampy(x, from, to, Kaiser::Best),
            "kaiser_fast" => resampy(x, from, to, Kaiser::Fast),
            "polyphase" => poly(x, from, to),
            other => bail!("res_type {other:?} is not one UVR uses"),
        })
    };
    std::thread::scope(|s| {
        let jobs: Vec<_> = channels.iter().map(|c| s.spawn(move || one(c))).collect();
        jobs.into_iter().map(|j| j.join().expect("resample thread")).collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, hz: f32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize).map(|i| (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.5).collect()
    }

    /// Every resampler keeps a 1 kHz tone (level and phase) away from the
    /// edges, at librosa's output length.
    #[test]
    fn resamplers_keep_a_tone() {
        for (from, to) in [(48_000, 44_100), (44_100, 22_050), (44_100, 14_700), (11_025, 22_050)] {
            let x = sine(from, 1000.0, 1.0);
            let want = sine(to, 1000.0, 1.0);
            for res_type in ["kaiser_best", "kaiser_fast", "polyphase", "sinc_fastest"] {
                let y = librosa_resample(std::slice::from_ref(&x), from, to, res_type).unwrap().remove(0);
                assert!(y.len().abs_diff(to as usize) <= 1, "{res_type} {from}->{to}: {} samples", y.len());
                let edge = to as usize / 20;
                let err = (edge..to as usize - edge).map(|i| (y[i] - want[i]).abs()).fold(0.0f32, f32::max);
                assert!(err < 2e-3, "{res_type} {from}->{to}: max error {err}");
            }
        }
    }
}
