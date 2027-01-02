//! libsamplerate 0.1.9 (vendored, BSD-2-Clause; built by `build.rs`), called
//! the way UVR's VR pipeline does: `librosa.resample(y, orig_sr, target_sr,
//! res_type="sinc_*")` (librosa 0.9) hands `y.T` to python-samplerate 0.1.0's
//! `resample`, which runs `src_simple` on interleaved float32 frames with room
//! for `int(n * ratio)` output frames; librosa then pads or trims to
//! `ceil(n * ratio)`.

use std::ffi::{c_char, c_double, c_int, c_long};

use anyhow::{Result, bail, ensure};

/// libsamplerate's band-limited sinc converters (UVR's `res_type` names).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Converter {
    SincBest = 0,
    SincMedium = 1,
    SincFastest = 2,
}

impl Converter {
    pub fn from_res_type(name: &str) -> Option<Self> {
        match name {
            "sinc_best" => Some(Self::SincBest),
            "sinc_medium" => Some(Self::SincMedium),
            "sinc_fastest" => Some(Self::SincFastest),
            _ => None,
        }
    }
}

#[repr(C)]
struct SrcData {
    data_in: *const f32,
    data_out: *mut f32,
    input_frames: c_long,
    output_frames: c_long,
    input_frames_used: c_long,
    output_frames_gen: c_long,
    end_of_input: c_int,
    src_ratio: c_double,
}

unsafe extern "C" {
    fn src_simple(data: *mut SrcData, converter_type: c_int, channels: c_int) -> c_int;
    fn src_strerror(error: c_int) -> *const c_char;
}

/// `librosa.resample(y, orig_sr, target_sr, res_type=converter)` for planar
/// channels of equal length (UVR passes float32 stereo). python-samplerate
/// converts the channels interleaved in one call; libsamplerate's sinc
/// converters compute every channel with the same positions, coefficients and
/// summation order whatever the channel count, so each channel runs as its
/// own mono conversion on its own thread with the same result.
pub fn resample(channels: &[Vec<f32>], orig_sr: u32, target_sr: u32, converter: Converter) -> Result<Vec<Vec<f32>>> {
    let n = channels.first().map_or(0, Vec::len);
    ensure!(channels.iter().all(|c| c.len() == n), "channels differ in length");
    if orig_sr == target_sr {
        return Ok(channels.to_vec());
    }
    std::thread::scope(|s| {
        let jobs: Vec<_> = channels.iter().map(|c| s.spawn(move || convert(&[c], orig_sr, target_sr, converter))).collect();
        jobs.into_iter().map(|j| j.join().expect("resample thread").map(|mut c| c.remove(0))).collect()
    })
}

/// One `src_simple` call on `channels` interleaved, as python-samplerate
/// makes it: room for `int(n * ratio)` output frames, then librosa's
/// `fix_length` to `ceil(n * ratio)`.
fn convert(channels: &[&Vec<f32>], orig_sr: u32, target_sr: u32, converter: Converter) -> Result<Vec<Vec<f32>>> {
    let n = channels.first().map_or(0, |c| c.len());
    let ch = channels.len();
    let ratio = target_sr as f64 / orig_sr as f64;
    // python-samplerate: an output buffer of int(n * ratio) frames.
    let room = (n as f64 * ratio) as usize;
    // librosa 0.9 `fix_length` to ceil(n * ratio): zero-pad or trim.
    let target = (n as f64 * ratio).ceil() as usize;
    if ch == 1 {
        let mut out = vec![0f32; room.max(target)];
        let mut data = SrcData {
            data_in: channels[0].as_ptr(),
            data_out: out.as_mut_ptr(),
            input_frames: c_long::try_from(n)?,
            output_frames: c_long::try_from(room)?,
            input_frames_used: 0,
            output_frames_gen: 0,
            end_of_input: 0,
            src_ratio: ratio,
        };
        // SAFETY: `data` points at live buffers of the declared frame counts for
        // 1 channel; src_simple writes at most `output_frames`.
        let err = unsafe { src_simple(&mut data, converter as c_int, 1) };
        if err != 0 {
            // SAFETY: src_strerror returns a static NUL-terminated string.
            let msg = unsafe { std::ffi::CStr::from_ptr(src_strerror(err)) };
            bail!("libsamplerate: {}", msg.to_string_lossy());
        }
        let generated = data.output_frames_gen as usize;
        if generated < target {
            out[generated..target].fill(0.0);
        }
        out.truncate(target);
        return Ok(vec![out]);
    }
    let interleaved: Vec<f32> = (0..n).flat_map(|i| channels.iter().map(move |c| c[i])).collect();
    let mut out = vec![0f32; room * ch];
    let mut data = SrcData {
        data_in: interleaved.as_ptr(),
        data_out: out.as_mut_ptr(),
        input_frames: c_long::try_from(n)?,
        output_frames: c_long::try_from(room)?,
        input_frames_used: 0,
        output_frames_gen: 0,
        end_of_input: 0,
        src_ratio: ratio,
    };
    // SAFETY: `data` points at live buffers of the declared frame counts for
    // `ch` interleaved channels; src_simple writes at most `output_frames`.
    let err = unsafe { src_simple(&mut data, converter as c_int, ch as c_int) };
    if err != 0 {
        // SAFETY: src_strerror returns a static NUL-terminated string.
        let msg = unsafe { std::ffi::CStr::from_ptr(src_strerror(err)) };
        bail!("libsamplerate: {}", msg.to_string_lossy());
    }
    let generated = data.output_frames_gen as usize;
    Ok((0..ch).map(|c| (0..target).map(|i| if i < generated { out[i * ch + c] } else { 0.0 }).collect()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 1 kHz tone through 44.1 -> 48 -> 44.1 kHz keeps its level and phase
    /// away from the edges. Lengths follow librosa's float arithmetic:
    /// ceil(44100 * (48000 / 44100)) is 48001.
    #[test]
    fn sinc_round_trip_keeps_a_tone() {
        let n = 44_100;
        let tone: Vec<f32> = (0..n).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / 44_100.0).sin() * 0.5).collect();
        let up = resample(&[tone.clone(), tone.clone()], 44_100, 48_000, Converter::SincFastest).unwrap();
        assert_eq!(up[0].len(), 48_001);
        let back = resample(&up, 48_000, 44_100, Converter::SincFastest).unwrap();
        assert!(back[0].len() >= n);
        let err = (2_000..n - 2_000).map(|i| (back[0][i] - tone[i]).abs()).fold(0.0f32, f32::max);
        assert!(err < 2e-3, "max error {err}");
    }

    /// The per-channel conversions give the bits of python-samplerate's one
    /// interleaved stereo call, for every converter and both directions.
    #[test]
    fn mono_channels_match_interleaved_stereo() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut noise = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let l: Vec<f32> = (0..30_011).map(|_| noise()).collect();
        let r: Vec<f32> = (0..30_011).map(|_| noise()).collect();
        for c in [Converter::SincFastest, Converter::SincMedium, Converter::SincBest] {
            for (from, to) in [(11_025, 22_050), (44_100, 14_700)] {
                let joint = convert(&[&l, &r], from, to, c).unwrap();
                let split = resample(&[l.clone(), r.clone()], from, to, c).unwrap();
                assert!(joint == split, "{c:?} {from} -> {to}");
            }
        }
    }
}
