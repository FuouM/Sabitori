//! Audio input: decode any common container/codec (Symphonia), then bring it
//! to the engine format every model expects: 44.1 kHz stereo, planar f32.
//! UVR's `prepare_mix` does the same with `librosa.load(sr=44100, mono=False)`
//! and duplicates mono to two channels.

use std::{fs::File, path::Path};

use anyhow::{Context, Result, bail, ensure};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as SymError, formats::FormatOptions, io::MediaSourceStream,
    meta::MetadataOptions, probe::Hint,
};

/// Sample rate of every UVR model.
pub const MODEL_RATE: u32 = 44_100;

/// Planar stereo at [`MODEL_RATE`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stereo {
    pub l: Vec<f32>,
    pub r: Vec<f32>,
}

impl Stereo {
    pub fn zeros(len: usize) -> Self {
        Self { l: vec![0.0; len], r: vec![0.0; len] }
    }

    pub fn len(&self) -> usize {
        self.l.len()
    }

    pub fn is_empty(&self) -> bool {
        self.l.is_empty()
    }

    pub fn channels(&self) -> [&[f32]; 2] {
        [&self.l, &self.r]
    }

    pub fn channels_mut(&mut self) -> [&mut Vec<f32>; 2] {
        [&mut self.l, &mut self.r]
    }

    pub fn peak(&self) -> f32 {
        self.l.iter().chain(&self.r).fold(0.0f32, |m, v| m.max(v.abs()))
    }
}

/// Decoded audio as it was in the file.
#[derive(Debug, Clone)]
pub struct Decoded {
    pub sample_rate: u32,
    /// One vector per channel.
    pub channels: Vec<Vec<f32>>,
}

/// Decodes the default audio track of `path`.
pub fn decode(path: &Path) -> Result<Decoded> {
    let mut channels: Vec<Vec<f32>> = Vec::new();
    let sample_rate = decode_each_with_hint(path, |n_ch, planar, n_frames| {
        if channels.is_empty() {
            let cap = n_frames.filter(|&n| n <= (1 << 28)).unwrap_or(0) as usize;
            channels = (0..n_ch).map(|_| Vec::with_capacity(cap)).collect();
        }
        let frames = planar.len() / n_ch;
        for (c, ch) in channels.iter_mut().enumerate() {
            ch.extend_from_slice(&planar[c * frames..(c + 1) * frames]);
        }
    })?;
    Ok(Decoded { sample_rate, channels })
}

/// Decodes the default audio track of `path` one packet at a time without
/// holding the file: `each(channels, planar)` gets every packet's samples,
/// channel after channel. Returns the sample rate.
pub fn decode_each(path: &Path, mut each: impl FnMut(usize, &[f32])) -> Result<u32> {
    decode_each_with_hint(path, |n_ch, planar, _| each(n_ch, planar))
}

fn decode_each_with_hint(path: &Path, mut each: impl FnMut(usize, &[f32], Option<u64>)) -> Result<u32> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    let probed = symphonia::default::get_probe()
        .format(&hint, mss, &FormatOptions { enable_gapless: true, ..Default::default() }, &MetadataOptions::default())
        .with_context(|| format!("{}: unsupported or unreadable audio", path.display()))?;
    let mut format = probed.format;
    let track = format.default_track().with_context(|| format!("{}: no audio track", path.display()))?;
    let track_id = track.id;
    let params = track.codec_params.clone();
    let sample_rate = params.sample_rate.with_context(|| format!("{}: unknown sample rate", path.display()))?;
    let mut decoder = symphonia::default::get_codecs()
        .make(&params, &DecoderOptions::default())
        .with_context(|| format!("{}: unsupported codec", path.display()))?;

    let mut n_ch = 0;
    let mut total = 0u64;
    let mut buf: Option<SampleBuffer<f32>> = None;
    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymError::ResetRequired) => bail!("{}: stream parameters change mid-file", path.display()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            // A corrupt frame is skipped, as every player does; the length is kept by the next frames.
            Err(SymError::DecodeError(_)) => continue,
            Err(e) => return Err(e).with_context(|| format!("decoding {}", path.display())),
        };
        let spec = *decoded.spec();
        if n_ch == 0 {
            n_ch = spec.channels.count();
        }
        ensure!(spec.channels.count() == n_ch, "{}: channel count changes mid-file", path.display());
        let sb = match &mut buf {
            Some(b) if b.capacity() >= decoded.capacity() => b,
            _ => buf.insert(SampleBuffer::new(decoded.capacity() as u64, spec)),
        };
        sb.copy_planar_ref(decoded);
        total += (sb.len() / n_ch) as u64;
        each(n_ch, sb.samples(), params.n_frames);
    }
    ensure!(total > 0, "{}: no audio samples", path.display());
    Ok(sample_rate)
}

/// Mono is duplicated to both channels; more than two channels is an error
/// (UVR rejects them too). The rate stays the file's.
pub fn to_stereo(decoded: Decoded) -> Result<(Stereo, u32)> {
    let Decoded { sample_rate, mut channels } = decoded;
    let (l, r) = match channels.len() {
        1 => {
            let m = channels.pop().unwrap();
            (m.clone(), m)
        }
        2 => {
            let r = channels.pop().unwrap();
            (channels.pop().unwrap(), r)
        }
        n => bail!("{n}-channel audio; Sabitori separates mono or stereo input"),
    };
    Ok((Stereo { l, r }, sample_rate))
}

/// Band-limited resampling exactly as UVR does it: `librosa.load` 0.9 calls
/// resampy 0.2's `kaiser_best`, then pads to `ceil(len * to / from)` samples.
pub fn resample(input: &Stereo, from: u32, to: u32) -> Result<Stereo> {
    ensure!(from > 0 && to > 0, "sample rates must be positive");
    let mut out = crate::resample::resampy_channels(&input.channels(), from, to, crate::resample::Kaiser::Best);
    let r = out.pop().expect("stereo");
    let l = out.pop().expect("stereo");
    Ok(Stereo { l, r })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, hz: f32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize).map(|i| (std::f32::consts::TAU * hz * i as f32 / rate as f32).sin() * 0.5).collect()
    }

    #[test]
    fn resample_keeps_length_phase_and_level() {
        let x = sine(48_000, 1000.0, 1.0);
        let out = resample(&Stereo { l: x.clone(), r: x }, 48_000, MODEL_RATE).unwrap();
        assert_eq!(out.len(), 44_100);
        // Away from the edges the output is the same sine sampled at 44.1 kHz.
        let reference = sine(MODEL_RATE, 1000.0, 1.0);
        let err = out.l[2000..42_000].iter().zip(&reference[2000..42_000]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(err < 1e-3, "max error {err}");
    }
}
