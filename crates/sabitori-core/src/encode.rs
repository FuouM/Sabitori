//! Stem output: WAV (PCM 16/24, 32-bit float), FLAC (16/24) and MP3 (LAME).
//! Integer formats clip at full scale; enable normalisation to avoid that.

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    str::FromStr,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::audio::Stereo;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum OutputFormat {
    /// `bits`: 16 or 24 (PCM) or 32 (float).
    Wav {
        bits: u16,
    },
    /// `bits`: 16 or 24.
    Flac {
        bits: u16,
    },
    Mp3 {
        kbps: u16,
    },
}

impl Default for OutputFormat {
    /// UVR's default: 16-bit PCM WAV.
    fn default() -> Self {
        OutputFormat::Wav { bits: 16 }
    }
}

impl OutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            OutputFormat::Wav { .. } => "wav",
            OutputFormat::Flac { .. } => "flac",
            OutputFormat::Mp3 { .. } => "mp3",
        }
    }

    pub fn validate(self) -> Result<Self> {
        match self {
            OutputFormat::Wav { bits: 16 | 24 | 32 } | OutputFormat::Flac { bits: 16 | 24 } => Ok(self),
            OutputFormat::Mp3 { kbps } if mp3_bitrate(kbps).is_some() => Ok(self),
            OutputFormat::Wav { bits } => bail!("WAV supports 16, 24 or 32-bit float, not {bits}"),
            OutputFormat::Flac { bits } => bail!("FLAC supports 16 or 24 bits, not {bits}"),
            OutputFormat::Mp3 { kbps } => bail!("unsupported MP3 bitrate {kbps} kbps"),
        }
    }

    /// The integer depth of UVR's WAVs in this format (`wav_type_set`): FLAC
    /// keeps the WAV's sample width, MP3 is made from 16-bit PCM; `None` = 32-bit float.
    pub fn pcm_bits(self) -> Option<u16> {
        match self {
            OutputFormat::Wav { bits: 32 } => None,
            OutputFormat::Wav { bits } | OutputFormat::Flac { bits } => Some(bits),
            OutputFormat::Mp3 { .. } => Some(16),
        }
    }
}

impl FromStr for OutputFormat {
    type Err = anyhow::Error;

    /// `wav`, `wav16`, `wav24`, `wav32f`, `flac`, `flac16`, `flac24`, `mp3`, `mp3-320`, ...
    fn from_str(s: &str) -> Result<Self> {
        let s = s.to_ascii_lowercase();
        let f = match s.as_str() {
            "wav" | "wav16" => OutputFormat::Wav { bits: 16 },
            "wav24" => OutputFormat::Wav { bits: 24 },
            "wav32f" | "wavf32" => OutputFormat::Wav { bits: 32 },
            "flac" | "flac16" => OutputFormat::Flac { bits: 16 },
            "flac24" => OutputFormat::Flac { bits: 24 },
            "mp3" => OutputFormat::Mp3 { kbps: 320 },
            _ => match s.strip_prefix("mp3-") {
                Some(k) => OutputFormat::Mp3 { kbps: k.parse().map_err(|_| anyhow!("bad MP3 bitrate in {s:?}"))? },
                None => bail!("unknown format {s:?}; use wav, wav24, wav32f, flac, flac24, mp3 or mp3-<kbps>"),
            },
        };
        f.validate()
    }
}

/// UVR's `sf.write` float→PCM (soundfile turns clipping on; UVR bundles libsndfile 1.0.27,
/// `f2s_clip_array` / `f2let_clip_array`): `lrintf(x * 2^31)` clipped to i32, then its top
/// `bits` bits (an arithmetic shift, so the result is floored). Measured identical on UVR's DLL
/// and libsndfile 1.2.2.
fn to_int(v: f32, bits: u16) -> i32 {
    let scaled = (f64::from(v) * 2_147_483_648.0).round_ties_even().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
    scaled >> (32 - bits)
}

/// `audio` as UVR reads back a WAV it wrote in `format`'s depth ([`OutputFormat::pcm_bits`]):
/// each sample through [`to_int`], then libsndfile's int→float read (`/ 2^(bits-1)`).
pub fn quantize(audio: &mut Stereo, format: OutputFormat) {
    let Some(bits) = format.pcm_bits() else { return };
    let scale = (1i64 << (bits - 1)) as f32;
    for c in audio.channels_mut() {
        c.iter_mut().for_each(|v| *v = to_int(*v, bits) as f32 / scale);
    }
}

pub fn write(path: &Path, audio: &Stereo, sample_rate: u32, format: OutputFormat) -> Result<()> {
    write_channels(path, &[&audio.l, &audio.r], sample_rate, format)
}

/// [`write`] for one channel (a mono file, as UVR writes Apollo's output for mono input).
pub fn write_mono(path: &Path, audio: &[f32], sample_rate: u32, format: OutputFormat) -> Result<()> {
    write_channels(path, &[audio], sample_rate, format)
}

/// `channels`: one or two, of equal length.
fn write_channels(path: &Path, channels: &[&[f32]], sample_rate: u32, format: OutputFormat) -> Result<()> {
    ensure!(matches!(channels.len(), 1 | 2), "{} channels; Sabitori writes mono or stereo", channels.len());
    ensure!(channels.iter().all(|c| c.len() == channels[0].len()), "channels differ in length");
    match format.validate()? {
        OutputFormat::Wav { bits } => write_wav(path, channels, sample_rate, bits),
        OutputFormat::Flac { bits } => write_flac(path, channels, sample_rate, bits),
        OutputFormat::Mp3 { kbps } => write_mp3(path, channels, sample_rate, kbps),
    }
    .with_context(|| format!("writing {}", path.display()))
}

/// Interleaved frames of `channels`.
fn frames<'a>(channels: &'a [&'a [f32]]) -> impl Iterator<Item = f32> + 'a {
    (0..channels[0].len()).flat_map(move |i| channels.iter().map(move |c| c[i]))
}

/// Canonical RIFF/WAVE: PCM (format 1) for 16/24 bits, IEEE float (format 3) for 32.
fn write_wav(path: &Path, channels: &[&[f32]], sample_rate: u32, bits: u16) -> Result<()> {
    let bytes = (bits / 8) as usize;
    let n_ch = channels.len();
    let n_frames = channels[0].len();
    let data_len = n_frames * n_ch * bytes;
    let data_len32 = u32::try_from(data_len).context("WAV is limited to 4 GB of samples")?;
    let mut header = [0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&(36 + data_len32).to_le_bytes());
    header[8..16].copy_from_slice(b"WAVEfmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&(if bits == 32 { 3u16 } else { 1u16 }).to_le_bytes());
    header[22..24].copy_from_slice(&(n_ch as u16).to_le_bytes());
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&(sample_rate * (n_ch * bytes) as u32).to_le_bytes());
    header[32..34].copy_from_slice(&((n_ch * bytes) as u16).to_le_bytes());
    header[34..36].copy_from_slice(&bits.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_len32.to_le_bytes());

    let mut out = BufWriter::with_capacity(256 * 1024, File::create(path)?);
    out.write_all(&header)?;

    const BLOCK: usize = 4096;
    let mut buf = Vec::with_capacity(BLOCK * n_ch * bytes);
    for start in (0..n_frames).step_by(BLOCK) {
        let end = (start + BLOCK).min(n_frames);
        buf.clear();
        match (bits, channels) {
            (32, [c0]) => {
                for &v in &c0[start..end] {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
            }
            (32, [c0, c1]) => {
                for (&l, &r) in c0[start..end].iter().zip(&c1[start..end]) {
                    buf.extend_from_slice(&l.to_le_bytes());
                    buf.extend_from_slice(&r.to_le_bytes());
                }
            }
            (24, [c0]) => {
                for &v in &c0[start..end] {
                    buf.extend_from_slice(&to_int(v, 24).to_le_bytes()[..3]);
                }
            }
            (24, [c0, c1]) => {
                for (&l, &r) in c0[start..end].iter().zip(&c1[start..end]) {
                    buf.extend_from_slice(&to_int(l, 24).to_le_bytes()[..3]);
                    buf.extend_from_slice(&to_int(r, 24).to_le_bytes()[..3]);
                }
            }
            (_, [c0]) => {
                for &v in &c0[start..end] {
                    buf.extend_from_slice(&(to_int(v, 16) as i16).to_le_bytes());
                }
            }
            (_, [c0, c1]) => {
                for (&l, &r) in c0[start..end].iter().zip(&c1[start..end]) {
                    buf.extend_from_slice(&(to_int(l, 16) as i16).to_le_bytes());
                    buf.extend_from_slice(&(to_int(r, 16) as i16).to_le_bytes());
                }
            }
            _ => unreachable!("checked in write_channels"),
        }
        out.write_all(&buf)?;
    }
    out.flush()?;
    Ok(())
}

fn write_flac(path: &Path, channels: &[&[f32]], sample_rate: u32, bits: u16) -> Result<()> {
    use flacenc::{component::BitRepr, error::Verify};
    let samples: Vec<i32> = frames(channels).map(|v| to_int(v, bits)).collect();
    let config = flacenc::config::Encoder::default().into_verified().map_err(|(_, e)| anyhow!("FLAC config: {e:?}"))?;
    let source = flacenc::source::MemSource::from_samples(&samples, channels.len(), bits as usize, sample_rate as usize);
    let stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size).map_err(|e| anyhow!("FLAC encoding: {e:?}"))?;
    let mut sink = flacenc::bitsink::ByteSink::new();
    stream.write(&mut sink).map_err(|e| anyhow!("FLAC encoding: {e:?}"))?;
    std::fs::write(path, sink.as_slice())?;
    Ok(())
}

fn mp3_bitrate(kbps: u16) -> Option<mp3lame_encoder::Bitrate> {
    use mp3lame_encoder::Bitrate::*;
    Some(match kbps {
        96 => Kbps96,
        112 => Kbps112,
        128 => Kbps128,
        160 => Kbps160,
        192 => Kbps192,
        224 => Kbps224,
        256 => Kbps256,
        320 => Kbps320,
        _ => return None,
    })
}

fn write_mp3(path: &Path, channels: &[&[f32]], sample_rate: u32, kbps: u16) -> Result<()> {
    use mp3lame_encoder::{Builder, DualPcm, FlushNoGap, MonoPcm, Quality};
    let mut b = Builder::new().context("creating LAME encoder")?;
    b.set_num_channels(channels.len() as u8).map_err(|e| anyhow!("LAME: {e:?}"))?;
    b.set_sample_rate(sample_rate).map_err(|e| anyhow!("LAME: {e:?}"))?;
    b.set_brate(mp3_bitrate(kbps).context("bitrate")?).map_err(|e| anyhow!("LAME: {e:?}"))?;
    // LAME's own default (q3), which ffmpeg's libmp3lame, and so UVR's MP3 export, uses.
    b.set_quality(Quality::VeryNice).map_err(|e| anyhow!("LAME: {e:?}"))?;
    let mut enc = b.build().map_err(|e| anyhow!("LAME: {e:?}"))?;

    let mut file = BufWriter::new(File::create(path)?);
    const BLOCK: usize = 1152 * 64;
    let mut pcm: Vec<Vec<i16>> = vec![Vec::with_capacity(BLOCK); channels.len()];
    let mut out = Vec::with_capacity(mp3lame_encoder::max_required_buffer_size(BLOCK));
    for start in (0..channels[0].len()).step_by(BLOCK) {
        for (dst, src) in pcm.iter_mut().zip(channels) {
            dst.clear();
            dst.extend(src[start..(start + BLOCK).min(src.len())].iter().map(|&v| to_int(v, 16) as i16));
        }
        out.clear();
        let n = match pcm.as_slice() {
            [m] => enc.encode(MonoPcm(m), out.spare_capacity_mut()),
            [l, r] => enc.encode(DualPcm { left: l, right: r }, out.spare_capacity_mut()),
            _ => unreachable!("checked in write_channels"),
        }
        .map_err(|e| anyhow!("LAME: {e:?}"))?;
        // SAFETY: LAME initialised `n` bytes of the spare capacity.
        unsafe { out.set_len(n) };
        file.write_all(&out)?;
    }
    out.clear();
    let n = enc.flush::<FlushNoGap>(out.spare_capacity_mut()).map_err(|e| anyhow!("LAME: {e:?}"))?;
    // SAFETY: as above.
    unsafe { out.set_len(n) };
    file.write_all(&out)?;
    file.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// soundfile's PCM_16 output (UVR's libsndfile 1.0.27 and 1.2.2 agree) for these samples.
    #[test]
    fn pcm16_matches_libsndfile() {
        let x: [f32; 12] = [0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 1.5 / 32767.0, -0.5 / 32767.0, -2.5 / 32767.0, 0.3, -0.3, -0.7];
        let want = [16384, -16384, 32767, -32768, 32767, -32768, 1, -1, -3, 9830, -9831, -22938];
        assert_eq!(x.map(|v| to_int(v, 16)), want);
    }

    #[test]
    fn streaming_wav_matches_expected_bytes() {
        let dir = std::env::temp_dir().join(format!("sabitori_wav_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let l: Vec<f32> = (0..5000).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        let r: Vec<f32> = (0..5000).map(|i| ((i * 6271) % 1000) as f32 / 1000.0 - 0.5).collect();
        for bits in [16u16, 24, 32] {
            for mono in [true, false] {
                let path = dir.join(format!("t_{bits}_{mono}.wav"));
                let chs: Vec<&[f32]> = if mono { vec![&l] } else { vec![&l, &r] };
                write_channels(&path, &chs, 44_100, OutputFormat::Wav { bits }).unwrap();
                let got = std::fs::read(&path).unwrap();
                let bytes = (bits / 8) as usize;
                let data_len = l.len() * chs.len() * bytes;
                assert_eq!(got.len(), 44 + data_len);
                assert_eq!(&got[0..4], b"RIFF");
                assert_eq!(&got[8..16], b"WAVEfmt ");
                assert_eq!(&got[36..40], b"data");
                assert_eq!(u32::from_le_bytes(got[40..44].try_into().unwrap()) as usize, data_len);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
