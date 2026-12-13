//! Waveform previews: min/max peaks of a file in N columns. The file is
//! decoded packet by packet (`audio::decode_each`) into at most
//! `4 * columns` buckets per channel (pairs merge when full), so memory stays
//! bounded for any length. Results are cached per path, mtime and columns.

use std::{
    path::{Path, PathBuf},
    sync::Mutex,
    time::SystemTime,
};

use anyhow::{Context, Result};
use sabitori_core::audio::decode_each;
use serde::Serialize;

/// The most columns one request may ask for.
pub const MAX_COLUMNS: usize = 8192;
/// Cached previews (a few files with several stems each).
const CACHE_LEN: usize = 32;

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ChannelPeaks {
    pub min: Vec<f32>,
    pub max: Vec<f32>,
}

#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct Peaks {
    pub sample_rate: u32,
    /// Frames per channel.
    pub frames: u64,
    /// One entry per file channel; every vector has `columns` values.
    pub channels: Vec<ChannelPeaks>,
}

/// Min/max of `columns` equal spans of `path`.
pub fn compute(path: &Path, columns: usize) -> Result<Peaks> {
    let columns = columns.clamp(1, MAX_COLUMNS);
    let mut r = Reducer::new(columns);
    let sample_rate = decode_each(path, |n_ch, planar| r.push(n_ch, planar))?;
    Ok(r.finish(sample_rate, columns))
}

/// Bounded min/max buckets: each covers `block` frames; when `cap` are full,
/// adjacent pairs merge and `block` doubles.
struct Reducer {
    cap: usize,
    block: u64,
    /// Frames in the last bucket.
    fill: u64,
    frames: u64,
    /// Per channel: (min, max) of each bucket.
    buckets: Vec<(Vec<f32>, Vec<f32>)>,
}

impl Reducer {
    fn new(columns: usize) -> Self {
        Self { cap: columns * 4, block: 1, fill: 0, frames: 0, buckets: Vec::new() }
    }

    fn len(&self) -> usize {
        self.buckets.first().map_or(0, |b| b.0.len())
    }

    fn push(&mut self, n_ch: usize, planar: &[f32]) {
        if self.buckets.is_empty() {
            self.buckets = vec![(Vec::with_capacity(self.cap), Vec::with_capacity(self.cap)); n_ch];
        }
        let frames = planar.len() / n_ch;
        let mut i = 0;
        while i < frames {
            if self.len() == 0 || self.fill == self.block {
                if self.len() == self.cap {
                    self.merge();
                }
                for (lo, hi) in &mut self.buckets {
                    lo.push(f32::INFINITY);
                    hi.push(f32::NEG_INFINITY);
                }
                self.fill = 0;
            }
            let take = ((self.block - self.fill) as usize).min(frames - i);
            for (c, (lo, hi)) in self.buckets.iter_mut().enumerate() {
                let span = &planar[c * frames + i..c * frames + i + take];
                let (l, h) = span.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)));
                let k = lo.len() - 1;
                lo[k] = lo[k].min(l);
                hi[k] = hi[k].max(h);
            }
            self.fill += take as u64;
            self.frames += take as u64;
            i += take;
        }
    }

    /// Halves the bucket count. Only called with `cap` (even) full buckets, so every merged bucket is full.
    fn merge(&mut self) {
        for (lo, hi) in &mut self.buckets {
            for k in 0..lo.len() / 2 {
                lo[k] = lo[2 * k].min(lo[2 * k + 1]);
                hi[k] = hi[2 * k].max(hi[2 * k + 1]);
            }
            lo.truncate(lo.len() / 2);
            hi.truncate(hi.len() / 2);
        }
        self.block *= 2;
        self.fill = self.block;
    }

    /// Column `c` spans frames `[c·F/N, (c+1)·F/N)`, widened to whole buckets.
    fn finish(self, sample_rate: u32, columns: usize) -> Peaks {
        let (frames, block, n) = (self.frames, self.block, self.len());
        let channels = self
            .buckets
            .into_iter()
            .map(|(lo, hi)| {
                let mut out = ChannelPeaks { min: Vec::with_capacity(columns), max: Vec::with_capacity(columns) };
                for c in 0..columns as u64 {
                    let start = c * frames / columns as u64;
                    let end = ((c + 1) * frames / columns as u64).max(start + 1);
                    let k0 = ((start / block) as usize).min(n - 1);
                    let k1 = (end.div_ceil(block) as usize).clamp(k0 + 1, n);
                    let l = lo[k0..k1].iter().fold(f32::INFINITY, |m, &v| m.min(v));
                    let h = hi[k0..k1].iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                    out.min.push(if l.is_finite() { l } else { 0.0 });
                    out.max.push(if h.is_finite() { h } else { 0.0 });
                }
                out
            })
            .collect();
        Peaks { sample_rate, frames, channels }
    }
}

/// File, its modification time, columns.
pub type Key = (PathBuf, SystemTime, usize);

/// Recent previews, newest first.
#[derive(Default)]
pub struct Cache(Mutex<Vec<(Key, Peaks)>>);

impl Cache {
    /// The file's modification time: part of the cache key, so a rewritten stem is decoded again.
    pub fn mtime(path: &Path) -> Result<SystemTime> {
        std::fs::metadata(path).and_then(|m| m.modified()).with_context(|| format!("reading {}", path.display()))
    }

    pub fn get(&self, key: &Key) -> Option<Peaks> {
        let mut c = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let i = c.iter().position(|(k, _)| k == key)?;
        let hit = c.remove(i);
        let peaks = hit.1.clone();
        c.insert(0, hit);
        Some(peaks)
    }

    pub fn put(&self, key: Key, peaks: Peaks) {
        let mut c = self.0.lock().unwrap_or_else(|e| e.into_inner());
        c.retain(|(k, _)| k != &key);
        c.insert(0, (key, peaks));
        c.truncate(CACHE_LEN);
    }
}

#[cfg(test)]
mod tests {
    use sabitori_core::audio::decode;

    use super::*;

    /// Peaks of `.scratch/clip20.wav` against a brute-force min/max over the decoded file: every column covers at
    /// least its exact span and at most one bucket more on each side; the extremes of the file are kept.
    #[test]
    fn peaks_of_a_real_wav() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join(".scratch").join("clip20.wav");
        if !path.exists() {
            eprintln!("skipped: {} is missing", path.display());
            return;
        }
        let decoded = decode(&path).unwrap();
        let frames = decoded.channels[0].len() as u64;
        for columns in [1, 7, 1000, 4096] {
            let p = compute(&path, columns).unwrap();
            assert_eq!(p.sample_rate, decoded.sample_rate);
            assert_eq!(p.frames, frames);
            assert_eq!(p.channels.len(), decoded.channels.len());
            // The final bucket size: the smallest power of two that leaves at most 4·columns buckets.
            let mut block = 1u64;
            while frames.div_ceil(block) > (columns * 4) as u64 {
                block *= 2;
            }
            for (ch, peaks) in decoded.channels.iter().zip(&p.channels) {
                assert_eq!(peaks.min.len(), columns);
                assert_eq!(peaks.max.len(), columns);
                let span = |s: u64, e: u64| {
                    ch[s as usize..e as usize].iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(l, h), &v| (l.min(v), h.max(v)))
                };
                for c in 0..columns as u64 {
                    let start = c * frames / columns as u64;
                    let end = ((c + 1) * frames / columns as u64).max(start + 1);
                    let (lo, hi) = span(start, end);
                    let (wide_lo, wide_hi) = span(start.saturating_sub(block), (end + block).min(frames));
                    let (l, h) = (peaks.min[c as usize], peaks.max[c as usize]);
                    assert!(l <= lo && l >= wide_lo, "column {c}/{columns}: min {l} not in [{wide_lo}, {lo}]");
                    assert!(h >= hi && h <= wide_hi, "column {c}/{columns}: max {h} not in [{hi}, {wide_hi}]");
                }
                let (all_lo, all_hi) = span(0, frames);
                assert_eq!(peaks.min.iter().fold(f32::INFINITY, |m, &v| m.min(v)), all_lo);
                assert_eq!(peaks.max.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v)), all_hi);
            }
        }
    }
}
