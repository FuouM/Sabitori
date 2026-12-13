//! UVR model metadata. UVR identifies a model by the MD5 of its last
//! 10,000 KiB (the whole file when smaller) and looks that hash up in
//! `<family dir>/model_data/model_data.json`; a `<hash>.json` next to it holds
//! the user's own parameters and takes precedence.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use anyhow::{Context, Result, anyhow};
use md5::{Digest, Md5};
use serde_json::{Map, Value};

const HASH_TAIL: u64 = 10_000 * 1024;

pub fn model_hash(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let len = f.metadata()?.len();
    f.seek(SeekFrom::Start(len.saturating_sub(HASH_TAIL)))?;
    let mut hasher = Md5::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// The UVR parameters of the model at `path`.
pub fn model_entry(path: &Path) -> Result<(String, Map<String, Value>)> {
    let hash = model_hash(path)?;
    let data_dir = path.parent().context("model has no parent folder")?.join("model_data");
    let user = data_dir.join(format!("{hash}.json"));
    let entry = if user.is_file() {
        read_json(&user)?
    } else {
        let all = read_json(&data_dir.join("model_data.json"))?;
        all.get(&hash).cloned().ok_or_else(|| anyhow!("{}: hash {hash} is not in UVR's model_data.json", path.display()))?
    };
    match entry {
        Value::Object(map) => Ok((hash, map)),
        _ => Err(anyhow!("{}: model data for {hash} is not an object", path.display())),
    }
}

fn read_json(path: &Path) -> Result<Value> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
}

/// The stem UVR writes alongside `primary` (`secondary_stem` in UVR.py):
/// Vocals ↔ Instrumental, otherwise "X" ↔ "No X".
pub fn secondary_stem(primary: &str) -> String {
    match primary {
        "Vocals" => "Instrumental".into(),
        "Instrumental" => "Vocals".into(),
        "Lead Vocals" => "Backing Vocals".into(),
        "Backing Vocals" => "Lead Vocals".into(),
        "Primary Stem" => "Secondary Stem".into(),
        s => s.strip_prefix("No ").map_or_else(|| format!("No {s}"), str::to_owned),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secondary_stem_pairs() {
        assert_eq!(secondary_stem("Vocals"), "Instrumental");
        assert_eq!(secondary_stem("Reverb"), "No Reverb");
        assert_eq!(secondary_stem("No Crowd"), "Crowd");
    }
}
