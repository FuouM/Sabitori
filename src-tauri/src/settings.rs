//! The app settings: one JSON document in `settings.json` next to the
//! executable (`SABITORI_SETTINGS` overrides the path). The UI owns the
//! shape; Rust only reads and atomically replaces the file.

use std::{
    path::{Path, PathBuf},
    sync::Mutex,
};

use anyhow::{Context, Result};
use serde_json::Value;

/// `SABITORI_SETTINGS`, else `settings.json` next to the executable
/// ([`sabitori_core::catalog::settings_path`]; the CLI reads its `modelsDir`).
pub fn path() -> Result<PathBuf> {
    sabitori_core::catalog::settings_path()
}

/// The saved settings; `None` when the file does not exist yet.
pub fn load(path: &Path) -> Result<Option<Value>> {
    match std::fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map(Some).with_context(|| format!("{}: not valid JSON", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// Writes `settings` to a temporary file beside `path`, then renames it over
/// `path`: a crash leaves the old or the new file, never a partial one.
pub fn save(path: &Path, settings: &Value) -> Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    let json = serde_json::to_vec_pretty(settings)?;
    std::fs::write(&tmp, json).with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))
}

/// Saves run one at a time (the temporary file is shared).
static SAVING: Mutex<()> = Mutex::new(());

#[tauri::command]
pub async fn load_settings() -> Result<Option<Value>, String> {
    path().and_then(|p| load(&p)).map_err(crate::err)
}

#[tauri::command]
pub async fn save_settings(settings: Value) -> Result<(), String> {
    let _one = SAVING.lock().unwrap_or_else(|e| e.into_inner());
    path().and_then(|p| save(&p, &settings)).map_err(crate::err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join(".scratch").join("settings_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        assert_eq!(load(&path).unwrap(), None, "a missing file is no settings");
        let first = serde_json::json!({ "backend": "directml", "vramCapGb": 6, "resourcePreset": "eco", "vr": { "aggression": 5 } });
        save(&path, &first).unwrap();
        assert_eq!(load(&path).unwrap(), Some(first));
        let second = serde_json::json!({ "backend": "cpu", "outDir": "/mock/out ü" });
        save(&path, &second).unwrap();
        assert_eq!(load(&path).unwrap(), Some(second), "a save replaces the file");
        assert!(!dir.join("settings.json.tmp").exists(), "the temporary file is renamed away");
        std::fs::write(&path, "{ broken").unwrap();
        assert!(load(&path).is_err(), "a corrupt file is an error, not silently empty");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
