//! Model catalog: the exports in the models dir, grouped by the UVR model
//! they came from. Every export is a folder holding `manifest.json` and its
//! graphs, named after the UVR model file ([`export_dir_name`]): `<name>-t<dimT>/`
//! (MDX-C), `<name>-w<window>/` (VR), `<name>-c<chunk seconds>/` (Apollo, an
//! MDX-C manifest), `<name>-mdx/` (MDX-Net: UVR's `.onnx` as is,
//! [`package_mdx`]) or `<name>-fp16/` and `<name>-fp32/` (SAM-Audio, from
//! `tools/convert_sam_audio.py`; not a UVR model). Only the manifest identifies an export; the folder name is
//! for people. The manifests carry UVR's
//! model data (`uvrData`), so running needs no UVR install; the UVR folder
//! is read only to convert or package its models ([`scan_uvr`]).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, anyhow, ensure};
use serde::{Deserialize, Serialize};
use yojin::{plan::DoesNotFit, runtime::Backend};

use crate::{
    apollo,
    audio::MODEL_RATE,
    mdx::{self, Package},
    mdxc::{self, MANIFEST, Manifest},
    sam_audio, uvr, vr,
};

/// Environment variable naming the UVR install folder (the one holding `models/`).
pub const UVR_DIR_ENV: &str = "SABITORI_UVR_DIR";
/// Environment variable overriding where converted models live.
pub const MODELS_DIR_ENV: &str = "SABITORI_MODELS_DIR";
/// UVR's fixed chain models (`DEVERBER_MODEL_PATH`, `DENOISER_MODEL_PATH`): VR models the deverb
/// and denoise steps run from a window-[`crate::vr::DENOISER_WINDOW`] export.
pub const CHAIN_MODELS: [&str; 2] = ["UVR-DeEcho-DeReverb", "UVR-DeNoise-Lite"];
/// Suffix of an export folder still being written (a package or a download); never listed.
pub const PARTIAL_SUFFIX: &str = ".partial";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Family {
    /// `MDX_Net_Models/*.onnx`
    MdxNet,
    /// `MDX_Net_Models/*.ckpt`: Roformer, SCNet, Bandit, MDX23C (told apart by `model_data.json`).
    MdxC,
    /// `VR_Models/*.pth`
    Vr,
    /// `Apollo_Models/*.ckpt|*.bin`
    Apollo,
    /// Meta's SAM-Audio (`facebook/sam-audio-*` on Hugging Face), text-prompted; not in UVR.
    SamAudio,
}

impl Family {
    pub fn label(self) -> &'static str {
        match self {
            Family::MdxNet => "MDX-Net",
            Family::MdxC => "Roformer / SCNet / MDX-C",
            Family::Vr => "VR Arch",
            Family::Apollo => "Apollo",
            Family::SamAudio => "SAM-Audio",
        }
    }
}

/// One export of a model in the models dir.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Converted {
    pub dir: PathBuf,
    /// Bytes of its files in the models dir (a hub export may lack the graphs a backend fetches
    /// when it first runs them).
    pub bytes: u64,
    /// MDX-C: the segment's frame count; VR: the window size; Apollo: the chunk size in seconds;
    /// SAM-Audio: the precision in bits (16, 32); MDX-Net: 0.
    pub dim_t: usize,
    pub model_type: String,
    /// Output stems in graph order (more than two: every stem is written as is).
    pub stems: Vec<String>,
    /// `ModelData.primary_stem` of this export (see [`CatalogModel::primary_stem`]).
    #[serde(skip)]
    pub primary_stem: String,
    /// `mdx_model_stems` of this export (see [`CatalogModel::mdx_stems`]).
    #[serde(skip)]
    pub mdx_stems: Vec<String>,
}

/// A model in the models dir: every export of one UVR model file.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CatalogModel {
    pub family: Family,
    /// The source file's stem, as UVR shows it.
    pub name: String,
    /// The UVR model file the exports came from (`source.file`).
    pub file: String,
    /// UVR's tail MD5 of that file.
    pub hash: String,
    /// The export the engine loads (MDX-Net: its package; MDX-C: the first of `converted`;
    /// VR: the 512 window, UVR's default, never the deverb/denoise chain's 256 window;
    /// Apollo: the 5 s chunk, UVR's default; SAM-Audio: fp16, else fp32). `None`: no runnable export (a VR model with only
    /// the chain's window).
    pub run_path: Option<PathBuf>,
    /// Exports, smallest segment, window or chunk first.
    pub converted: Vec<Converted>,
    /// UVR's `ModelData.primary_stem`, which UVR's ensemble model list filters on: MDX-Net from
    /// UVR's model data; MDX-C the target instrument, the first of two instruments, else
    /// "All Stems"; VR the parameters' primary stem. `None`: no runnable export, Apollo or
    /// SAM-Audio (neither joins an ensemble).
    pub primary_stem: Option<String>,
    /// UVR's `mdx_model_stems`: an MDX-C model's target instrument, else its instruments; empty for
    /// the other families.
    pub mdx_stems: Vec<String>,
    /// The stems a single run writes, named as in the file names (`<input>_(<stem>)`): the primary
    /// and secondary stem, or every stem of a multi-stem MDX-C model ("All Stems"). Empty without a
    /// runnable export.
    pub outputs: Vec<String>,
    /// `secondary_stem` of each of `outputs`: what a multi-stem model writes beside one selected
    /// stem (`--mdxc-stem`, the app's stem selector), e.g. "No Kick".
    pub complements: Vec<String>,
}

/// `SABITORI_UVR_DIR`, when set.
pub fn uvr_dir_from_env() -> Option<PathBuf> {
    std::env::var_os(UVR_DIR_ENV).map(PathBuf::from)
}

/// Environment variable overriding where the settings file is.
pub const SETTINGS_ENV: &str = "SABITORI_SETTINGS";
/// The settings key naming the models folder (absolute, or relative to the executable's folder).
pub const MODELS_DIR_SETTING: &str = "modelsDir";

/// The app's settings file, which the CLI reads too: `SABITORI_SETTINGS`, else `settings.json`
/// next to the executable (the app and the CLI share one folder).
pub fn settings_path() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os(SETTINGS_ENV) {
        return Ok(PathBuf::from(p));
    }
    Ok(exe_dir()?.join("settings.json"))
}

fn exe_dir() -> Result<PathBuf> {
    let exe = std::env::current_exe().context("locating the executable")?;
    Ok(exe.parent().context("executable has no parent folder")?.to_owned())
}

/// Where converted models live: `SABITORI_MODELS_DIR`, else the settings' `modelsDir` (Settings ›
/// Models folder; relative paths are against the executable's folder), else `models/` next to the
/// executable (Sabitori is portable; `env.ps1` points dev builds at the repo's `models/`).
pub fn models_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os(MODELS_DIR_ENV) {
        return Ok(PathBuf::from(dir));
    }
    let exe_dir = exe_dir()?;
    let settings = settings_path()?;
    let configured = match std::fs::read(&settings) {
        Ok(bytes) => {
            let v: serde_json::Value = serde_json::from_slice(&bytes).with_context(|| format!("{}: not valid JSON", settings.display()))?;
            v.get(MODELS_DIR_SETTING).and_then(serde_json::Value::as_str).map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("reading {}", settings.display())),
    };
    Ok(match configured {
        Some(dir) => exe_dir.join(dir),
        None => exe_dir.join("models"),
    })
}

/// ONNX Runtime's optimized-graph cache for GPU sessions
/// (`SessionConfig::optimized_cache`): `<models dir>/.ortcache`. Safe to delete.
pub fn ort_cache_dir() -> Result<PathBuf> {
    Ok(models_dir()?.join(".ortcache"))
}

/// Bytes of the files in `dir` (one level: exports are flat).
fn dir_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|entries| entries.flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum())
        .unwrap_or(0)
}

/// One export folder: its family, source file and hash, and what it offers.
fn read_export(dir: PathBuf) -> Result<(Family, String, String, Converted)> {
    let bytes = dir_bytes(&dir);
    if let Ok(p) = Package::read(&dir) {
        let primary_stem = p.params()?.primary_stem;
        let stems = vec![primary_stem.clone(), uvr::secondary_stem(&primary_stem)];
        let c = Converted { dir, bytes, dim_t: 0, model_type: Family::MdxNet.label().into(), stems, primary_stem, mdx_stems: Vec::new() };
        return Ok((Family::MdxNet, p.source.file, p.source.hash, c));
    }
    if let Ok(m) = vr::Manifest::read(&dir) {
        let kind = if m.vr51 { "VR v5.1" } else { "VR v5" };
        let primary_stem = m.primary_stem.clone();
        let stems = vec![m.primary_stem, m.secondary_stem];
        let c = Converted { dir, bytes, dim_t: m.window, model_type: kind.into(), stems, primary_stem, mdx_stems: Vec::new() };
        return Ok((Family::Vr, m.source.file, m.source.hash, c));
    }
    if let Ok(m) = sam_audio::Manifest::read(&dir) {
        let stems = m.stems();
        let c = Converted {
            dir,
            bytes,
            dim_t: m.bits(),
            model_type: Family::SamAudio.label().into(),
            primary_stem: "All Stems".to_owned(),
            mdx_stems: stems.clone(),
            stems,
        };
        return Ok((Family::SamAudio, m.source.file, m.source.hash, c));
    }
    let m = Manifest::read(&dir)?;
    let apollo = m.model_type == apollo::MODEL_TYPE;
    let dim_t = if apollo { m.chunk / MODEL_RATE as usize } else { m.dim_t };
    // ModelData: the target instrument, else the first of two instruments, else every stem
    let primary_stem = match (&m.target_instrument, m.instruments.len()) {
        (Some(t), _) => t.clone(),
        (None, 2) => m.instruments[0].clone(),
        (None, _) => "All Stems".to_owned(),
    };
    let mdx_stems = m.target_instrument.clone().map_or(m.instruments, |t| vec![t]);
    let c = Converted { dir, bytes, dim_t, model_type: m.model_type, stems: m.stems, primary_stem, mdx_stems };
    Ok((if apollo { Family::Apollo } else { Family::MdxC }, m.source.file, m.source.hash, c))
}

/// Every export in `models_dir`, grouped by source file into models, sorted by family then
/// name. Folders without a manifest, `.partial` folders and stale (older manifest format) or
/// broken exports are skipped: they are not runnable.
pub fn scan(models_dir: &Path) -> Result<Vec<CatalogModel>> {
    let mut groups: HashMap<(Family, String), (String, Vec<Converted>)> = HashMap::new();
    if !models_dir.is_dir() {
        return Ok(Vec::new());
    }
    for entry in std::fs::read_dir(models_dir).with_context(|| format!("reading {}", models_dir.display()))? {
        let dir = entry?.path();
        if dir.file_name().is_some_and(|n| n.to_string_lossy().ends_with(PARTIAL_SUFFIX)) || !dir.join(MANIFEST).is_file() {
            continue;
        }
        let Ok((family, file, hash, c)) = read_export(dir) else { continue };
        groups.entry((family, file)).or_insert_with(|| (hash, Vec::new())).1.push(c);
    }
    let mut out: Vec<CatalogModel> = groups
        .into_iter()
        .map(|((family, file), (hash, mut converted))| {
            converted.sort_by_key(|c| c.dim_t);
            let run = match family {
                Family::MdxNet | Family::MdxC => converted.first(),
                // UVR's default window size is 512; 256 exports serve only the deverb/denoise chain (UVR offers 320+)
                Family::Vr => {
                    converted.iter().find(|c| c.dim_t == 512).or_else(|| converted.iter().find(|c| c.dim_t != vr::DENOISER_WINDOW))
                }
                // UVR's default chunk size is 5 s
                Family::Apollo => converted.iter().find(|c| c.dim_t == apollo::DEFAULT_CHUNK_SECONDS).or(converted.first()),
                // fp16 first (half the memory; the GPU backends run it), else fp32
                Family::SamAudio => converted.first(),
            };
            let (primary_stem, mdx_stems) = match (family, run) {
                (Family::Apollo | Family::SamAudio, _) | (_, None) => (None, Vec::new()),
                (_, Some(c)) => (Some(c.primary_stem.clone()), c.mdx_stems.clone()),
            };
            let outputs = match (family, run) {
                (_, None) => Vec::new(),
                (Family::MdxC, Some(c)) if c.mdx_stems.len() > 2 => c.mdx_stems.clone(),
                (Family::MdxC, Some(c)) => vec![c.primary_stem.clone(), uvr::secondary_stem(&c.primary_stem)],
                (_, Some(c)) => c.stems.clone(),
            };
            let complements = outputs.iter().map(|s| uvr::secondary_stem(s)).collect();
            CatalogModel {
                family,
                name: Path::new(&file).file_stem().unwrap_or_default().to_string_lossy().into_owned(),
                run_path: run.map(|c| c.dir.clone()),
                file,
                hash,
                converted,
                primary_stem,
                mdx_stems,
                outputs,
                complements,
            }
        })
        .collect();
    out.sort_by_key(|m| (m.family, m.name.to_lowercase()));
    Ok(out)
}

/// The graph files of the export in `dir` and the backends that may run each (in
/// [`Backend::ALL`] order): an MDX-Net model every backend; a VR graph the backends it serves; an
/// MDX-C or Apollo stage graph each backend through its variant, a coarse plan's graphs only that
/// plan's backends. `manifest.json` and `gpu-proofs.json`, which every backend reads, are not listed.
pub fn export_files(dir: &Path) -> Result<Vec<(String, Vec<Backend>)>> {
    let mut files: Vec<(String, Vec<Backend>)> = Vec::new();
    let mut add = |file: &str, b: Backend| match files.iter_mut().find(|(f, _)| f == file) {
        Some((_, backends)) if !backends.contains(&b) => backends.push(b),
        Some(_) => {}
        None => files.push((file.to_owned(), vec![b])),
    };
    if let Ok(p) = Package::read(dir) {
        Backend::ALL.into_iter().for_each(|b| add(&p.onnx, b));
    } else if let Ok(m) = sam_audio::Manifest::read(dir) {
        for b in m.backends.iter().copied() {
            m.files().iter().for_each(|f| add(f, b));
        }
    } else if let Ok(m) = vr::Manifest::read(dir) {
        Backend::ALL.into_iter().for_each(|b| add(m.for_backend(b).0, b));
    } else {
        let m = Manifest::read(dir)?;
        for b in Backend::ALL {
            for p in m.plans.iter().filter(|p| p.backends.contains(&b)) {
                p.stages.iter().for_each(|s| add(s.for_backend(b).0, b));
            }
            m.stages.iter().for_each(|s| add(s.for_backend(b).0, b));
        }
    }
    Ok(files)
}

/// The graph files the model in `dir` loads on `backend` when planned for `budget` bytes: for
/// MDX-C and Apollo the plan its load picks ([`mdxc::Plan::fit`]), else the backend's graph.
pub fn run_files(dir: &Path, backend: Backend, budget: u64) -> Result<Vec<String>> {
    if let Ok(p) = Package::read(dir) {
        return Ok(vec![p.onnx]);
    }
    if let Ok(m) = vr::Manifest::read(dir) {
        return Ok(vec![m.for_backend(backend).0.to_owned()]);
    }
    if let Ok(m) = sam_audio::Manifest::read(dir) {
        return Ok(m.files());
    }
    let m = Manifest::read(dir)?;
    let plan = mdxc::Plan::fit(&m, backend, budget).with_context(|| DoesNotFit(dir.to_owned()))?;
    let mut files: Vec<String> = Vec::new();
    for s in plan.stages(&m).0 {
        let graph = s.for_backend(backend).0;
        if !files.iter().any(|f| f == graph) {
            files.push(graph.to_owned());
        }
    }
    Ok(files)
}

/// UVR's fixed chain model `name` ([`CHAIN_MODELS`]) as its window-256 export in `models`
/// (`vr_denoiser`'s crop size).
pub fn chain_export(models: &[CatalogModel], name: &str) -> Result<PathBuf> {
    let w = vr::DENOISER_WINDOW;
    models
        .iter()
        .filter(|m| m.family == Family::Vr && m.name.eq_ignore_ascii_case(name))
        .flat_map(|m| &m.converted)
        .find(|c| c.dim_t == w)
        .map(|c| c.dir.clone())
        .ok_or_else(|| {
            anyhow!(
                "{name} has no window-{w} export in the models dir (UVR's denoise/deverb chain runs it on {w}-frame windows); \
                 convert it with tools/convert_vr.py --model {name}.pth --window {w}"
            )
        })
}

/// A model file in a UVR install, with what the models dir already holds of it.
#[derive(Debug, Clone)]
pub struct UvrModel {
    pub family: Family,
    /// File stem, as UVR shows it.
    pub name: String,
    /// The UVR model file.
    pub path: PathBuf,
    /// Its exports in the models dir (matched by family and file name).
    pub converted: Vec<Converted>,
    /// One of `converted` is runnable ([`CatalogModel::run_path`]).
    pub ready: bool,
}

/// Every model under `<uvr_dir>/models`, sorted by family then name, with the exports of it in
/// `models_dir`. For the Import dialog: running models never needs the UVR folder.
pub fn scan_uvr(uvr_dir: &Path, models_dir: &Path) -> Result<Vec<UvrModel>> {
    let models = uvr_dir.join("models");
    ensure!(models.is_dir(), "{} has no models folder; pick the Ultimate Vocal Remover install folder", uvr_dir.display());
    let mut exports: HashMap<(Family, String), CatalogModel> =
        scan(models_dir)?.into_iter().map(|m| ((m.family, m.file.clone()), m)).collect();
    let sources: [(&str, &[&str], Family); 4] = [
        ("MDX_Net_Models", &["onnx"], Family::MdxNet),
        ("MDX_Net_Models", &["ckpt"], Family::MdxC),
        ("VR_Models", &["pth"], Family::Vr),
        ("Apollo_Models", &["ckpt", "bin"], Family::Apollo),
    ];
    let mut out = Vec::new();
    for (sub, exts, family) in sources {
        let dir = models.join(sub);
        if !dir.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&dir).with_context(|| format!("reading {}", dir.display()))? {
            let path = entry?.path();
            let Some(ext) = path.extension().and_then(|e| e.to_str()) else { continue };
            if !path.is_file() || !exts.iter().any(|x| ext.eq_ignore_ascii_case(x)) {
                continue;
            }
            let file = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
            let (converted, ready) = exports.remove(&(family, file)).map_or((Vec::new(), false), |m| (m.converted, m.run_path.is_some()));
            let name = path.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            out.push(UvrModel { family, name, path, converted, ready });
        }
    }
    out.sort_by_key(|m| (m.family, m.name.to_lowercase()));
    Ok(out)
}

/// The MDX-Net package manifest [`package_mdx`] writes.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PackageManifest<'a> {
    format: u32,
    family: &'a str,
    source: mdx::Source,
    onnx: &'a str,
    uvr_data: &'a serde_json::Map<String, serde_json::Value>,
}

/// The export folder name of a UVR model file with stem `stem`: `<stem>-<suffix>`, every character
/// outside `A-Za-z0-9._-` replaced by `_` (the converters' `sabiconv.cli.export_dir_name`).
pub fn export_dir_name(stem: &str, suffix: &str) -> String {
    let safe: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() || "._-".contains(c) { c } else { '_' }).collect();
    format!("{safe}-{suffix}")
}

/// Packages UVR's MDX-Net `onnx` into `<models_dir>/<name>-mdx/`: the file copied byte for byte
/// plus a manifest carrying UVR's model data for it ([`uvr::model_entry`]). Fails when that data
/// lacks the MDX parameters. Writes into `<dir>.partial`, then renames it over any old package.
pub fn package_mdx(onnx: &Path, models_dir: &Path) -> Result<PathBuf> {
    let file = onnx.file_name().context("model has no file name")?.to_string_lossy().into_owned();
    let (hash, uvr_data) = uvr::model_entry(onnx)?;
    mdx::MdxParams::from_uvr(&uvr_data).with_context(|| format!("{}: UVR's model data", onnx.display()))?;
    let name = export_dir_name(&onnx.file_stem().unwrap_or_default().to_string_lossy(), "mdx");
    let dir = models_dir.join(&name);
    let partial = models_dir.join(format!("{name}{PARTIAL_SUFFIX}"));
    if partial.exists() {
        std::fs::remove_dir_all(&partial).with_context(|| format!("removing {}", partial.display()))?;
    }
    std::fs::create_dir_all(&partial).with_context(|| format!("creating {}", partial.display()))?;
    std::fs::copy(onnx, partial.join(mdx::ONNX)).with_context(|| format!("copying {}", onnx.display()))?;
    let manifest = PackageManifest {
        format: mdx::FORMAT,
        family: mdx::FAMILY,
        source: mdx::Source { file, hash },
        onnx: mdx::ONNX,
        uvr_data: &uvr_data,
    };
    let json = serde_json::to_vec_pretty(&manifest)?;
    std::fs::write(partial.join(MANIFEST), json).with_context(|| format!("writing {}", partial.join(MANIFEST).display()))?;
    if dir.exists() {
        std::fs::remove_dir_all(&dir).with_context(|| format!("removing the old {}", dir.display()))?;
    }
    std::fs::rename(&partial, &dir).with_context(|| format!("renaming {} to {}", partial.display(), dir.display()))?;
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, manifest: serde_json::Value) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join(MANIFEST), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    }

    fn memory() -> serde_json::Value {
        serde_json::json!({ "perRow": 0, "fixed": 0, "widestPerRow": 0, "widestFixed": 0 })
    }

    fn mdxc(format: u32, dim_t: usize) -> serde_json::Value {
        let stage = serde_json::json!({ "onnx": "a.onnx", "inputs": ["spec"], "outputs": ["masks"], "memory": memory(), "weights": 0 });
        serde_json::json!({
            "format": format, "modelType": "BS-Roformer",
            "source": { "file": "roformer.ckpt", "hash": "aa", "config": "roformer.yaml" },
            "uvrData": {}, "input": "spec", "output": "masks", "stages": [stage],
            "sampleRate": MODEL_RATE, "chunk": 352800, "padRight": 0, "dimT": dim_t,
            "stft": { "nFft": 2048, "hop": 441, "window": "hann", "normalized": false },
            "stems": ["Vocals", "Instrumental"], "instruments": ["Vocals", "Instrumental"], "targetInstrument": "Vocals"
        })
    }

    fn vr(window: usize) -> serde_json::Value {
        let band = serde_json::json!({ "sr": 44100, "hl": 512, "n_fft": 1024, "crop_start": 0, "crop_stop": 512, "res_type": "polyphase" });
        serde_json::json!({
            "format": 2, "family": "vr", "source": { "file": "1_HP-UVR.pth", "hash": "bb", "param": "1band.json" },
            "uvrData": { "vr_model_param": "1band", "primary_stem": "Instrumental" },
            "param": { "bins": 512, "sr": 44100, "pre_filter_start": 0, "pre_filter_stop": 0, "band": { "1": band } },
            "primaryStem": "Instrumental", "secondaryStem": "Vocals", "vr51": true,
            "window": window, "offset": 64, "roi": window - 128, "input": "x", "output": "mask", "onnx": "model.onnx",
            "memory": memory(), "weights": 0
        })
    }

    #[test]
    fn scan_groups_exports_and_skips_stale_ones() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch/catalog_test");
        let _ = std::fs::remove_dir_all(&root);
        write(&root.join("aa-t801"), mdxc(3, 801));
        write(&root.join("old-t256"), {
            let mut m = mdxc(2, 256);
            m["source"]["file"] = "stale.ckpt".into();
            m.as_object_mut().unwrap().remove("uvrData");
            m
        });
        write(&root.join("bb-w256"), vr(256));
        write(&root.join("bb-w512"), vr(512));
        write(
            &root.join("cc-mdx"),
            serde_json::json!({
                "format": 1, "family": "mdxNet", "source": { "file": "Kim_Vocal_2.onnx", "hash": "cc" }, "onnx": "model.onnx",
                "uvrData": { "compensate": 1.009, "mdx_dim_f_set": 3072, "mdx_dim_t_set": 8, "mdx_n_fft_scale_set": 7680, "primary_stem": "Vocals" }
            }),
        );
        write(&root.join("dd-mdx.partial"), serde_json::json!({ "format": 1, "family": "mdxNet" }));

        let models = scan(&root).unwrap();
        let summary: Vec<_> = models.iter().map(|m| (m.family, m.name.as_str(), m.converted.len())).collect();
        assert_eq!(summary, [(Family::MdxNet, "Kim_Vocal_2", 1), (Family::MdxC, "roformer", 1), (Family::Vr, "1_HP-UVR", 2)]);
        let run = |i: usize| models[i].run_path.as_ref().unwrap().file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(run(0), "cc-mdx");
        assert_eq!(run(1), "aa-t801");
        assert_eq!(run(2), "bb-w512", "VR runs the 512 window, not the chain's 256");
        assert_eq!(models[0].converted[0].stems, ["Vocals", "Instrumental"]);
        assert_eq!(models[0].primary_stem.as_deref(), Some("Vocals"));
        assert_eq!(models[1].mdx_stems, ["Vocals"]);
        assert_eq!(models[1].outputs, ["Vocals", "Instrumental"], "a target model writes the target and the mix minus it");
        assert_eq!(chain_export(&models, "1_hp-uvr").unwrap().file_name().unwrap(), "bb-w256");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn export_dir_names_are_plain() {
        assert_eq!(export_dir_name("model_bs_roformer_ep_317_sdr_12.9755", "t801"), "model_bs_roformer_ep_317_sdr_12.9755-t801");
        assert_eq!(export_dir_name("a/b\\c:d \u{e9}", "w512"), "a_b_c_d__-w512");
    }
}
