//! Model import from a UVR folder: packages MDX-Net `.onnx` models in Rust
//! ([`catalog::package_mdx`], a copy plus a manifest) and runs the Python
//! converters (`tools/convert.py` for MDX-C, `tools/convert_vr.py` for VR,
//! `tools/convert_apollo.py` for Apollo) as child processes, one model at a
//! time at below-normal priority, and reports their output as `convert`
//! events: [`ConvertEvent`]s, the last one `end`.
//!
//! The converters live in a source checkout (`tools/` with its uv environment
//! `tools/.venv`), found from the executable upwards. Portable builds carry
//! none yet: the import list says so, and only MDX-Net models import.

use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Read},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use sabitori_core::{
    catalog::{self, Family, MODELS_DIR_ENV, UVR_DIR_ENV, UvrModel},
    vr::DENOISER_WINDOW,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, State};

use crate::{AppState, err};

/// Exit status of the converters' RAM watchdog (`sabiconv.guard.start_ram_watchdog`): free RAM or commit
/// dropped under the floor and the converter stopped itself.
const LOW_MEMORY_EXIT: i32 = 3;

const NO_CONVERTER: &str = "Converting MDX-C, VR and Apollo models needs the Python converter (tools/.venv in a Sabitori source checkout, see AGENTS.md); portable builds do not include it yet. MDX-Net models import without it.";

#[cfg(windows)]
const VENV_PYTHON: &str = ".venv/Scripts/python.exe";
#[cfg(not(windows))]
const VENV_PYTHON: &str = ".venv/bin/python";

const FAMILIES: [Family; 3] = [Family::MdxC, Family::Vr, Family::Apollo];

fn script(family: Family) -> Option<&'static str> {
    match family {
        Family::MdxNet => None,
        Family::MdxC => Some("convert.py"),
        Family::Vr => Some("convert_vr.py"),
        Family::Apollo => Some("convert_apollo.py"),
        // Not a UVR model: tools/convert_sam_audio.py converts it from Hugging Face.
        Family::SamAudio => None,
    }
}

/// The converter scripts and the uv environment that runs them.
pub struct Converter {
    /// The checkout holding `tools/`.
    root: PathBuf,
}

impl Converter {
    /// The nearest folder above the executable with `tools/.venv` and every converter script.
    pub fn find() -> Result<Self, String> {
        let exe = std::env::current_exe().map_err(|e| format!("locating the executable: {e}"))?;
        let complete = |dir: &Path| {
            let tools = dir.join("tools");
            tools.join(VENV_PYTHON).is_file() && FAMILIES.iter().filter_map(|&f| script(f)).all(|s| tools.join(s).is_file())
        };
        exe.ancestors().skip(1).find(|d| complete(d)).map(|d| Self { root: d.to_owned() }).ok_or_else(|| NO_CONVERTER.to_owned())
    }

    /// `python tools/<script>` for `family` with the UVR and models folders in its environment, unbuffered
    /// UTF-8 output on pipes, below-normal priority and no console window.
    fn command(&self, family: Family, uvr_dir: &Path, models_dir: &Path) -> Command {
        let tools = self.root.join("tools");
        let mut cmd = Command::new(tools.join(VENV_PYTHON));
        cmd.arg(tools.join(script(family).expect("MDX-Net models need no converter")))
            .current_dir(&self.root)
            .env(UVR_DIR_ENV, uvr_dir)
            .env(MODELS_DIR_ENV, models_dir)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            use windows::Win32::System::Threading::{BELOW_NORMAL_PRIORITY_CLASS, CREATE_NO_WINDOW};
            cmd.creation_flags(BELOW_NORMAL_PRIORITY_CLASS.0 | CREATE_NO_WINDOW.0);
        }
        cmd
    }
}

/// The child process and everything it starts: killing it kills the whole tree.
#[cfg(windows)]
mod tree {
    use std::process::Child;

    use windows::Win32::{
        Foundation::{CloseHandle, HANDLE},
        System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JobObjectExtendedLimitInformation, SetInformationJobObject, TerminateJobObject,
        },
    };

    /// A Job Object holding the child; closing it (also when Sabitori exits) kills every process in it.
    pub struct ProcessTree(HANDLE);

    // SAFETY: a job object handle may be used and closed from any thread.
    unsafe impl Send for ProcessTree {}
    unsafe impl Sync for ProcessTree {}

    impl ProcessTree {
        pub fn new(child: &Child) -> Result<Self, String> {
            use std::os::windows::io::AsRawHandle;
            // SAFETY: plain Win32 calls on a fresh job handle and the live child's process handle.
            unsafe {
                let job = Self(CreateJobObjectW(None, windows::core::PCWSTR::null()).map_err(|e| format!("creating a job object: {e}"))?);
                let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                SetInformationJobObject(
                    job.0,
                    JobObjectExtendedLimitInformation,
                    (&raw const limits).cast(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                )
                .map_err(|e| format!("configuring the job object: {e}"))?;
                AssignProcessToJobObject(job.0, HANDLE(child.as_raw_handle()))
                    .map_err(|e| format!("adding the converter to its job object: {e}"))?;
                Ok(job)
            }
        }

        pub fn kill(&self, _child: &mut Child) {
            // SAFETY: the handle is open until drop. A failure leaves nothing to clean up: the tree is gone.
            let _ = unsafe { TerminateJobObject(self.0, 1) };
        }
    }

    impl Drop for ProcessTree {
        fn drop(&mut self) {
            // SAFETY: closed once, here.
            let _ = unsafe { CloseHandle(self.0) };
        }
    }
}

#[cfg(not(windows))]
mod tree {
    use std::process::Child;

    pub struct ProcessTree;

    impl ProcessTree {
        pub fn new(_child: &Child) -> Result<Self, String> {
            Ok(Self)
        }

        pub fn kill(&self, child: &mut Child) {
            let _ = child.kill();
        }
    }
}

use tree::ProcessTree;

fn spawn(mut cmd: Command) -> Result<(Child, ProcessTree), String> {
    let mut child = cmd.spawn().map_err(|e| format!("starting {}: {e}", cmd.get_program().to_string_lossy()))?;
    match ProcessTree::new(&child) {
        Ok(tree) => Ok((child, tree)),
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(e)
        }
    }
}

/// What the converter says about one model file (`--list`).
#[derive(Debug, Clone, PartialEq)]
enum Support {
    Supported,
    Unsupported(String),
}

/// One `--list` line: `NAME  [HASH]  …  supported (…)` or `NAME  [HASH]  …  unsupported: REASON`.
fn parse_list_line(line: &str) -> Option<(String, Support)> {
    let (name, rest) = line.split_once("  [")?;
    let (_hash, rest) = rest.split_once(']')?;
    const UNSUPPORTED: &str = "  unsupported: ";
    if let Some(i) = rest.find(UNSUPPORTED) {
        return Some((name.to_owned(), Support::Unsupported(rest[i + UNSUPPORTED.len()..].trim().to_owned())));
    }
    rest.contains("  supported (").then(|| (name.to_owned(), Support::Supported))
}

fn list_family(conv: &Converter, family: Family, uvr_dir: &Path, models_dir: &Path) -> Result<Vec<(String, Support)>, String> {
    let name = script(family).expect("convertible family");
    let mut cmd = conv.command(family, uvr_dir, models_dir);
    cmd.arg("--list");
    let (child, tree) = spawn(cmd)?;
    let out = child.wait_with_output().map_err(|e| format!("{name} --list: {e}"))?;
    drop(tree);
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(5).collect::<Vec<_>>().into_iter().rev().collect();
        return Err(format!("{name} --list failed ({}): {}", out.status, tail.join("\n")));
    }
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| parse_list_line(l).ok_or_else(|| format!("{name} --list printed an unexpected line: {l}")))
        .collect()
}

/// `--list` answers for one UVR folder.
struct SupportCache {
    uvr_dir: PathBuf,
    map: BTreeMap<(Family, String), Support>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "camelCase")]
pub enum ModelState {
    /// Runnable: packaged or converted into the models folder.
    Ready,
    /// An MDX-Net `.onnx` not packaged yet: imports at once, without the converter.
    Packageable,
    Convertible,
    Unsupported {
        reason: String,
    },
    /// Not converted, and no converter here to tell whether it would convert.
    Unconverted,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportModel {
    pub family: Family,
    pub name: String,
    /// The UVR model file (what `start_conversion` takes).
    pub path: PathBuf,
    /// `Some(256)`: the deverb/denoise chain's export of a [`catalog::CHAIN_MODELS`] model (its own
    /// row); `None`: the model's default export.
    pub window: Option<usize>,
    #[serde(flatten)]
    pub state: ModelState,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportList {
    /// Why nothing can be converted here; `null` = the converter is available.
    pub unavailable: Option<String>,
    pub models: Vec<ImportModel>,
}

fn file_name(path: &Path) -> String {
    path.file_name().unwrap_or_default().to_string_lossy().into_owned()
}

/// UVR's deverb/denoise models, which also need a window-256 export for the chain.
fn is_chain_model(m: &UvrModel) -> bool {
    m.family == Family::Vr && catalog::CHAIN_MODELS.contains(&m.name.as_str())
}

fn import_list(models: Vec<UvrModel>, support: Option<&BTreeMap<(Family, String), Support>>, unavailable: Option<String>) -> ImportList {
    let state = |m: &UvrModel, ready: bool| {
        if ready {
            ModelState::Ready
        } else if m.family == Family::MdxNet {
            ModelState::Packageable
        } else if let Some(map) = support {
            match map.get(&(m.family, file_name(&m.path))) {
                Some(Support::Supported) => ModelState::Convertible,
                Some(Support::Unsupported(reason)) => ModelState::Unsupported { reason: reason.clone() },
                None => {
                    ModelState::Unsupported { reason: format!("{} --list does not list it", script(m.family).unwrap_or("the converter")) }
                }
            }
        } else {
            ModelState::Unconverted
        }
    };
    let mut out = Vec::with_capacity(models.len() + catalog::CHAIN_MODELS.len());
    for m in models {
        // The deverb/denoise chain's export comes right after the model's own row.
        let chain = is_chain_model(&m).then(|| ImportModel {
            family: m.family,
            name: m.name.clone(),
            path: m.path.clone(),
            window: Some(DENOISER_WINDOW),
            state: state(&m, m.converted.iter().any(|c| c.dim_t == DENOISER_WINDOW)),
        });
        let own = state(&m, m.ready);
        out.push(ImportModel { family: m.family, name: m.name, path: m.path, window: None, state: own });
        out.extend(chain);
    }
    ImportList { unavailable, models: out }
}

/// The UVR folder's models with their import state. Asks the converters (`--list`, a few seconds
/// each) once per UVR folder, again when `refresh` is set.
fn list(uvr_dir: &Path, models_dir: &Path, cache: &Mutex<Option<SupportCache>>, refresh: bool) -> Result<ImportList, String> {
    let models = catalog::scan_uvr(uvr_dir, models_dir).map_err(err)?;
    let conv = match Converter::find() {
        Ok(c) => c,
        Err(reason) => return Ok(import_list(models, None, Some(reason))),
    };
    let mut cache = cache.lock().map_err(|_| "converter list lock poisoned".to_owned())?;
    if refresh || cache.as_ref().is_none_or(|c| c.uvr_dir != uvr_dir) {
        let mut map = BTreeMap::new();
        // One converter at a time: each loads torch.
        for family in FAMILIES {
            if models.iter().any(|m| m.family == family) {
                map.extend(list_family(&conv, family, uvr_dir, models_dir)?.into_iter().map(|(file, s)| ((family, file), s)));
            }
        }
        *cache = Some(SupportCache { uvr_dir: uvr_dir.to_owned(), map });
    }
    Ok(import_list(models, cache.as_ref().map(|c| &c.map), None))
}

#[derive(Debug, Clone)]
struct Item {
    family: Family,
    /// The UVR model file (its file name is the converter's `--model`).
    path: PathBuf,
    /// `--window` (VR chain exports).
    window: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Stream {
    Stdout,
    Stderr,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum Outcome {
    Done {
        converted: usize,
        failed: usize,
    },
    Cancelled,
    /// The converter's RAM watchdog stopped it; the rest of the queue did not run.
    LowMemory,
    Failed {
        message: String,
    },
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum ConvertEvent {
    /// Model `index` of `count` starts (`window`: a chain export's window size).
    Model { index: usize, count: usize, family: Family, file: String, window: Option<usize> },
    /// One line of converter output.
    Line { stream: Stream, text: String },
    /// The converter exited (`code` is its exit status).
    ModelDone { index: usize, ok: bool, code: Option<i32> },
    /// The queue ended; `list` is the rescanned import list (`rescanError` when that failed).
    End { outcome: Outcome, list: Option<ImportList>, rescan_error: Option<String> },
}

type Emit<'a> = &'a (dyn Fn(ConvertEvent) + Sync);

/// Sends each line of `pipe` (split at `\n` and `\r`, so progress bars come through) as a `Line` event.
fn pump(pipe: impl Read, stream: Stream, emit: Emit) {
    let mut reader = BufReader::new(pipe);
    let mut buf = Vec::new();
    loop {
        buf.clear();
        match reader.read_until(b'\n', &mut buf) {
            Ok(0) | Err(_) => return,
            Ok(_) => {}
        }
        for text in String::from_utf8_lossy(&buf).split(['\r', '\n']).map(str::trim_end).filter(|t| !t.is_empty()) {
            emit(ConvertEvent::Line { stream, text: text.to_owned() });
        }
    }
}

/// Runs `cmd` to the end, streaming its output. `None`: cancelled (the process tree was killed).
fn run_streaming(cmd: Command, cancel: &AtomicBool, emit: Emit) -> Result<Option<ExitStatus>, String> {
    let (mut child, tree) = spawn(cmd)?;
    let stdout = child.stdout.take().expect("stdout is piped");
    let stderr = child.stderr.take().expect("stderr is piped");
    std::thread::scope(|s| {
        s.spawn(|| pump(stdout, Stream::Stdout, emit));
        s.spawn(|| pump(stderr, Stream::Stderr, emit));
        let result = loop {
            if cancel.load(Ordering::Relaxed) {
                tree.kill(&mut child);
                let _ = child.wait();
                break Ok(None);
            }
            match child.try_wait() {
                Ok(Some(status)) => break Ok(Some(status)),
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(e) => {
                    tree.kill(&mut child);
                    let _ = child.wait();
                    break Err(format!("waiting for the converter: {e}"));
                }
            }
        };
        // Anything the converter left behind would hold the pipes open.
        tree.kill(&mut child);
        result
    })
}

/// Imports `items` one after another: MDX-Net models are packaged here, the others run their
/// converter (`conv`, present whenever such an item is). Stops at a cancel or a low-memory stop.
fn run_queue(conv: Option<&Converter>, uvr_dir: &Path, models_dir: &Path, items: &[Item], cancel: &AtomicBool, emit: Emit) -> Outcome {
    let (mut converted, mut failed) = (0, 0);
    for (index, item) in items.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Outcome::Cancelled;
        }
        let file = file_name(&item.path);
        emit(ConvertEvent::Model { index, count: items.len(), family: item.family, file: file.clone(), window: item.window });
        if item.family == Family::MdxNet {
            let (ok, text) = match catalog::package_mdx(&item.path, models_dir) {
                Ok(dir) => (true, format!("packaged into {}", dir.display())),
                Err(e) => (false, format!("{e:#}")),
            };
            emit(ConvertEvent::Line { stream: if ok { Stream::Stdout } else { Stream::Stderr }, text });
            emit(ConvertEvent::ModelDone { index, ok, code: None });
            if ok {
                converted += 1;
            } else {
                failed += 1;
            }
            continue;
        }
        let Some(conv) = conv else { return Outcome::Failed { message: NO_CONVERTER.to_owned() } };
        let mut cmd = conv.command(item.family, uvr_dir, models_dir);
        cmd.arg("--model").arg(&file);
        if let Some(w) = item.window {
            cmd.arg("--window").arg(w.to_string());
        }
        let status = match run_streaming(cmd, cancel, emit) {
            Ok(Some(status)) => status,
            Ok(None) => return Outcome::Cancelled,
            Err(message) => return Outcome::Failed { message },
        };
        emit(ConvertEvent::ModelDone { index, ok: status.success(), code: status.code() });
        if status.code() == Some(LOW_MEMORY_EXIT) {
            return Outcome::LowMemory;
        }
        if status.success() {
            converted += 1;
        } else {
            failed += 1;
        }
    }
    Outcome::Done { converted, failed }
}

/// Conversion state: at most one converter process at a time.
#[derive(Default)]
pub struct Conversions {
    running: Mutex<Option<Arc<AtomicBool>>>,
    support: Arc<Mutex<Option<SupportCache>>>,
}

impl Conversions {
    pub fn is_running(&self) -> bool {
        // The worker holds the other reference until it finishes.
        self.running.lock().is_ok_and(|r| r.as_ref().is_some_and(|c| Arc::strong_count(c) > 1))
    }
}

/// The UVR folder's models with their import state. While a conversion runs, the converters' last
/// answers are reused (no second converter process).
#[tauri::command]
pub async fn import_models(state: State<'_, AppState>, uvr_dir: PathBuf, refresh: bool) -> Result<ImportList, String> {
    let support = state.convert.support.clone();
    let refresh = refresh && !state.convert.is_running();
    tauri::async_runtime::spawn_blocking(move || list(&uvr_dir, &catalog::models_dir().map_err(err)?, &support, refresh))
        .await
        .map_err(|e| e.to_string())?
}

/// One model to import: a UVR model file from `import_models`, with the window of a chain export.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConvertTarget {
    path: PathBuf,
    /// `Some(256)`: the chain's export of a [`catalog::CHAIN_MODELS`] model; `None`: the default export.
    #[serde(default)]
    window: Option<usize>,
}

/// Imports the given UVR model files (paths from `import_models`) in the background: packages
/// MDX-Net models, converts the rest; progress arrives as `convert` events. Frees the model a
/// separation job kept loaded first: the converters' torch passes may use the GPU.
#[tauri::command]
pub fn start_conversion(app: AppHandle, state: State<'_, AppState>, uvr_dir: PathBuf, models: Vec<ConvertTarget>) -> Result<(), String> {
    let models_dir = catalog::models_dir().map_err(err)?;
    let catalog = catalog::scan_uvr(&uvr_dir, &models_dir).map_err(err)?;
    let items = models
        .iter()
        .map(|t| {
            let m = catalog
                .iter()
                .find(|m| m.path == t.path)
                .ok_or_else(|| format!("{} is not a model of {}", t.path.display(), uvr_dir.display()))?;
            if t.window.is_some_and(|w| w != DENOISER_WINDOW || !is_chain_model(m)) {
                return Err(format!("{}: only the chain models take a window-{DENOISER_WINDOW} export", m.name));
            }
            Ok(Item { family: m.family, path: m.path.clone(), window: t.window })
        })
        .collect::<Result<Vec<_>, _>>()?;
    if items.is_empty() {
        return Err("no models selected".into());
    }
    let conv = if items.iter().any(|i| i.family != Family::MdxNet) { Some(Converter::find()?) } else { None };
    let mut running = state.convert.running.lock().map_err(|_| "conversion lock poisoned")?;
    if running.as_ref().is_some_and(|c| Arc::strong_count(c) > 1) {
        return Err("a conversion is already running".into());
    }
    // `start_job` refuses while this is set, so no job starts after the unload below.
    let cancel = Arc::new(AtomicBool::new(false));
    *running = Some(cancel.clone());
    if state.download.is_running() {
        *running = None;
        return Err("a model download is running; convert models when it ends".into());
    }
    if state.jobs.is_running() || state.jobs.unload().is_err() {
        *running = None;
        return Err("a separation job is running; convert models when it ends".into());
    }
    let support = state.convert.support.clone();
    std::thread::Builder::new()
        .name("sabitori-convert".into())
        .spawn(move || {
            let emit = |e: ConvertEvent| {
                let _ = app.emit("convert", e);
            };
            let outcome = run_queue(conv.as_ref(), &uvr_dir, &models_dir, &items, &cancel, &emit);
            let (list, rescan_error) = match list(&uvr_dir, &models_dir, &support, false) {
                Ok(l) => (Some(l), None),
                Err(e) => (None, Some(e)),
            };
            // Release the running marker before announcing the end, so the UI can start the next one at once.
            drop(cancel);
            emit(ConvertEvent::End { outcome, list, rescan_error });
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Kills the running converter and everything it started; the queue stops.
#[tauri::command]
pub fn cancel_conversion(state: State<'_, AppState>) {
    if let Ok(running) = state.convert.running.lock()
        && let Some(c) = running.as_ref()
    {
        c.store(true, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_list_lines() {
        assert_eq!(
            parse_list_line("UVR-DeNoise-Lite.pth  [51ea8c43a6928ed3c10ef5cb2707d57b]  supported (v5.1, 1band_sr44100_hl1024)"),
            Some(("UVR-DeNoise-Lite.pth".into(), Support::Supported))
        );
        assert_eq!(
            parse_list_line("BS_Inst_EXP_VRL.ckpt  [490993ba65cd8b61a97a7c61650ddb7d]  BS_Inst_EXP_VRL.yaml  supported (BS-Roformer v2)"),
            Some(("BS_Inst_EXP_VRL.ckpt".into(), Support::Supported))
        );
        assert_eq!(
            parse_list_line("aspiration.ckpt  [8f3de8e3c99566c4258e2be2b9a35a86]  -  unsupported: no UVR model data for this hash"),
            Some(("aspiration.ckpt".into(), Support::Unsupported("no UVR model data for this hash".into())))
        );
        assert_eq!(parse_list_line("Traceback (most recent call last):"), None);
    }

    #[test]
    fn chain_models_get_a_window_256_row() {
        let vr = |name: &str, windows: &[usize]| UvrModel {
            family: Family::Vr,
            name: name.into(),
            path: PathBuf::from(format!("{name}.pth")),
            ready: windows.iter().any(|&w| w != DENOISER_WINDOW),
            converted: windows
                .iter()
                .map(|&w| catalog::Converted {
                    dir: PathBuf::from(format!("w{w}")),
                    bytes: 0,
                    dim_t: w,
                    model_type: "VR v5.1".into(),
                    stems: Vec::new(),
                    primary_stem: "Vocals".into(),
                    mdx_stems: Vec::new(),
                })
                .collect(),
        };
        let support: BTreeMap<_, _> = ["1_HP-UVR.pth", "UVR-DeEcho-DeReverb.pth", "UVR-DeNoise-Lite.pth"]
            .into_iter()
            .map(|f| ((Family::Vr, f.to_owned()), Support::Supported))
            .collect();
        let models = vec![vr("1_HP-UVR", &[]), vr("UVR-DeEcho-DeReverb", &[512]), vr("UVR-DeNoise-Lite", &[256])];
        let rows: Vec<_> = import_list(models, Some(&support), None).models.into_iter().map(|m| (m.name, m.window, m.state)).collect();
        assert_eq!(
            rows,
            [
                ("1_HP-UVR".into(), None, ModelState::Convertible),
                ("UVR-DeEcho-DeReverb".into(), None, ModelState::Ready),
                ("UVR-DeEcho-DeReverb".into(), Some(256), ModelState::Convertible),
                ("UVR-DeNoise-Lite".into(), None, ModelState::Convertible),
                ("UVR-DeNoise-Lite".into(), Some(256), ModelState::Ready),
            ]
        );
    }

    /// Real conversion through the app's code path: cancels one converter run (no export left
    /// behind), then converts `UVR-DeNoise-Lite` (VR, ~30 s, CPU or CUDA torch) into
    /// `.scratch/convert_test` and checks the catalog lists it ready. Needs `SABITORI_UVR_DIR` and
    /// `tools/.venv`; a heavy job: run it alone (`.scratch/heavy.lock`) with
    /// `cargo test -p sabitori --lib convert -- --ignored`.
    #[test]
    #[ignore]
    fn converts_and_cancels_vr_model() {
        let uvr = catalog::uvr_dir_from_env().expect("SABITORI_UVR_DIR");
        let conv = Converter::find().expect("tools/.venv");
        let out = conv.root.join(".scratch").join("convert_test");
        let _ = std::fs::remove_dir_all(&out);
        std::fs::create_dir_all(&out).unwrap();
        let items = [Item { family: Family::Vr, path: uvr.join("models/VR_Models/UVR-DeNoise-Lite.pth"), window: None }];
        let log = |e: ConvertEvent| eprintln!("{e:?}");

        let cancel = AtomicBool::new(false);
        let outcome = run_queue(Some(&conv), &uvr, &out, &items, &cancel, &|e| {
            if matches!(e, ConvertEvent::Line { .. }) {
                cancel.store(true, Ordering::Relaxed);
            }
            log(e);
        });
        assert_eq!(outcome, Outcome::Cancelled);
        let cache = Mutex::new(None);
        let listed = list(&uvr, &out, &cache, false).unwrap();
        let denoise = |l: &ImportList| l.models.iter().find(|m| m.name == "UVR-DeNoise-Lite").unwrap().state.clone();
        assert_eq!(denoise(&listed), ModelState::Convertible);

        let outcome = run_queue(Some(&conv), &uvr, &out, &items, &AtomicBool::new(false), &log);
        assert_eq!(outcome, Outcome::Done { converted: 1, failed: 0 });
        let listed = list(&uvr, &out, &cache, false).unwrap();
        assert_eq!(denoise(&listed), ModelState::Ready);
    }
}
