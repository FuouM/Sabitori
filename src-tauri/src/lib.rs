//! Sabitori desktop app: Tauri commands over `sabitori-core`.

mod convert;
mod download;
mod job;
mod peaks;
mod settings;

use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
};

use sabitori_core::catalog::{CatalogModel, models_dir, scan, uvr_dir_from_env};
use serde::Serialize;
use tauri::{AppHandle, Manager, State};
use yojin::runtime::{Backend, EpDevice, Runtime, default_cpu_threads};

#[derive(Default)]
struct AppState {
    /// ONNX Runtime allows one environment per process: created on first use, then shared.
    runtime: Mutex<Option<Arc<Runtime>>>,
    jobs: job::Jobs,
    convert: convert::Conversions,
    download: download::Downloads,
    peaks: peaks::Cache,
}

impl AppState {
    fn runtime(&self) -> Result<Arc<Runtime>, String> {
        let mut slot = self.runtime.lock().map_err(|_| "runtime lock poisoned".to_owned())?;
        if let Some(rt) = &*slot {
            return Ok(rt.clone());
        }
        let rt = Arc::new(Runtime::beside_exe().map_err(err)?);
        *slot = Some(rt.clone());
        Ok(rt)
    }
}

fn err(e: anyhow::Error) -> String {
    format!("{e:#}")
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BackendInfo {
    id: Backend,
    label: &'static str,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SystemInfo {
    version: &'static str,
    runtime_dir: PathBuf,
    ep_devices: Vec<EpDevice>,
    #[cfg(windows)]
    adapters: Vec<yojin::gpu::AdapterInfo>,
    cpu_threads: usize,
    backends: Vec<BackendInfo>,
    /// `SABITORI_UVR_DIR`: the Import dialog's default UVR folder when the user has not picked one.
    uvr_dir: Option<PathBuf>,
}

#[tauri::command]
async fn system_info(state: State<'_, AppState>) -> Result<SystemInfo, String> {
    let rt = state.runtime()?;
    tauri::async_runtime::spawn_blocking(move || {
        Ok(SystemInfo {
            version: env!("CARGO_PKG_VERSION"),
            runtime_dir: rt.dir().to_owned(),
            ep_devices: rt.devices(),
            #[cfg(windows)]
            adapters: yojin::gpu::adapters().map_err(err)?,
            cpu_threads: default_cpu_threads(),
            backends: Backend::ALL.iter().map(|&b| BackendInfo { id: b, label: b.label() }).collect(),
            uvr_dir: uvr_dir_from_env(),
        })
    })
    .await
    .map_err(|e| e.to_string())?
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelsLocation {
    /// The models folder in use.
    dir: PathBuf,
    /// `SABITORI_MODELS_DIR` sets it; the settings' `modelsDir` is ignored.
    from_env: bool,
}

/// Where the models are read from ([`models_dir`]: the environment, the settings' `modelsDir`, else `models/` next to the exe).
#[tauri::command]
fn models_location() -> Result<ModelsLocation, String> {
    Ok(ModelsLocation { dir: models_dir().map_err(err)?, from_env: std::env::var_os(sabitori_core::catalog::MODELS_DIR_ENV).is_some() })
}

/// The models in the models dir; no UVR folder needed.
#[tauri::command]
async fn scan_models() -> Result<Vec<CatalogModel>, String> {
    tauri::async_runtime::spawn_blocking(move || scan(&models_dir().map_err(err)?).map_err(err)).await.map_err(|e| e.to_string())?
}

#[cfg(windows)]
#[tauri::command]
async fn vram(adapter: u32) -> Result<yojin::gpu::VramState, String> {
    tauri::async_runtime::spawn_blocking(move || yojin::gpu::Gpu::open(adapter)?.state()).await.map_err(|e| e.to_string())?.map_err(err)
}

#[cfg(not(windows))]
#[tauri::command]
async fn vram(_adapter: u32) -> Result<(), String> {
    Err("VRAM accounting is implemented for Windows (DXGI) only".into())
}

/// Runs the queued files with `request`'s settings.
#[tauri::command]
fn start_job(app: AppHandle, state: State<'_, AppState>, request: job::StartJob) -> Result<(), String> {
    let rt = state.runtime()?;
    // Checked after the job is marked running: `start_conversion` and `start_download` mark
    // themselves, then check the job.
    let (convert, download) = (&state.convert, &state.download);
    state.jobs.start(Arc::new(app), rt, request, || {
        if convert.is_running() {
            Some("a model conversion is running; separate when it ends".to_owned())
        } else {
            download.is_running().then(|| "a model download is running; separate when it ends".to_owned())
        }
    })
}

/// The GPU safety ledger of the models dir; `restart`: the fault that stopped this process's GPU work
/// (its device is gone until the app restarts).
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GpuSafetyInfo {
    ledger: yojin::safety::LedgerState,
    restart: Option<yojin::safety::Fault>,
}

#[tauri::command]
async fn gpu_safety() -> Result<GpuSafetyInfo, String> {
    tauri::async_runtime::spawn_blocking(|| -> anyhow::Result<GpuSafetyInfo> {
        let ledger = sabitori_core::gpu_safety::ledger()?.state()?;
        Ok(GpuSafetyInfo { ledger, restart: yojin::safety::poisoned() })
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(err)
}

/// Clears the GPU lockout (and with `faults` the recorded faults).
#[tauri::command]
async fn clear_gpu_lockout(faults: bool) -> Result<GpuSafetyInfo, String> {
    tauri::async_runtime::spawn_blocking(move || -> anyhow::Result<GpuSafetyInfo> {
        let ledger = sabitori_core::gpu_safety::ledger()?;
        ledger.clear(true, faults)?;
        Ok(GpuSafetyInfo { ledger: ledger.state()?, restart: yojin::safety::poisoned() })
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(err)
}

/// Cancels the job: the file being separated stops at once, the rest stay queued.
#[tauri::command]
fn cancel_job(state: State<'_, AppState>) {
    state.jobs.cancel();
}

#[tauri::command]
fn queue_snapshot(state: State<'_, AppState>) -> job::Snapshot {
    state.jobs.snapshot()
}

#[tauri::command]
fn queue_add(app: AppHandle, state: State<'_, AppState>, paths: Vec<PathBuf>) {
    state.jobs.add(&app, paths);
}

/// Removes items that are not running.
#[tauri::command]
fn queue_remove(app: AppHandle, state: State<'_, AppState>, ids: Vec<job::ItemId>) {
    state.jobs.remove(&app, &ids);
}

#[tauri::command]
fn queue_reorder(app: AppHandle, state: State<'_, AppState>, id: job::ItemId, to: usize) -> Result<(), String> {
    state.jobs.reorder(&app, id, to)
}

#[tauri::command]
fn queue_retry(app: AppHandle, state: State<'_, AppState>, id: job::ItemId) -> Result<(), String> {
    state.jobs.retry(&app, id)
}

#[tauri::command]
fn queue_cancel(app: AppHandle, state: State<'_, AppState>, id: job::ItemId) -> Result<(), String> {
    state.jobs.cancel_item(&app, id)
}

/// Pauses after the current model run (the model stays loaded) or resumes.
#[tauri::command]
fn queue_pause(app: AppHandle, state: State<'_, AppState>, paused: bool) {
    state.jobs.set_paused(&app, paused);
}

/// Frees the model the last job kept loaded.
#[tauri::command]
fn unload_model(state: State<'_, AppState>) -> Result<(), String> {
    state.jobs.unload()
}

/// Lets the WebView play queue item `id`'s files through the asset protocol: its input and, once done, its outputs.
/// The static scope is empty; nothing else is reachable.
#[tauri::command]
fn allow_media(app: AppHandle, state: State<'_, AppState>, id: job::ItemId) -> Result<(), String> {
    let scope = app.asset_protocol_scope();
    for path in state.jobs.files(id)? {
        scope.allow_file(&path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Min/max peaks of `columns` equal spans of an audio file, decoded on a worker thread; cached per path and mtime.
#[tauri::command]
async fn waveform(state: State<'_, AppState>, path: PathBuf, columns: usize) -> Result<peaks::Peaks, String> {
    let key = (path.clone(), peaks::Cache::mtime(&path).map_err(err)?, columns);
    if let Some(hit) = state.peaks.get(&key) {
        return Ok(hit);
    }
    let peaks =
        tauri::async_runtime::spawn_blocking(move || peaks::compute(&path, columns)).await.map_err(|e| e.to_string())?.map_err(err)?;
    state.peaks.put(key, peaks.clone());
    Ok(peaks)
}

/// WebView2's profile folder override (the app's UI cache and storage).
const WEBVIEW_DATA_ENV: &str = "WEBVIEW2_USER_DATA_FOLDER";
/// Where the portable app keeps it: next to the executable, never in `%LOCALAPPDATA%`.
const WEBVIEW_DATA_DIR: &str = "webview";

pub fn run() {
    // An explicit folder (gui.ps1 sets one) wins.
    if std::env::var_os(WEBVIEW_DATA_ENV).is_none()
        && let Ok(dir) = sabitori_core::update::app_dir()
    {
        // SAFETY: no other thread runs yet; Tauri's runtime and the webview start below.
        unsafe { std::env::set_var(WEBVIEW_DATA_ENV, dir.join(WEBVIEW_DATA_DIR)) };
    }
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(AppState::default())
        .setup(|_| {
            // Files the last update set aside. Right after an update the old process may still be
            // exiting and hold its executable: try again a little later.
            if let Ok(dir) = sabitori_core::update::app_dir() {
                std::thread::spawn(move || {
                    sabitori_core::update::cleanup(&dir);
                    std::thread::sleep(std::time::Duration::from_secs(5));
                    sabitori_core::update::cleanup(&dir);
                });
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            system_info,
            scan_models,
            models_location,
            vram,
            start_job,
            cancel_job,
            queue_snapshot,
            queue_add,
            queue_remove,
            queue_reorder,
            queue_retry,
            queue_cancel,
            queue_pause,
            unload_model,
            gpu_safety,
            clear_gpu_lockout,
            convert::import_models,
            convert::start_conversion,
            convert::cancel_conversion,
            download::hub_index,
            download::start_download,
            download::cancel_download,
            download::install_model,
            download::delete_exports,
            download::update_check,
            download::start_update,
            settings::load_settings,
            settings::save_settings,
            waveform,
            allow_media
        ])
        .run(tauri::generate_context!())
        .expect("error while running Sabitori");
}
