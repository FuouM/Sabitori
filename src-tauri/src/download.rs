//! Model downloads from the hub (`sabitori_core::hub`): `hub_index` lists the hub's models with
//! their installed state, `start_download` fetches exports one after another on a worker thread
//! and reports `download` events ([`DownloadEvent`]s, the last one `end`).
//!
//! Downloads, conversions and separation jobs exclude each other: an export folder may be
//! replaced, and a kept model must not hold its files.

use std::{
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use sabitori_core::{
    catalog,
    hub::{self, Cancelled, Hub, HubExport, Index, ListedModel},
    update,
};
use serde::Serialize;
use tauri::{AppHandle, Emitter, State};
use yojin::runtime::Backend;

use crate::{AppState, err};

/// Progress events per export at most this often (and always the last one).
const PROGRESS_EVERY: Duration = Duration::from_millis(100);

/// Download state: at most one download queue at a time, and the index the UI picked from.
#[derive(Default)]
pub struct Downloads {
    running: Mutex<Option<Arc<AtomicBool>>>,
    index: Mutex<Option<Arc<Index>>>,
}

impl Downloads {
    pub fn is_running(&self) -> bool {
        // The worker holds the other reference until it finishes.
        self.running.lock().is_ok_and(|r| r.as_ref().is_some_and(|c| Arc::strong_count(c) > 1))
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HubIndex {
    /// The hub base URL (`SABITORI_HUB_URL` or Hugging Face).
    hub: String,
    models: Vec<ListedModel>,
}

/// Fetches the hub's `index.json` and checks which exports are installed in the models dir.
#[tauri::command]
pub async fn hub_index(state: State<'_, AppState>) -> Result<HubIndex, String> {
    let (index, listing) = tauri::async_runtime::spawn_blocking(|| {
        let hub = Hub::from_env();
        let index = hub.fetch_index().map_err(err)?;
        let listing =
            HubIndex { hub: hub.base().to_owned(), models: hub::listing(index.models.clone(), &catalog::models_dir().map_err(err)?) };
        Ok::<_, String>((index, listing))
    })
    .await
    .map_err(|e| e.to_string())??;
    *state.download.index.lock().map_err(|_| "download index lock poisoned")? = Some(Arc::new(index));
    Ok(listing)
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum DownloadEvent {
    /// Export `index` of `count` starts.
    Export { index: usize, count: usize, dir: String, name: String, variant: usize },
    /// Bytes of the current export.
    Progress { dir: String, done: u64, total: u64 },
    /// The export is in place.
    Done { dir: String },
    /// The export failed; the queue goes on with the next one.
    Error { dir: String, message: String },
    /// The user cancelled during this export; its `.partial` folder stays for a resume.
    Cancelled { dir: String },
    /// The queue ended.
    End { downloaded: usize, failed: usize, cancelled: bool },
}

/// Downloads `exports` one after another (the graphs `backend` may run, else every file); stops
/// at a cancel.
fn run_queue(
    models_dir: &Path,
    exports: &[(String, HubExport)],
    backend: Option<Backend>,
    cancel: &AtomicBool,
    emit: &dyn Fn(DownloadEvent),
) -> DownloadEvent {
    let hub = Hub::from_env();
    let (mut downloaded, mut failed) = (0, 0);
    for (index, (name, e)) in exports.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return DownloadEvent::End { downloaded, failed, cancelled: true };
        }
        emit(DownloadEvent::Export { index, count: exports.len(), dir: e.dir.clone(), name: name.clone(), variant: e.variant });
        let mut last: Option<Instant> = None;
        let progress = |p: hub::Progress| {
            if p.done < p.total && last.is_some_and(|t| t.elapsed() < PROGRESS_EVERY) {
                return;
            }
            last = Some(Instant::now());
            emit(DownloadEvent::Progress { dir: e.dir.clone(), done: p.done, total: p.total });
        };
        let select = |f: &hub::HubFile| backend.is_none_or(|b| f.used_by(b));
        match hub.download(e, models_dir, &select, progress, &|| cancel.load(Ordering::Relaxed)) {
            Ok(()) => {
                downloaded += 1;
                emit(DownloadEvent::Done { dir: e.dir.clone() });
            }
            Err(x) if x.downcast_ref::<Cancelled>().is_some() => {
                emit(DownloadEvent::Cancelled { dir: e.dir.clone() });
                return DownloadEvent::End { downloaded, failed, cancelled: true };
            }
            Err(x) => {
                failed += 1;
                emit(DownloadEvent::Error { dir: e.dir.clone(), message: format!("{x:#}") });
            }
        }
    }
    DownloadEvent::End { downloaded, failed, cancelled: false }
}

/// The hub export `dir` and its model's name, from the last `hub_index`.
fn hub_export(state: &AppState, dir: &str) -> Result<(String, HubExport), String> {
    let index =
        state.download.index.lock().map_err(|_| "download index lock poisoned")?.clone().ok_or("load the hub's model list first")?;
    index
        .models
        .iter()
        .find_map(|m| m.exports.iter().find(|e| e.dir == dir).map(|e| (m.name.clone(), e.clone())))
        .ok_or_else(|| format!("{dir} is not an export on the hub"))
}

/// Downloads the given exports (`dir`s from the last `hub_index`) in the background: the graphs
/// `backend` may run, or every file when `backend` is `null`. Progress arrives as `download`
/// events. Frees the model a separation job kept loaded first: its export folder may be replaced.
#[tauri::command]
pub fn start_download(app: AppHandle, state: State<'_, AppState>, exports: Vec<String>, backend: Option<Backend>) -> Result<(), String> {
    let items = exports.iter().map(|dir| hub_export(&state, dir)).collect::<Result<Vec<_>, _>>()?;
    if items.is_empty() {
        return Err("no models selected".into());
    }
    let models_dir = catalog::models_dir().map_err(err)?;
    let mut running = state.download.running.lock().map_err(|_| "download lock poisoned")?;
    if running.as_ref().is_some_and(|c| Arc::strong_count(c) > 1) {
        return Err("a download is already running".into());
    }
    // `start_job` and `start_conversion` refuse while this is set, so neither starts after the checks below.
    let cancel = Arc::new(AtomicBool::new(false));
    *running = Some(cancel.clone());
    if state.convert.is_running() {
        *running = None;
        return Err("a model conversion is running; download models when it ends".into());
    }
    if state.jobs.is_running() || state.jobs.unload().is_err() {
        *running = None;
        return Err("a separation job is running; download models when it ends".into());
    }
    std::thread::Builder::new()
        .name("sabitori-download".into())
        .spawn(move || {
            let emit = |e: DownloadEvent| {
                let _ = app.emit("download", e);
            };
            let end = run_queue(&models_dir, &items, backend, &cancel, &emit);
            // Release the running marker before announcing the end, so the UI can start the next one at once.
            drop(cancel);
            emit(end);
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Installs hub export `dir` by its manifest alone (a few KB) and returns its folder: the model
/// lists and runs at once, and a job fetches the graphs its plan runs on its backend. Refuses a
/// folder of that name already in the models dir (an installed or a local export).
#[tauri::command]
pub async fn install_model(state: State<'_, AppState>, dir: String) -> Result<String, String> {
    let (_, export) = hub_export(&state, &dir)?;
    let models_dir = catalog::models_dir().map_err(err)?;
    let target = models_dir.join(&export.dir);
    if target.exists() {
        return Err(format!("{} already exists in the models folder", export.dir));
    }
    tauri::async_runtime::spawn_blocking(move || {
        Hub::from_env().download(&export, &models_dir, &|_| false, |_| {}, &|| false).map_err(err)?;
        Ok::<_, String>(target.to_string_lossy().into_owned())
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Deletes export folders (`dir`: folder names in the models dir). Refuses while a job, download
/// or conversion runs; frees the model a job kept loaded first.
#[tauri::command]
pub fn delete_exports(state: State<'_, AppState>, dirs: Vec<String>) -> Result<(), String> {
    if state.download.is_running() || state.convert.is_running() {
        return Err("a download or conversion is running".into());
    }
    if state.jobs.is_running() || state.jobs.unload().is_err() {
        return Err("a separation job is running; delete models when it ends".into());
    }
    let models_dir = catalog::models_dir().map_err(err)?;
    for dir in &dirs {
        let plain = Path::new(dir).components().count() == 1 && !dir.is_empty() && !dir.contains(['/', '\\']) && dir != "." && dir != "..";
        let path = models_dir.join(dir);
        if !plain || !path.join(sabitori_core::mdxc::MANIFEST).is_file() {
            return Err(format!("{dir} is not an export in the models folder"));
        }
    }
    for dir in &dirs {
        let path = models_dir.join(dir);
        std::fs::remove_dir_all(&path).map_err(|e| format!("deleting {}: {e}", path.display()))?;
        // A download of it that was cancelled.
        let partial = models_dir.join(format!("{dir}{}", catalog::PARTIAL_SUFFIX));
        if partial.is_dir() {
            std::fs::remove_dir_all(&partial).map_err(|e| format!("deleting {}: {e}", partial.display()))?;
        }
    }
    Ok(())
}

/// The latest release against this app folder: what an update would download.
#[tauri::command]
pub async fn update_check() -> Result<update::Plan, String> {
    tauri::async_runtime::spawn_blocking(|| update::Updater::from_env().check(&update::app_dir()?))
        .await
        .map_err(|e| e.to_string())?
        .map_err(err)
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum UpdateEvent {
    /// Bytes of the update downloaded.
    Progress { done: u64, total: u64 },
    /// The update stopped; nothing was replaced.
    Error { message: String },
    /// The user cancelled; the downloaded files stay for the next try.
    Cancelled,
}

/// Downloads the latest release's changed files in the background (`update` events), puts them in
/// place, starts the new app and quits. Runs in the download slot: jobs, conversions and model
/// downloads wait for it; `cancel_download` stops it.
#[tauri::command]
pub fn start_update(app: AppHandle, state: State<'_, AppState>) -> Result<(), String> {
    let mut running = state.download.running.lock().map_err(|_| "download lock poisoned")?;
    if running.as_ref().is_some_and(|c| Arc::strong_count(c) > 1) {
        return Err("a download is running".into());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    *running = Some(cancel.clone());
    if state.convert.is_running() {
        *running = None;
        return Err("a model conversion is running; update when it ends".into());
    }
    if state.jobs.is_running() || state.jobs.unload().is_err() {
        *running = None;
        return Err("a separation job is running; update when it ends".into());
    }
    std::thread::Builder::new()
        .name("sabitori-update".into())
        .spawn(move || {
            let emit = |e: UpdateEvent| {
                let _ = app.emit("update", e);
            };
            let result = (|| -> anyhow::Result<std::path::PathBuf> {
                let dir = update::app_dir()?;
                let updater = update::Updater::from_env();
                let plan = updater.check(&dir)?;
                anyhow::ensure!(plan.newer, "Sabitori {} is up to date", plan.current);
                let mut last: Option<Instant> = None;
                let progress = |p: hub::Progress| {
                    if p.done < p.total && last.is_some_and(|t| t.elapsed() < PROGRESS_EVERY) {
                        return;
                    }
                    last = Some(Instant::now());
                    emit(UpdateEvent::Progress { done: p.done, total: p.total });
                };
                updater.download(&plan, &dir, progress, &|| cancel.load(Ordering::Relaxed))?;
                update::apply(&plan, &dir)?;
                Ok(dir)
            })();
            match result {
                Ok(dir) => {
                    // The new executable is in place under the old name; start it and leave.
                    match std::process::Command::new(dir.join("sabitori.exe")).current_dir(&dir).spawn() {
                        Ok(_) => app.exit(0),
                        Err(e) => emit(UpdateEvent::Error { message: format!("updated; restart Sabitori to use it ({e})") }),
                    }
                }
                Err(e) if e.downcast_ref::<Cancelled>().is_some() => emit(UpdateEvent::Cancelled),
                Err(e) => emit(UpdateEvent::Error { message: format!("{e:#}") }),
            }
            drop(cancel);
        })
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Stops the running download after its current read; the export's `.partial` folder stays.
#[tauri::command]
pub fn cancel_download(state: State<'_, AppState>) {
    if let Ok(running) = state.download.running.lock()
        && let Some(c) = running.as_ref()
    {
        c.store(true, Ordering::Relaxed);
    }
}
