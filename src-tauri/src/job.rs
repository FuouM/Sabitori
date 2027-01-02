//! The separation queue: files with ids, separated one at a time by a worker
//! thread with the settings of the `start_job` that started it. Files added
//! while it runs join it with those settings. The worker keeps the
//! [`Separator`] (and its loaded model) between files and between jobs unless
//! the job asks to unload it.
//!
//! Controls, at any time:
//! - pause: the worker parks after the current model run (or before the next
//!   file). The model stays loaded and the file's progress stays in memory,
//!   so resume continues with the next model run, with the same result.
//! - cancel an item: a queued item is skipped; the running one stops within a
//!   node (the memory guard's [`Stopper`] terminates the ONNX Runtime run) and
//!   writes nothing. The model stays loaded for the next item.
//! - cancel the job: cancels the running item and stops the worker; the other
//!   items stay queued.
//! - remove, reorder, retry items that are not running.
//!
//! Events: `queue` carries a [`Snapshot`] after every change; `job` the
//! engine's [`QueueEvent`]s (`file` = item id) and one [`JobEnd`] per job.

use std::{
    path::PathBuf,
    sync::{Arc, Condvar, Mutex, MutexGuard},
};

use sabitori_core::{
    apollo,
    encode::OutputFormat,
    hub::Fetcher,
    mdx::MdxOptions,
    recipe::{Chain, ModelOptions, Recipe},
    sam_audio::SamOptions,
    separate::{Feed, FileError, FileResult, Job, QueueEvent, Separator, StemChoice},
    vr::VrOptions,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};
use yojin::{
    guard::{Stopped, Stopper, Tripped},
    plan::DoesNotFit,
    runtime::{Backend, Runtime, SessionConfig},
    safety::Policy,
};

/// The settings of a job; the files come from the queue.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StartJob {
    /// One model or an ensemble.
    recipe: Recipe,
    /// Secondary models, vocal splitter, deverb, denoise model; absent = none.
    #[serde(default)]
    chain: Chain,
    backend: Backend,
    adapter: u32,
    cpu_threads: usize,
    dml_graph_fusion: bool,
    webgpu_vulkan: bool,
    batch: usize,
    /// `null` = UVR's default overlap.
    overlap: Option<f32>,
    /// MDX-C (Roformer, SCNet) overlap N.
    mdxc_overlap: usize,
    /// A multi-stem MDX-C model's one stem (UVR's stem selector); absent/`null` = all stems.
    #[serde(default)]
    mdxc_stem: Option<String>,
    /// Apollo overlap (0–50); absent = UVR's default.
    #[serde(default = "default_apollo_overlap")]
    apollo_overlap: usize,
    /// SAM-Audio steps, chunking and seed; absent = its defaults.
    #[serde(default)]
    sam: SamOptions,
    /// VR settings; absent = UVR's defaults (batch comes from `batch`).
    #[serde(default)]
    vr: VrOptions,
    denoise: bool,
    invert_spec: bool,
    stems: StemChoice,
    format: OutputFormat,
    normalize: bool,
    /// `null` = next to each input.
    out_dir: Option<PathBuf>,
    /// Bytes; `null` = the OS budget.
    vram_cap: Option<u64>,
    /// Keep the model on the device after the job for the next one.
    keep_loaded: bool,
    /// Process priority while the job runs; absent = normal.
    #[serde(default)]
    priority: Priority,
    /// Run only these queue items (queued again first when done, failed or cancelled); absent = every queued item.
    #[serde(default)]
    only: Option<Vec<ItemId>>,
}

/// The app's process priority class during a job (ONNX Runtime's and the DSP threads inherit it).
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub enum Priority {
    #[default]
    Normal,
    BelowNormal,
}

/// Sets the process priority while alive; back to normal on drop.
struct PriorityScope;

impl PriorityScope {
    fn set(p: Priority) -> Self {
        set_priority(p);
        Self
    }
}

impl Drop for PriorityScope {
    fn drop(&mut self) {
        set_priority(Priority::Normal);
    }
}

#[cfg(windows)]
fn set_priority(p: Priority) {
    use windows::Win32::System::Threading::{BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, NORMAL_PRIORITY_CLASS, SetPriorityClass};
    let class = match p {
        Priority::Normal => NORMAL_PRIORITY_CLASS,
        Priority::BelowNormal => BELOW_NORMAL_PRIORITY_CLASS,
    };
    // SAFETY: the current-process pseudo handle is always valid.
    let _ = unsafe { SetPriorityClass(GetCurrentProcess(), class) };
}

#[cfg(not(windows))]
fn set_priority(_: Priority) {}

fn default_apollo_overlap() -> usize {
    apollo::DEFAULT_OVERLAP
}

/// The last `job` event of a job.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum JobEnd {
    /// No queued item is left (items may have failed or been cancelled).
    Done,
    /// The job was cancelled; the remaining items stay queued.
    Cancelled,
    /// The job could not run (e.g. not enough free memory to start); the items stay queued.
    /// `memory`: the memory guard refused or stopped it, or the model's plan does not fit the VRAM limit.
    /// `gpu`: GPU safety stopped it ([`GpuStop`]).
    Failed { message: String, memory: bool, gpu: Option<GpuStop> },
}

/// Why GPU safety ([`sabitori_core::gpu_safety`]) stopped a job.
#[derive(Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum GpuStop {
    /// A lost GPU device, or GPU work locked after an earlier fault.
    Fault,
    /// A graph never proven on the backend.
    Unproven,
}

impl GpuStop {
    fn of(e: &anyhow::Error) -> Option<Self> {
        if sabitori_core::gpu_safety::is_gpu_fault(e) {
            Some(Self::Fault)
        } else {
            sabitori_core::gpu_safety::is_unproven(e).then_some(Self::Unproven)
        }
    }
}

pub type ItemId = usize;

#[derive(Serialize, Clone, Debug)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum ItemState {
    Queued,
    /// Being separated or written.
    Running,
    Done {
        result: FileResult,
    },
    Failed {
        message: String,
        /// The memory guard stopped it (VRAM over the job limit, or RAM/commit under the floor; the queue
        /// pauses), or the model's plan does not fit the job's VRAM limit ([`DoesNotFit`]).
        memory: bool,
        /// GPU safety stopped it (the job ends: the next items would stop the same way).
        gpu: Option<GpuStop>,
    },
    Cancelled,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Item {
    id: ItemId,
    path: PathBuf,
    state: ItemState,
}

/// The queue as the UI shows it.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    items: Vec<Item>,
    paused: bool,
    /// A job's worker is alive.
    running: bool,
}

/// Where the queue reports (the app: Tauri events).
pub trait Sink: Send + Sync + 'static {
    fn job(&self, e: &QueueEvent);
    fn end(&self, e: &JobEnd);
    fn queue(&self, s: &Snapshot);
}

impl Sink for AppHandle {
    fn job(&self, e: &QueueEvent) {
        let _ = self.emit("job", e);
    }

    fn end(&self, e: &JobEnd) {
        let _ = self.emit("job", e);
    }

    fn queue(&self, s: &Snapshot) {
        let _ = self.emit("queue", s);
    }
}

#[derive(Default)]
struct State {
    items: Vec<Item>,
    next_id: ItemId,
    paused: bool,
    running: bool,
    /// The item being separated, and its queue's stopper.
    current: Option<(ItemId, Stopper)>,
    /// `current` was cancelled (its stopper is stopped).
    cancel_current: bool,
    /// The job was cancelled.
    stop: bool,
    /// The running job takes only these items ([`StartJob::only`]).
    only: Option<Vec<ItemId>>,
}

impl State {
    fn snapshot(&self) -> Snapshot {
        Snapshot { items: self.items.clone(), paused: self.paused, running: self.running }
    }

    fn item(&mut self, id: ItemId) -> Result<&mut Item, String> {
        self.items.iter_mut().find(|it| it.id == id).ok_or_else(|| format!("no queue item {id}"))
    }

    fn set(&mut self, id: ItemId, state: ItemState) {
        if let Ok(it) = self.item(id) {
            it.state = state;
        }
    }

    /// Item `it` is queued and the running job (if any) takes it.
    fn takes(&self, it: &Item) -> bool {
        matches!(it.state, ItemState::Queued) && self.only.as_ref().is_none_or(|o| o.contains(&it.id))
    }

    fn has_queued(&self) -> bool {
        self.items.iter().any(|it| self.takes(it))
    }

    /// Stops the item being separated at once.
    fn cancel_current(&mut self) {
        if let Some((_, stopper)) = &self.current {
            stopper.stop();
            self.cancel_current = true;
        }
    }
}

#[derive(Default)]
struct Queue {
    state: Mutex<State>,
    /// Wakes a parked worker (resume, cancel).
    wake: Condvar,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Default)]
pub struct Jobs {
    separator: Arc<Mutex<Option<Separator>>>,
    queue: Arc<Queue>,
}

impl Jobs {
    pub fn snapshot(&self) -> Snapshot {
        self.queue.lock().snapshot()
    }

    /// Queues `paths` (files already in the queue are skipped).
    pub fn add(&self, sink: &dyn Sink, paths: Vec<PathBuf>) {
        let mut s = self.queue.lock();
        for path in paths {
            if s.items.iter().any(|it| it.path == path) {
                continue;
            }
            let id = s.next_id;
            s.next_id += 1;
            s.items.push(Item { id, path, state: ItemState::Queued });
        }
        sink.queue(&s.snapshot());
    }

    /// Removes the items in `ids` that are not running.
    pub fn remove(&self, sink: &dyn Sink, ids: &[ItemId]) {
        let mut s = self.queue.lock();
        s.items.retain(|it| matches!(it.state, ItemState::Running) || !ids.contains(&it.id));
        sink.queue(&s.snapshot());
    }

    /// Moves item `id` to position `to` (clamped); the worker takes the first queued item.
    pub fn reorder(&self, sink: &dyn Sink, id: ItemId, to: usize) -> Result<(), String> {
        let mut s = self.queue.lock();
        let from = s.items.iter().position(|it| it.id == id).ok_or_else(|| format!("no queue item {id}"))?;
        let item = s.items.remove(from);
        let to = to.min(s.items.len());
        s.items.insert(to, item);
        sink.queue(&s.snapshot());
        Ok(())
    }

    /// The files of item `id`: its input, then its outputs once done.
    pub fn files(&self, id: ItemId) -> Result<Vec<PathBuf>, String> {
        let mut s = self.queue.lock();
        let it = s.item(id)?;
        let mut files = vec![it.path.clone()];
        if let ItemState::Done { result } = &it.state {
            files.extend(result.stems.iter().map(|st| st.path.clone()));
        }
        Ok(files)
    }

    /// Queues a finished, failed or cancelled item again (a running job picks it up).
    pub fn retry(&self, sink: &dyn Sink, id: ItemId) -> Result<(), String> {
        let mut s = self.queue.lock();
        let it = s.item(id)?;
        if matches!(it.state, ItemState::Queued | ItemState::Running) {
            return Err("the item is queued or running".into());
        }
        it.state = ItemState::Queued;
        sink.queue(&s.snapshot());
        Ok(())
    }

    /// Cancels item `id`: skipped when queued, stopped at once when being
    /// separated; an item already being written finishes.
    pub fn cancel_item(&self, sink: &dyn Sink, id: ItemId) -> Result<(), String> {
        let mut s = self.queue.lock();
        let separating = s.current.as_ref().is_some_and(|(c, _)| *c == id);
        let it = s.item(id)?;
        match it.state {
            ItemState::Queued => it.state = ItemState::Cancelled,
            ItemState::Running if separating => {
                s.cancel_current();
                self.queue.wake.notify_all();
            }
            _ => return Ok(()),
        }
        sink.queue(&s.snapshot());
        Ok(())
    }

    /// Cancels the job: the item being separated stops at once, the others stay queued.
    pub fn cancel(&self) {
        let mut s = self.queue.lock();
        if s.running {
            s.stop = true;
            s.cancel_current();
            self.queue.wake.notify_all();
        }
    }

    pub fn set_paused(&self, sink: &dyn Sink, paused: bool) {
        let mut s = self.queue.lock();
        s.paused = paused;
        self.queue.wake.notify_all();
        sink.queue(&s.snapshot());
    }

    /// Starts a worker on the queued items with `job`'s settings. `conflict`
    /// runs after the job is marked running (with no lock held) and refuses
    /// the job with its message, so a task that checks [`Jobs::is_running`]
    /// after marking itself cannot start alongside this job.
    pub fn start(
        &self,
        sink: Arc<dyn Sink>,
        rt: Arc<Runtime>,
        job: StartJob,
        conflict: impl FnOnce() -> Option<String>,
    ) -> Result<(), String> {
        if job.cpu_threads == 0 || job.batch == 0 {
            return Err("cpuThreads and batch must be at least 1".into());
        }
        let engine_job = engine_job(&job)?;
        engine_job.validate().map_err(|e| format!("{e:#}"))?;
        {
            let mut s = self.queue.lock();
            if s.running {
                return Err("a job is already running".into());
            }
            if let Some(ids) = &job.only {
                for it in s.items.iter_mut().filter(|it| ids.contains(&it.id)) {
                    it.state = ItemState::Queued;
                }
            }
            s.only = job.only.clone();
            if !s.has_queued() {
                s.only = None;
                return Err("no queued files".into());
            }
            s.running = true;
            s.stop = false;
            s.paused = false;
        }
        if let Some(message) = conflict() {
            let mut s = self.queue.lock();
            s.running = false;
            s.only = None;
            return Err(message);
        }
        sink.queue(&self.queue.lock().snapshot());
        let slot = self.separator.clone();
        let queue = self.queue.clone();
        let spawned = std::thread::Builder::new().name("sabitori-job".into()).spawn({
            let sink = sink.clone();
            let queue = queue.clone();
            move || {
                let _priority = PriorityScope::set(job.priority);
                let end = match slot.lock() {
                    Ok(mut guard) => {
                        let separator = guard.get_or_insert_with(|| Separator::new(rt).with_fetcher(Arc::new(Fetcher::from_env())));
                        let end = work(&queue, &*sink, separator, &engine_job);
                        if !job.keep_loaded {
                            separator.unload();
                        }
                        end
                    }
                    Err(_) => JobEnd::Failed { message: "separator lock poisoned".into(), memory: false, gpu: None },
                };
                // Release the running marker before announcing the end, so the UI can start the next job at once.
                let mut s = queue.lock();
                s.running = false;
                s.stop = false;
                s.only = None;
                sink.queue(&s.snapshot());
                drop(s);
                sink.end(&end);
            }
        });
        if let Err(e) = spawned {
            let mut s = queue.lock();
            s.running = false;
            s.only = None;
            return Err(e.to_string());
        }
        Ok(())
    }

    /// Whether a job was accepted and has not ended (its worker may not hold the separator yet).
    pub fn is_running(&self) -> bool {
        self.queue.lock().running
    }

    pub fn unload(&self) -> Result<(), String> {
        let mut guard = self.separator.try_lock().map_err(|_| "a job is using the model".to_owned())?;
        if let Some(s) = guard.as_mut() {
            s.unload();
        }
        Ok(())
    }
}

/// The engine's view of the queue: hands out queued items in order and parks while paused.
struct WorkerFeed<'a> {
    queue: &'a Queue,
    sink: &'a dyn Sink,
}

impl Feed for WorkerFeed<'_> {
    fn next(&self, stop: &Stopper) -> Option<(usize, PathBuf)> {
        let mut s = self.queue.lock();
        loop {
            // A cancel of the previous item that came after it was separated still stopped this
            // queue's guard: end the queue; the worker starts a fresh one.
            if s.stop || s.cancel_current {
                return None;
            }
            let i = s.items.iter().position(|it| s.takes(it))?;
            if s.paused {
                s = self.queue.wake.wait(s).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            let it = &mut s.items[i];
            it.state = ItemState::Running;
            let next = (it.id, it.path.clone());
            s.current = Some((next.0, stop.clone()));
            self.sink.queue(&s.snapshot());
            return Some(next);
        }
    }

    fn pause_point(&self) {
        let mut s = self.queue.lock();
        while s.paused && !s.stop && !s.cancel_current {
            s = self.queue.wake.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Runs the queue until no queued item is left or the job is cancelled. Each
/// cancelled or failed item ends one engine queue (and its memory guard); the
/// next one starts with a fresh guard and the model still loaded.
fn work(queue: &Queue, sink: &dyn Sink, separator: &mut Separator, job: &Job) -> JobEnd {
    let feed = WorkerFeed { queue, sink };
    loop {
        // After a memory-guard trip the queue pauses: start the next guard only once resumed.
        feed.pause_point();
        let outcome = separator.run_queue(job, &feed, &|e: QueueEvent| {
            if let QueueEvent::FileDone { file, result } = &e {
                let mut s = queue.lock();
                s.set(*file, ItemState::Done { result: result.clone() });
                sink.queue(&s.snapshot());
            }
            sink.job(&e);
        });
        let mut s = queue.lock();
        let mut end = None;
        if let Err(e) = outcome {
            match e.downcast_ref::<FileError>().map(|f| f.file) {
                Some(id) if e.is::<Stopped>() => s.set(id, ItemState::Cancelled),
                Some(id) => {
                    let tripped = e.is::<Tripped>();
                    let gpu = GpuStop::of(&e);
                    let message = format!("{e:#}");
                    s.set(id, ItemState::Failed { message: message.clone(), memory: tripped || e.is::<DoesNotFit>(), gpu });
                    // Memory ran short: wait for the user before loading the model again.
                    s.paused |= tripped;
                    // GPU safety: every next item would stop the same way.
                    if gpu.is_some() {
                        end = Some(JobEnd::Failed { message, memory: false, gpu });
                    }
                }
                None => {
                    end = Some(JobEnd::Failed {
                        message: format!("{e:#}"),
                        memory: e.is::<Tripped>() || e.is::<DoesNotFit>(),
                        gpu: GpuStop::of(&e),
                    })
                }
            }
        }
        // A file the stopped queue separated but did not write runs again.
        for it in &mut s.items {
            if matches!(it.state, ItemState::Running) {
                it.state = ItemState::Queued;
            }
        }
        s.current = None;
        s.cancel_current = false;
        if s.stop {
            end = Some(JobEnd::Cancelled);
        }
        if end.is_none() && !s.has_queued() {
            end = Some(JobEnd::Done);
        }
        sink.queue(&s.snapshot());
        if let Some(end) = end {
            return end;
        }
    }
}

/// The engine's [`Job`] for a request.
fn engine_job(job: &StartJob) -> Result<Job, String> {
    let mut session = SessionConfig::new(job.backend);
    // Only fails when the executable path is unknown; loads then run uncached.
    session.optimized_cache = sabitori_core::catalog::ort_cache_dir().ok();
    session.adapter = job.adapter;
    session.cpu_threads = job.cpu_threads;
    session.dml_graph_fusion = job.dml_graph_fusion;
    session.webgpu_vulkan = job.webgpu_vulkan;
    session.safety = Some(sabitori_core::gpu_safety::safety(Policy::Proven).map_err(|e| format!("{e:#}"))?);
    Ok(Job {
        recipe: job.recipe.clone(),
        chain: job.chain.clone(),
        options: ModelOptions {
            mdx: MdxOptions {
                overlap: job.overlap,
                batch: job.batch,
                denoise: job.denoise,
                compensate: None,
                invert_spec: job.invert_spec,
            },
            mdxc_overlap: job.mdxc_overlap,
            mdxc_stem: job.mdxc_stem.clone(),
            apollo_overlap: job.apollo_overlap,
            sam: job.sam.clone(),
            vr: VrOptions { batch: job.batch, ..job.vr.clone() },
        },
        stems: job.stems,
        format: job.format,
        normalize: job.normalize,
        out_dir: job.out_dir.clone(),
        session,
        vram_cap: job.vram_cap,
    })
}

#[cfg(test)]
mod tests {
    use std::{
        path::Path,
        time::{Duration, Instant},
    };

    use super::*;

    #[derive(Default)]
    struct Log {
        /// Time, item and `done` of every `separating` event.
        separating: Vec<(Instant, ItemId, usize)>,
        snapshots: Vec<(Instant, Snapshot)>,
        ends: Vec<(Instant, JobEnd)>,
    }

    #[derive(Default)]
    struct Recorder {
        log: Mutex<Log>,
        changed: Condvar,
    }

    impl Recorder {
        fn record(&self, f: impl FnOnce(&mut Log)) {
            f(&mut self.log.lock().unwrap());
            self.changed.notify_all();
        }

        /// Waits until `cond` holds (2 min at most: a 20 s clip takes seconds).
        fn wait(&self, what: &str, cond: impl Fn(&Log) -> bool) -> MutexGuard<'_, Log> {
            let (log, timeout) = self.changed.wait_timeout_while(self.log.lock().unwrap(), Duration::from_secs(120), |l| !cond(l)).unwrap();
            assert!(!timeout.timed_out(), "timed out waiting for {what}");
            log
        }

        fn wait_end(&self, n: usize) -> (Instant, JobEnd) {
            self.wait("the job's end", |l| l.ends.len() >= n).ends[n - 1].clone()
        }
    }

    impl Sink for Recorder {
        fn job(&self, e: &QueueEvent) {
            if let QueueEvent::Engine { file, event: sabitori_core::separate::Event::Separating { done, .. } } = e {
                self.record(|l| l.separating.push((Instant::now(), *file, *done)));
            }
        }

        fn end(&self, e: &JobEnd) {
            self.record(|l| l.ends.push((Instant::now(), e.clone())));
        }

        fn queue(&self, s: &Snapshot) {
            self.record(|l| l.snapshots.push((Instant::now(), s.clone())));
        }
    }

    fn states(jobs: &Jobs) -> Vec<(ItemId, String)> {
        jobs.snapshot().items.iter().map(|it| (it.id, format!("{:?}", it.state).split([' ', '{']).next().unwrap().to_owned())).collect()
    }

    #[test]
    fn queue_edits() {
        let jobs = Jobs::default();
        let rec = Recorder::default();
        jobs.add(&rec, vec!["a.wav".into(), "b.wav".into(), "a.wav".into()]);
        assert_eq!(states(&jobs), [(0, "Queued".into()), (1, "Queued".into())]);
        jobs.reorder(&rec, 1, 0).unwrap();
        jobs.cancel_item(&rec, 0).unwrap();
        assert_eq!(states(&jobs), [(1, "Queued".into()), (0, "Cancelled".into())]);
        jobs.retry(&rec, 0).unwrap();
        assert!(jobs.retry(&rec, 0).is_err(), "a queued item cannot be retried");
        jobs.remove(&rec, &[1]);
        assert_eq!(states(&jobs), [(0, "Queued".into())]);
        jobs.set_paused(&rec, true);
        assert!(jobs.snapshot().paused);
        assert_eq!(rec.log.lock().unwrap().snapshots.len(), 6);
    }

    /// The app's `StartJob` (src/App.tsx): `vr` carries UVR's VR settings without `batch` (the job's `batch` sets it).
    #[test]
    fn app_request_parses() {
        let job: StartJob = serde_json::from_value(serde_json::json!({
            "recipe": { "kind": "single", "model": "m-mdx" },
            "backend": "directml", "adapter": 0, "cpuThreads": 6, "dmlGraphFusion": true, "webgpuVulkan": false, "batch": 2,
            "overlap": null, "mdxcOverlap": 2, "apolloOverlap": 2,
            "vr": { "aggression": 5, "tta": false, "postProcess": false, "postProcessThreshold": 0.2, "highEnd": false },
            "denoise": false, "invertSpec": false, "stems": "both", "format": { "kind": "wav", "bits": 16 }, "normalize": false,
            "outDir": null, "vramCap": null, "keepLoaded": true, "priority": "belowNormal"
        }))
        .unwrap();
        assert_eq!(job.batch, 2);
        assert_eq!(job.vr.aggression, 5);
    }

    fn request(model: &str, backend: &str, out: &Path) -> StartJob {
        serde_json::from_value(serde_json::json!({
            "recipe": { "kind": "single", "model": model },
            "backend": backend, "adapter": 0, "cpuThreads": 6, "dmlGraphFusion": false, "webgpuVulkan": false, "batch": 1,
            "overlap": null, "mdxcOverlap": 2, "denoise": false, "invertSpec": false, "stems": "both",
            "format": { "kind": "wav", "bits": 32 }, "normalize": false, "outDir": out, "vramCap": null, "keepLoaded": true
        }))
        .unwrap()
    }

    /// Files in `dir`, sorted.
    fn files(dir: &Path) -> Vec<PathBuf> {
        let mut f: Vec<_> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
        f.sort();
        f
    }

    #[cfg(windows)]
    fn vram_usage() -> u64 {
        yojin::gpu::Gpu::open(0).unwrap().state().unwrap().usage
    }

    #[cfg(not(windows))]
    fn vram_usage() -> u64 {
        0
    }

    const MB: f64 = 1024.0 * 1024.0;

    /// Pause/resume and cancel on a real model, under the memory guard: three
    /// clips uninterrupted, then paused mid-file and resumed (outputs must be
    /// byte-identical), then a cancel mid-run (latency from the request to the
    /// queue's cancelled state, no output files), then a retry of the
    /// cancelled item with the model kept from the stopped run (identical to
    /// the uninterrupted output). Prints the measurements.
    /// `SABITORI_TEST_MODEL=<export folder> [SABITORI_TEST_BACKEND=directml]
    /// cargo test -p sabitori --lib queue_controls_on_a_model -- --ignored --nocapture`
    #[test]
    #[ignore = "runs a model on the GPU; set SABITORI_TEST_MODEL"]
    fn queue_controls_on_a_model() {
        let model = std::env::var("SABITORI_TEST_MODEL").expect("SABITORI_TEST_MODEL: an export folder");
        let backend = std::env::var("SABITORI_TEST_BACKEND").unwrap_or_else(|_| "directml".into());
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let scratch = root.join(".scratch");
        let clips: Vec<PathBuf> = ["clip20.wav", "clip10.wav", "clip20_48.wav"].iter().map(|c| scratch.join(c)).collect();
        let out = scratch.join("queue_test");
        let _ = std::fs::remove_dir_all(&out);
        let dirs = ["plain", "paused", "cancelled", "retried"].map(|d| out.join(d));
        dirs.iter().for_each(|d| std::fs::create_dir_all(d).unwrap());
        let rt = Arc::new(Runtime::new(root).unwrap());
        let baseline = vram_usage();
        let jobs = Jobs::default();
        let rec = Arc::new(Recorder::default());
        let start = |dir: &Path| jobs.start(rec.clone(), rt.clone(), request(&model, &backend, dir), || None).unwrap();
        // `SABITORI_TEST_CANCEL_ONLY=1`: only the cancel measurement (no reference outputs, no retry check).
        let full = std::env::var_os("SABITORI_TEST_CANCEL_ONLY").is_none();
        let mut ends = 0;

        let mut plain = Vec::new();
        if full {
            // Uninterrupted.
            jobs.add(&*rec, clips.clone());
            let t = Instant::now();
            start(&dirs[0]);
            ends += 1;
            assert_eq!(rec.wait_end(ends).1, JobEnd::Done);
            println!("uninterrupted: {:.1} s, {} files", t.elapsed().as_secs_f64(), files(&dirs[0]).len());

            // Paused after the second file's second model run, resumed 2 s later.
            let ids: Vec<ItemId> = jobs.snapshot().items.iter().map(|it| it.id).collect();
            ids.iter().for_each(|&id| jobs.retry(&*rec, id).unwrap());
            start(&dirs[1]);
            drop(rec.wait("the second file's second run", |l| l.separating.iter().any(|&(_, f, d)| f == ids[1] && d >= 2)));
            jobs.set_paused(&*rec, true);
            let paused_at = Instant::now();
            std::thread::sleep(Duration::from_secs(2));
            let parked = rec.log.lock().unwrap().separating.iter().filter(|(t, ..)| *t > paused_at + Duration::from_millis(500)).count();
            assert_eq!(parked, 0, "model runs went on while paused");
            jobs.set_paused(&*rec, false);
            ends += 1;
            assert_eq!(rec.wait_end(ends).1, JobEnd::Done);
            plain = files(&dirs[0]);
            let paused = files(&dirs[1]);
            assert_eq!(plain.iter().map(|p| p.file_name()).collect::<Vec<_>>(), paused.iter().map(|p| p.file_name()).collect::<Vec<_>>());
            for (a, b) in plain.iter().zip(&paused) {
                assert!(std::fs::read(a).unwrap() == std::fs::read(b).unwrap(), "{} differs after pause/resume", b.display());
            }
            println!("pause/resume: {} outputs byte-identical to the uninterrupted run", paused.len());
            jobs.remove(&*rec, &ids);
        }

        // Cancel the first clip halfway through its third model run.
        jobs.add(&*rec, vec![clips[0].clone()]);
        let id = jobs.snapshot().items[0].id;
        start(&dirs[2]);
        let runs: Vec<Instant> = rec
            .wait("two model runs", |l| l.separating.iter().any(|&(_, f, d)| f == id && d >= 2))
            .separating
            .iter()
            .filter(|&&(_, f, d)| f == id && d >= 1)
            .map(|s| s.0)
            .collect();
        let run_time = runs[1] - runs[0];
        std::thread::sleep((runs[1] + run_time / 2).saturating_duration_since(Instant::now()));
        let peak_before = vram_usage();
        let requested = Instant::now();
        jobs.cancel_item(&*rec, id).unwrap();
        let cancelled_at = rec
            .wait("the cancelled item", |l| {
                l.snapshots
                    .iter()
                    .any(|(t, s)| *t >= requested && s.items.iter().any(|it| it.id == id && matches!(it.state, ItemState::Cancelled)))
            })
            .snapshots
            .iter()
            .find(|(t, s)| *t >= requested && s.items.iter().any(|it| it.id == id && matches!(it.state, ItemState::Cancelled)))
            .unwrap()
            .0;
        ends += 1;
        assert_eq!(rec.wait_end(ends).1, JobEnd::Done);
        // A run that ran to its end still reports its progress before the queue stops.
        let completed = rec.log.lock().unwrap().separating.iter().filter(|&&(t, f, _)| f == id && t >= requested).count();
        let after = vram_usage();
        assert!(files(&dirs[2]).is_empty(), "the cancelled item wrote {:?}", files(&dirs[2]));
        println!(
            "cancel: {:.1} ms from the request to the cancelled state (one model run takes {:.0} ms; runs that completed after the request: {completed}); VRAM before the cancel {:.0} MB, after {:.0} MB, idle baseline {:.0} MB",
            (cancelled_at - requested).as_secs_f64() * 1000.0,
            run_time.as_secs_f64() * 1000.0,
            peak_before as f64 / MB,
            after as f64 / MB,
            baseline as f64 / MB
        );
        if !full {
            return;
        }

        // Retry it with the model the stopped run used.
        jobs.retry(&*rec, id).unwrap();
        start(&dirs[3]);
        ends += 1;
        assert_eq!(rec.wait_end(ends).1, JobEnd::Done);
        let retried = files(&dirs[3]);
        let reference: Vec<_> = plain.iter().filter(|p| retried.iter().any(|r| r.file_name() == p.file_name())).collect();
        assert!(!retried.is_empty() && reference.len() == retried.len());
        for (a, b) in reference.iter().zip(&retried) {
            assert!(std::fs::read(a).unwrap() == std::fs::read(b).unwrap(), "{} differs after a cancel", b.display());
        }
        jobs.unload().unwrap();
        println!("retry after cancel: {} outputs byte-identical; VRAM after unload {:.0} MB", retried.len(), vram_usage() as f64 / MB);
    }
}
