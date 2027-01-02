//! Separation jobs: decode → recipe → stems → encode, shared by the CLI and
//! the app. A [`Job`] runs a [`Recipe`] (one model or an ensemble) with its
//! [`Chain`] (secondary models, vocal splitter, deverb, denoise model) on
//! every input, the way UVR's `separate.py` and `UVR.py` do.
//!
//! A [`Separator`] holds one model at a time: a recipe that needs several
//! loads them one after the other (the previous one is dropped first), so a
//! job never holds more than one model's memory. The last model stays loaded
//! for the next file. One memory guard ([`yojin::guard::MemoryGuard`]) covers
//! the whole job; every model run goes through it. [`Separator::run_queue`]
//! takes its inputs from a [`Feed`] and encodes one file while the models
//! work on the next.

use std::{
    borrow::Cow,
    fmt,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
        mpsc::sync_channel,
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use yojin::{
    guard::{MemoryGuard, Stopper},
    runtime::{Backend, Runtime, SessionConfig},
};

use crate::{
    apollo::{self, ApolloModel},
    audio::{self, MODEL_RATE, Stereo},
    catalog,
    encode::{self, OutputFormat},
    ensemble::{self, average_dual_sources},
    hub::{self, Fetcher},
    mdx::{self, MdxModel, MdxParams},
    mdxc::{self, MdxcModel},
    recipe::{
        self, ALL_STEMS, BACKING, BACKING_LABEL, Chain, Ensemble, EnsembleStems, INSTRUMENTAL, LEAD, LEAD_LABEL, ModelOptions, Recipe,
        StemClass, VOCALS,
    },
    sam_audio::{self, SamAudioModel, SamStem},
    uvr,
    vr::{self, VrModel},
};

/// Where [`Separator::run_queue`] takes its inputs from, and who pauses it.
/// A cancel stops the queue's [`Stopper`]: the in-flight model run ends at its
/// next node and the queue fails with [`yojin::guard::Stopped`] (inside a
/// [`FileError`] for the file it stopped).
pub trait Feed: Sync {
    /// The next input and the number its events carry; `None` ends the queue.
    /// Called on the model thread before each file; it may block (a pause).
    /// `stop` stops this queue; keep a clone to cancel it from another thread.
    fn next(&self, stop: &Stopper) -> Option<(usize, PathBuf)>;

    /// Called after every model run and between a file's stages, on the model
    /// thread; it may block (a pause keeps the model and the file's progress).
    /// The queue then stops if its [`Stopper`] was stopped.
    fn pause_point(&self) {}
}

/// A fixed list of inputs, numbered by position; never pauses or stops.
pub struct Inputs<'a> {
    list: &'a [PathBuf],
    next: AtomicUsize,
}

impl<'a> Inputs<'a> {
    pub fn new(list: &'a [PathBuf]) -> Self {
        Self { list, next: AtomicUsize::new(0) }
    }
}

impl Feed for Inputs<'_> {
    fn next(&self, _stop: &Stopper) -> Option<(usize, PathBuf)> {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        self.list.get(i).map(|p| (i, p.clone()))
    }
}

/// Context of a file's error from [`Separator::run_queue`]: which file (the
/// [`Feed`]'s number) failed or was cancelled. Displays the input's path.
#[derive(Debug)]
pub struct FileError {
    pub file: usize,
    pub path: PathBuf,
}

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.path.display())
    }
}

/// UVR's "Primary Stem Only" / "Secondary Stem Only".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StemChoice {
    Both,
    Primary,
    Secondary,
}

/// A separation job: what to run ([`Recipe`] + [`Chain`]), with which model
/// settings, into which files, on which device. The inputs come from the
/// [`Feed`] given to [`Separator::run_queue`].
#[derive(Debug, Clone)]
pub struct Job {
    pub recipe: Recipe,
    pub chain: Chain,
    pub options: ModelOptions,
    pub stems: StemChoice,
    pub format: OutputFormat,
    /// Scale a stem down to full scale when it peaks above it (UVR "Normalize Output").
    pub normalize: bool,
    /// `None`: next to each input.
    pub out_dir: Option<PathBuf>,
    pub session: SessionConfig,
    /// VRAM the job may use, bytes; `None` = the OS budget. GPU backends only.
    pub vram_cap: Option<u64>,
}

impl Job {
    pub fn validate(&self) -> Result<()> {
        self.format.validate()?;
        self.options.validate()?;
        let models = self.recipe.models();
        ensure!(!models.is_empty(), "the recipe has no model");
        if let Recipe::Ensemble(e) = &self.recipe {
            ensure!(e.models.len() >= 2, "an ensemble needs at least two models, got {}", e.models.len());
            e.algorithms()?;
            if e.stems == EnsembleStems::All {
                ensure!(self.stems == StemChoice::Both, "primary/secondary-only output applies to stem-pair ensembles");
            }
        }
        if models.iter().any(|m| model_kind(m) == Kind::Apollo) {
            ensure!(
                matches!(self.recipe, Recipe::Single { .. }) && self.chain.is_empty(),
                "Apollo restores audio on its own; it cannot be part of an ensemble or a chain"
            );
        }
        if models.iter().any(|m| model_kind(m) == Kind::SamAudio) {
            ensure!(
                matches!(self.recipe, Recipe::Single { .. }) && self.chain.is_empty(),
                "SAM-Audio separates on its own; it cannot be part of an ensemble or a chain"
            );
            ensure!(
                self.stems == StemChoice::Both || self.options.mdxc_stem.is_some(),
                "primary/secondary-only output of SAM-Audio needs a stem (one of its prompts)"
            );
        }
        for m in StemClass::ALL.iter().flat_map(|&c| [self.chain.secondary.mdx.get(c), self.chain.secondary.vr.get(c)]).flatten() {
            ensure!(m.scale.is_finite(), "secondary model scale must be a number, got {}", m.scale);
        }
        Ok(())
    }

    fn out_dir(&self, input: &Path) -> PathBuf {
        match &self.out_dir {
            Some(d) => d.clone(),
            None => input.parent().map(Path::to_owned).unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum Event {
    LoadingModel {
        model: PathBuf,
    },
    Decoding {
        input: PathBuf,
    },
    /// A model starts its work on `input` in the recipe.
    Step {
        input: PathBuf,
        model: PathBuf,
        role: StepRole,
    },
    /// `done` of `total` model runs of the current step.
    Separating {
        input: PathBuf,
        done: usize,
        total: usize,
    },
    Writing {
        path: PathBuf,
    },
    /// `done` of `total` bytes of the graphs `model` runs on this backend, fetched from the hub
    /// before its load (they were not in the models dir).
    Downloading {
        model: PathBuf,
        done: u64,
        total: u64,
    },
    /// After a model load and after every model run: `usage` is the peak
    /// since the previous event (sampled every 2 ms), `limit` what the job may use.
    Vram {
        usage: u64,
        budget: u64,
        limit: u64,
    },
    /// How a model runs within its memory budget (after loading it): the
    /// memory bound, the model runs per chunk its slices take, and for
    /// batched models (MDX-Net, VR) the batch it runs: the asked one, or the
    /// largest smaller one whose bound fits.
    Planned {
        estimate: u64,
        budget: u64,
        runs_per_chunk: usize,
        batch: Option<usize>,
    },
}

/// What a model does in the recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum StepRole {
    /// The recipe's model (or an ensemble's member).
    Main,
    /// A secondary model blended into a main model's stems.
    Secondary,
    /// The vocal splitter on the main model's vocals.
    VocalSplit,
    /// `UVR-DeNoise-Lite` on a stem ("Denoise Model").
    Denoise,
    /// `UVR-DeEcho-DeReverb` on a vocal stem.
    Deverb,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StemFile {
    pub stem: String,
    pub path: PathBuf,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FileResult {
    pub input: PathBuf,
    pub stems: Vec<StemFile>,
    pub audio_seconds: f64,
    /// Wall time for this file, model loads excluded.
    pub seconds: f64,
    pub timings: Timings,
}

/// Progress of [`Separator::run_queue`]; `file` is the [`Feed`]'s number.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "camelCase")]
pub enum QueueEvent {
    /// The recipe starts on `file`.
    File {
        file: usize,
    },
    Engine {
        file: usize,
        event: Event,
    },
    FileDone {
        file: usize,
        result: FileResult,
    },
}

/// A file's outputs, separated (and normalized when asked) and waiting to be encoded.
pub struct Separated {
    input: PathBuf,
    /// The input's file stem every output name starts with.
    base: String,
    outputs: Vec<(StemFile, Stereo)>,
    /// Write only the left channel: Apollo restores a mono input to a mono file (UVR runs it as one channel;
    /// the duplicated channels Sabitori runs are independent rows of the network, so both equal that channel).
    mono: bool,
    /// Sample rate of every output: the models' ([`ModelInfo::rate`]).
    rate: u32,
    audio_seconds: f64,
    timings: Timings,
    started: Instant,
}

impl Separated {
    /// Encodes every output concurrently (MP3 and FLAC are CPU-bound). Existing files are never
    /// replaced ([`keep_existing`]).
    pub fn write(mut self, format: OutputFormat, events: &mut dyn FnMut(Event)) -> Result<FileResult> {
        let stage = Instant::now();
        let _write = profile::span("write");
        keep_existing(&mut self.outputs, &self.base);
        for (f, _) in &self.outputs {
            if let Some(dir) = f.path.parent() {
                std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            }
            events(Event::Writing { path: f.path.clone() });
        }
        let (mono, rate) = (self.mono, self.rate);
        let files: Vec<StemFile> = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .outputs
                .into_iter()
                .map(|(f, audio)| {
                    s.spawn(move || {
                        if mono {
                            encode::write_mono(&f.path, &audio.l, rate, format).map(|()| f)
                        } else {
                            encode::write(&f.path, &audio, rate, format).map(|()| f)
                        }
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().expect("encoder thread panicked")).collect::<Result<_>>()
        })?;
        let mut timings = self.timings;
        timings.write = stage.elapsed().as_secs_f64();
        Ok(FileResult {
            input: self.input,
            stems: files,
            audio_seconds: self.audio_seconds,
            seconds: self.started.elapsed().as_secs_f64(),
            timings,
        })
    }
}

/// Wall time per stage, seconds.
#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Timings {
    pub decode: f64,
    /// Every model step (inference and its DSP).
    pub separate: f64,
    /// Stem derivation, secondary blending, ensembling.
    pub secondary: f64,
    pub write: f64,
    /// Of `separate`: time inside the models.
    pub inference: f64,
}

/// Opt-in profile of where a job's time goes (`SABITORI_PROFILE=1`): named
/// spans add their wall time, count and bytes moved into one process-wide
/// table, which [`Separator::run_queue`] prints to stderr at its end. Spans on
/// concurrent threads (MDX-Net's STFT and overlap-add) add their own busy
/// time. Unset, a span costs one cached flag check.
pub mod profile {
    use std::{
        collections::BTreeMap,
        sync::{LazyLock, Mutex},
        time::{Duration, Instant},
    };

    #[derive(Default)]
    struct Entry {
        time: Duration,
        count: u64,
        bytes: u64,
    }

    static TABLE: Mutex<BTreeMap<&'static str, Entry>> = Mutex::new(BTreeMap::new());
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("SABITORI_PROFILE").is_some_and(|v| v == "1"));

    /// Whether `SABITORI_PROFILE=1` is set (read once).
    pub fn enabled() -> bool {
        *ON
    }

    /// Times `key` until it drops ([`span`]).
    #[must_use]
    pub struct Span(Option<(&'static str, Instant, u64)>);

    impl Span {
        /// Adds `n` bytes moved (a session run's inputs plus outputs).
        pub fn bytes(&mut self, n: usize) {
            if let Some((_, _, b)) = &mut self.0 {
                *b += n as u64;
            }
        }
    }

    impl Drop for Span {
        fn drop(&mut self) {
            if let Some((key, started, bytes)) = self.0.take() {
                let mut table = TABLE.lock().unwrap_or_else(|e| e.into_inner());
                let e = table.entry(key).or_default();
                e.time += started.elapsed();
                e.count += 1;
                e.bytes += bytes;
            }
        }
    }

    /// Starts timing `key` (a no-op unless [`enabled`]).
    pub fn span(key: &'static str) -> Span {
        Span(enabled().then(|| (key, Instant::now(), 0)))
    }

    /// Prints the table to stderr and clears it.
    pub fn report() {
        if !enabled() {
            return;
        }
        let table = std::mem::take(&mut *TABLE.lock().unwrap_or_else(|e| e.into_inner()));
        eprintln!("profile: {:<16} {:>9} {:>7} {:>10}", "span", "seconds", "count", "MB");
        for (key, e) in table {
            eprintln!("profile: {key:<16} {:>9.3} {:>7} {:>10.1}", e.time.as_secs_f64(), e.count, e.bytes as f64 / 1e6);
        }
    }
}

#[derive(PartialEq)]
struct ModelKey {
    path: PathBuf,
    backend: Backend,
    adapter: u32,
    cpu_threads: usize,
    dml_graph_fusion: bool,
    webgpu_vulkan: bool,
    batch: usize,
}

enum Loaded {
    Mdx(Box<MdxModel>),
    Mdxc(Box<MdxcModel>),
    Vr(Box<VrModel>),
    Apollo(Box<ApolloModel>),
    SamAudio(Box<SamAudioModel>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Mdx,
    Mdxc,
    Vr,
    Apollo,
    SamAudio,
}

/// The family of the export in `dir`, from its manifest's `family` / `modelType` (an unreadable
/// manifest counts as MDX-C, whose reader then reports it).
fn model_kind(dir: &Path) -> Kind {
    let manifest = std::fs::read_to_string(dir.join(mdxc::MANIFEST)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    let field = |k: &str| manifest.as_ref().and_then(|v| v.get(k)).and_then(serde_json::Value::as_str);
    match (field("family"), field("modelType")) {
        (Some(mdx::FAMILY), _) => Kind::Mdx,
        (Some("vr"), _) => Kind::Vr,
        (Some(sam_audio::FAMILY), _) => Kind::SamAudio,
        (_, Some(apollo::MODEL_TYPE)) => Kind::Apollo,
        _ => Kind::Mdxc,
    }
}

/// [`ModelKey::batch`] of a SAM-Audio model: its plan's inputs (chunk length, channels).
fn sam_key(o: &sam_audio::SamOptions) -> usize {
    (o.chunk_seconds * 1000.0).round() as usize * 2 + usize::from(o.mono)
}

pub struct Separator {
    rt: Arc<Runtime>,
    model: Option<(ModelKey, Loaded)>,
    /// Fetches graphs a model's plan runs that are not in the models dir; `None`: such a model
    /// fails to load.
    fetcher: Option<Arc<Fetcher>>,
}

/// [`Event::Downloading`] at most this often (and always the last one).
const DOWNLOAD_EVENT_EVERY: std::time::Duration = std::time::Duration::from_millis(100);

impl Separator {
    pub fn new(rt: Arc<Runtime>) -> Self {
        Self { rt, model: None, fetcher: None }
    }

    /// Lets loads fetch the graphs a model's plan runs from the hub when they are missing
    /// ([`Fetcher`]): exports installed by their manifest alone, or for another backend.
    pub fn with_fetcher(mut self, fetcher: Arc<Fetcher>) -> Self {
        self.fetcher = Some(fetcher);
        self
    }

    /// Drops the loaded model and its device memory.
    pub fn unload(&mut self) {
        self.model = None;
    }

    /// Runs `job` on every input `feed` hands out, in order, under one memory
    /// guard. The models work on file N+1 while a writer thread encodes file
    /// N; at most one separated file waits for the writer, which bounds
    /// memory. Stops at the first error, wrapped in a [`FileError`]: a cancel
    /// (the guard's [`Stopper`]) fails with [`yojin::guard::Stopped`], and the
    /// stopped file writes nothing. Files already separated are still written.
    /// A memory-guard trip also drops the model; a cancel keeps it loaded. A
    /// kept model that puts memory past the new job's limit is dropped first.
    pub fn run_queue(&mut self, job: &Job, feed: &dyn Feed, events: &(dyn Fn(QueueEvent) + Sync)) -> Result<()> {
        job.validate()?;
        let memory = match JobMemory::new(&job.session, job.vram_cap) {
            // The model kept from an earlier job (loaded under a higher limit) can be what puts memory past this
            // job's limit: drop it and start once more.
            Err(e) if self.model.is_some() && e.is::<yojin::guard::Tripped>() => {
                self.model = None;
                JobMemory::new(&job.session, job.vram_cap)?
            }
            r => r?,
        };
        let stopper = memory.guard.stopper();
        let job_span = profile::span("job");
        let outcome = std::thread::scope(|s| {
            let (tx, rx) = sync_channel::<(usize, Separated)>(1);
            let writer = s.spawn(move || -> Result<()> {
                for (file, separated) in rx {
                    let path = separated.input.clone();
                    let result = separated
                        .write(job.format, &mut |event| events(QueueEvent::Engine { file, event }))
                        .context(FileError { file, path })?;
                    events(QueueEvent::FileDone { file, result });
                }
                Ok(())
            });
            let mut outcome = Ok(());
            while let Some((file, input)) = feed.next(&stopper) {
                events(QueueEvent::File { file });
                let mut emit = |event| events(QueueEvent::Engine { file, event });
                let mut run = FileRun::new(job, &input, &memory, &mut emit, feed);
                match self.separate(&mut run) {
                    Ok(separated) => {
                        // The writer stopped: its error is reported below.
                        if tx.send((file, separated)).is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        outcome = Err(memory.guard.explain(e).context(FileError { file, path: input }));
                        break;
                    }
                }
            }
            drop(tx);
            let written = writer.join().expect("writer thread panicked");
            outcome.and(written)
        });
        drop(job_span);
        profile::report();
        // A memory trip: free the model's GPU and host memory at once. A GPU fault: its device is gone.
        if memory.guard.check().is_err_and(|e| e.is::<yojin::guard::Tripped>())
            || outcome.as_ref().is_err_and(crate::gpu_safety::is_gpu_fault)
        {
            self.model = None;
        }
        outcome
    }

    /// Decodes `run.input` and runs the recipe; the outputs wait in memory for [`Separated::write`].
    fn separate(&mut self, run: &mut FileRun) -> Result<Separated> {
        let started = Instant::now();
        let job = run.job;
        let input = run.input.to_owned();
        (run.events)(Event::Decoding { input: input.clone() });
        let decode = profile::span("decode");
        let decoded = audio::decode(&input)?;
        let mono = decoded.channels.len() == 1;
        let (native, rate) = audio::to_stereo(decoded)?;
        let audio_seconds = native.len() as f64 / rate as f64;
        let model_rate = recipe_rate(&job.recipe)?;
        let (mix, native) = if rate == model_rate {
            (native, Native::SameAsMix)
        } else {
            (audio::resample(&native, rate, model_rate)?, Native::Resampled(native, rate))
        };
        let src = Source { mix, rate: model_rate, native };
        drop(decode);
        run.timings.decode = started.elapsed().as_secs_f64();
        run.checkpoint()?;
        match &job.recipe {
            Recipe::Single { model } => self.single(run, model, &src)?,
            Recipe::Ensemble(e) => self.ensemble(run, e, &src)?,
        }
        run.checkpoint()?;
        let restoring = matches!(job.recipe, Recipe::Single { ref model } if model_kind(model) == Kind::Apollo);
        Ok(Separated {
            input,
            base: run.base.clone(),
            outputs: std::mem::take(&mut run.outputs),
            mono: restoring && mono,
            rate: model_rate,
            audio_seconds,
            timings: std::mem::take(&mut run.timings),
            started,
        })
    }

    /// One main model outside an ensemble (`SeperateMDX/MDXC/VR.seperate` with
    /// `write_audio`, then `process_vocal_split_chain`).
    fn single(&mut self, run: &mut FileRun, model: &Path, src: &Source) -> Result<()> {
        let job = run.job;
        let mut info = ModelInfo::read(model)?;
        // ModelData.primary_stem of a multi-stem MDX-C model is UVR's stem selection
        if let (Some(stem), Some((instruments, None))) = (&job.options.mdxc_stem, &info.mdxc)
            && instruments.len() > 2
        {
            ensure!(instruments.contains(stem), "{} has no {stem} stem (it has {})", info.basename, instruments.join(", "));
            info.primary = stem.clone();
        }
        if info.kind == Kind::Apollo {
            let restored = match self.run_model(run, model, StepRole::Main, src, StemChoice::Both)? {
                Raw::Apollo(a) => a,
                _ => unreachable!("Apollo model"),
            };
            let path = run.out_dir.join(apollo::output_name(&run.base, job.format.extension()));
            run.save(apollo::STEM, path, restored);
            return Ok(());
        }
        if info.kind == Kind::SamAudio {
            let stems = match self.run_model(run, model, StepRole::Main, src, StemChoice::Both)? {
                Raw::SamAudio(s) => s,
                _ => unreachable!("SAM-Audio model"),
            };
            // A selected prompt: its stem and the mix without it, as a two-stem model's pair.
            // Every prompt: each stem.
            let pair = job.options.mdxc_stem.is_some();
            for SamStem { stem, target, residual_stem, residual } in stems {
                let mut outs = Vec::with_capacity(2);
                if !pair || job.stems != StemChoice::Secondary {
                    outs.push((stem, target));
                }
                if pair && job.stems != StemChoice::Primary {
                    outs.push((residual_stem, residual));
                }
                for (name, mut audio) in outs {
                    let path = run.stem_path(&format!("{}_({})", run.base, name));
                    self.save_with_message(run, &name, path, &mut audio)?;
                }
            }
            return Ok(());
        }
        // The vocal splitter's selections (UVR.py check_only_selection_stem, SeperateAttributes.__init__).
        let split = job.chain.vocal_split.as_ref().map(|v| ModelInfo::read(&v.model).map(|i| (v, i))).transpose()?;
        let only = match job.stems {
            StemChoice::Both => None,
            StemChoice::Primary => Some(info.primary.clone()),
            StemChoice::Secondary => Some(uvr::secondary_stem(&info.primary)),
        };
        let inst_only = split.as_ref().is_some_and(|(v, _)| v.save_inst) && only.as_deref() == Some(INSTRUMENTAL);
        let save_vocal_only = only.as_deref() == Some(VOCALS);
        let sec_bv_rebalance = match &split {
            Some((_, si)) => si.flags.bv_rebalance > 0.0,
            None => false,
        };
        let (primary_only, secondary_only) = if inst_only || sec_bv_rebalance {
            (false, false)
        } else {
            (job.stems == StemChoice::Primary, job.stems == StemChoice::Secondary)
        };

        let outs = self.main_stems(run, &info, src, Role::Main { primary_only, secondary_only })?;
        // write_audio of a main model: every stem saved under its own name
        let mut sources: Vec<(String, Stereo)> = Vec::with_capacity(if split.is_some() { outs.len() } else { 0 });
        for out in outs {
            let no_vocal_save = inst_only && [VOCALS, BACKING, LEAD].contains(&out.name.as_str());
            let do_not_save_inst = save_vocal_only && sec_bv_rebalance && out.name == INSTRUMENTAL;
            let mut audio = out.audio;
            if !no_vocal_save && !do_not_save_inst {
                let path = run.stem_path(&format!("{}_({})", run.base, out.name));
                if split.is_some() {
                    self.save_with_message(run, &out.name, path, &mut audio)?;
                    sources.push((out.name, audio));
                } else {
                    self.deverb_and_normalize(run, &out.name, &path, &mut audio)?;
                    run.outputs.push((StemFile { stem: out.name, path }, audio));
                }
            } else if split.is_some() {
                sources.push((out.name, audio));
            }
        }

        // process_vocal_split_chain
        let Some((vs, split_info)) = split else { return Ok(()) };
        let get = |name: &str| sources.iter().find(|(n, _)| n == name).map(|(_, a)| a);
        let Some(vocals) = get(VOCALS) else { return Ok(()) };
        let main_flags = info.flags;
        if main_flags.is_karaoke || main_flags.is_bv_model {
            return Ok(());
        }
        let inst = get(INSTRUMENTAL);
        self.vocal_split(run, vs, &split_info, vocals, src.rate, inst, inst_only, save_vocal_only)
    }

    /// `process_chain_model` and the splitter's `write_audio`: the vocals
    /// (rebalanced with the instrumental for backing-vocal models that ask for
    /// it, `reduce_mix_bv`) split into lead and backing vocals.
    #[allow(clippy::too_many_arguments)]
    fn vocal_split(
        &mut self,
        run: &mut FileRun,
        vs: &recipe::VocalSplit,
        info: &ModelInfo,
        vocals: &Stereo,
        src_rate: u32,
        inst: Option<&Stereo>,
        inst_only: bool,
        save_vocal_only: bool,
    ) -> Result<()> {
        let flags = info.flags;
        let rate = flags.bv_rebalance;
        let vocal_source = if rate > 0.0 {
            let inst =
                inst.context("the backing-vocal splitter rebalances with the instrumental, which the main model does not produce")?;
            reduce_mix_bv(inst, vocals, rate)
        } else {
            vocals.clone()
        };
        // ModelData(is_vocal_split_model=True): the splitter's stems renamed
        let native_vocals = info.primary == VOCALS;
        let primary = match (flags.is_bv_model, native_vocals) {
            (true, true) | (false, false) => BACKING,
            (true, false) | (false, true) => LEAD,
        };
        let secondary = if primary == LEAD { BACKING } else { LEAD };
        let src = Source { mix: vocal_source, rate: src_rate, native: Native::InMemoryStem };
        let outs = self.model_stems(run, info, &src, Role::Split { primary, secondary }, StepRole::VocalSplit)?;
        let save_inst = vs.save_inst && inst.is_some();
        let rebalanced = rate > 0.0;
        for out in outs {
            let stem = out.name.as_str();
            if rebalanced && stem == LEAD {
                continue; // is_bv_model_lead: not saved
            }
            let mut audio = out.audio;
            // is_bv_rebalance_lead: the lead is the backing stem minus the master vocals
            let mut lead = (rebalanced && stem == BACKING).then(|| subtract(audio.clone(), &match_len(vocals, audio.len())));
            if !inst_only {
                self.save_split_vocal(run, stem, &mut audio)?;
                if let Some(lead) = &mut lead {
                    self.save_split_vocal(run, LEAD, lead)?;
                }
            }
            if save_inst && !save_vocal_only {
                let inst = inst.expect("save_inst needs the instrumental");
                self.save_split_instrumental(run, stem, inst, &audio)?;
                if let Some(lead) = lead {
                    self.save_split_instrumental(run, LEAD, inst, &negate(lead))?;
                }
            }
        }
        Ok(())
    }

    /// `save_voc_split_vocal`: `<base>_(Vocals_<stem>)` under the stem's label.
    fn save_split_vocal(&mut self, run: &mut FileRun, stem: &str, audio: &mut Stereo) -> Result<()> {
        let label = if stem == LEAD { LEAD_LABEL } else { BACKING_LABEL };
        let path = run.stem_path(&format!("{}_({VOCALS}_{stem})", run.base));
        self.save_with_message(run, label, path, audio)
    }

    /// `save_voc_split_instrumental`: the instrumental plus a split stem (`combine_arrarys`).
    fn save_split_instrumental(&mut self, run: &mut FileRun, stem: &str, inst: &Stereo, audio: &Stereo) -> Result<()> {
        let (label, tag) = if stem == LEAD {
            ("Instrumental (With Lead Vocals)", "with_lead_vocals")
        } else {
            ("Instrumental (With Backing Vocals)", "with_backing_vocals")
        };
        let mut sum = combine_arrays(&[inst, audio]);
        let path = run.stem_path(&format!("{}_({INSTRUMENTAL}_{tag})", run.base));
        self.save_with_message(run, label, path, &mut sum)
    }

    fn deverb_and_normalize(&mut self, run: &mut FileRun, label: &str, path: &Path, audio: &mut Stereo) -> Result<()> {
        if let Some(d) = run.job.chain.deverb.as_ref().filter(|d| d.stems.matches(label)) {
            let (deverbed, reverb) = self.denoise(run, &d.model, audio, true)?;
            let reverb = reverb.expect("the deverber returns the reverb");
            let stem_path = path.with_extension("");
            let tagged = |tag: &str| {
                let mut p = stem_path.clone().into_os_string();
                p.push(format!("_{tag}.{}", run.job.format.extension()));
                PathBuf::from(p)
            };
            let (dp, rp) = (tagged("deverbed"), tagged("reverb_only"));
            run.save(&format!("{label} (Deverbed)"), dp, deverbed);
            run.save(&format!("{label} (Reverb Only)"), rp, reverb);
        }
        ensemble::normalize(audio, run.job.normalize);
        Ok(())
    }

    /// `save_with_message`: the deverbed and reverb stems first (when the
    /// stem's label is chosen), then the stem, each normalized when asked
    /// (UVR's `normalize` scales the array in place, so the caller's copy is
    /// the normalized one too).
    fn save_with_message(&mut self, run: &mut FileRun, label: &str, path: PathBuf, audio: &mut Stereo) -> Result<()> {
        self.deverb_and_normalize(run, label, &path, audio)?;
        run.outputs.push((StemFile { stem: label.to_owned(), path }, audio.clone()));
        Ok(())
    }

    /// UVR's ensemble mode for one input: every model's stems (as UVR writes
    /// them: normalized when asked, then through the output's WAV depth),
    /// then `Ensembler.ensemble_outputs` per stem.
    fn ensemble(&mut self, run: &mut FileRun, e: &Ensemble, src: &Source) -> Result<()> {
        let job = run.job;
        let (alg_primary, alg_secondary) = e.algorithms()?;
        let mut members: Vec<(String, Vec<Out>)> = Vec::with_capacity(e.models.len());
        for model in &e.models {
            let info = ModelInfo::read(model)?;
            let role = match &e.stems {
                EnsembleStems::Pair { primary, secondary } => Role::Pair { primary, secondary },
                EnsembleStems::All => Role::Main { primary_only: false, secondary_only: false },
            };
            let mut outs = self.main_stems(run, &info, src, role)?;
            let stage = Instant::now();
            if let EnsembleStems::Pair { primary, secondary } = &e.stems {
                outs.retain(|o| {
                    !(job.stems == StemChoice::Secondary && o.name == *primary || job.stems == StemChoice::Primary && o.name == *secondary)
                });
            }
            for o in &mut outs {
                ensemble::normalize(&mut o.audio, job.normalize);
                encode::quantize(&mut o.audio, job.format);
            }
            run.timings.secondary += stage.elapsed().as_secs_f64();
            members.push((info.basename, outs));
            run.checkpoint()?;
        }

        let stage = Instant::now();
        let tags: Vec<(String, ensemble::Algorithm)> = match &e.stems {
            EnsembleStems::Pair { primary, secondary } => {
                let mut t = Vec::new();
                if job.stems != StemChoice::Secondary {
                    t.push((primary.clone(), alg_primary));
                }
                if job.stems != StemChoice::Primary {
                    t.push((secondary.clone(), alg_secondary));
                }
                t
            }
            EnsembleStems::All => {
                let mut names: Vec<String> = Vec::new();
                for o in members.iter().flat_map(|(_, outs)| outs) {
                    if !names.contains(&o.name) {
                        names.push(o.name.clone());
                    }
                }
                names.into_iter().map(|n| (n, alg_primary)).collect()
            }
        };
        let ext = job.format.extension();
        for (tag, algorithm) in tags {
            // get_files_to_ensemble: os.listdir order of `<base>_<model>_(<stem>).wav` (NTFS: case-folded ordinal)
            let mut inputs: Vec<(String, &Stereo)> = members
                .iter()
                .flat_map(|(model, outs)| outs.iter().filter(|o| o.name == tag).map(move |o| (format!("{model}_({})", o.name), &o.audio)))
                .collect();
            if inputs.len() < 2 {
                continue;
            }
            inputs.sort_by_cached_key(|(name, _)| name.to_uppercase());
            let refs: Vec<&Stereo> = inputs.iter().map(|(_, a)| *a).collect();
            let mut out = ensemble::ensemble(&refs, algorithm, e.wave)?;
            ensemble::normalize(&mut out, job.normalize);
            let path = run.out_dir.join(format!("{}_({tag}).{ext}", run.base));
            run.save(&tag, path, out);
        }
        if e.save_all {
            let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let dir = run.out_dir.join(format!("Ensembled_Outputs_{stamp}"));
            for (model, outs) in members {
                for o in outs {
                    let path = dir.join(format!("{}_{model}_({}).{ext}", run.base, o.name));
                    run.save(&format!("{} ({model})", o.name), path, o.audio);
                }
            }
        }
        run.timings.secondary += stage.elapsed().as_secs_f64();
        Ok(())
    }

    /// A main model's stems with its secondary model blended in (`process_secondary_model`, `final_process`).
    fn main_stems(&mut self, run: &mut FileRun, info: &ModelInfo, src: &Source, role: Role) -> Result<Vec<Out>> {
        let mut outs = self.model_stems(run, info, src, role, StepRole::Main)?;
        let table = if info.kind == Kind::Vr { &run.job.chain.secondary.vr } else { &run.job.chain.secondary.mdx };
        let Some(sm) = StemClass::of(&info.primary).and_then(|c| table.get(c)) else { return Ok(outs) };
        let sinfo = ModelInfo::read(&sm.model)?;
        if sinfo.basename == info.basename {
            return Ok(outs);
        }
        let main_primary = outs.iter().find(|o| o.role == StemRole::Primary).map_or_else(|| info.primary.clone(), |o| o.name.clone());
        let main_secondary = uvr::secondary_stem(&main_primary);
        let souts = self.model_stems(run, &sinfo, src, Role::Secondary { main_primary: &main_primary }, StepRole::Secondary)?;
        let stage = Instant::now();
        // gather_sources over the secondary model's {primary, secondary} map: `key in name`
        // is a substring test; later keys win
        let (mut sp, mut ss) = (None, None);
        let ordered = souts.iter().filter(|o| o.role == StemRole::Primary).chain(souts.iter().filter(|o| o.role != StemRole::Primary));
        for o in ordered {
            if main_primary.contains(o.name.as_str()) {
                sp = Some(&o.audio);
            }
            if main_secondary.contains(o.name.as_str()) {
                ss = Some(&o.audio);
            }
        }
        for o in &mut outs {
            let blend = match o.role {
                StemRole::Primary => sp,
                StemRole::Secondary => ss,
                StemRole::Other => None,
            };
            if let Some(s) = blend {
                o.audio = average_dual_sources(&o.audio, s, sm.scale);
            }
        }
        run.timings.secondary += stage.elapsed().as_secs_f64();
        Ok(outs)
    }

    /// One model's stems for `role` (UVR's `seperate` before `final_process`),
    /// with the denoise model applied inside the MDX demix as UVR does.
    fn model_stems(&mut self, run: &mut FileRun, info: &ModelInfo, src: &Source, role: Role, step: StepRole) -> Result<Vec<Out>> {
        let vr_stems = match role {
            Role::Main { primary_only: true, secondary_only: false } => StemChoice::Primary,
            Role::Main { primary_only: false, secondary_only: true } => StemChoice::Secondary,
            _ => StemChoice::Both,
        };
        let mut raw = self.run_model(run, &info.path, step, src, vr_stems)?;
        if let Some(denoiser) = &run.job.chain.denoise_model {
            self.denoise_raw(run, denoiser, info, &mut raw, &src.mix)?;
        }
        let stage = Instant::now();
        let outs = stems(info, raw, &src.mix, role, run.job.options.mdx.invert_spec)?;
        run.timings.secondary += stage.elapsed().as_secs_f64();
        Ok(outs)
    }

    /// The "Denoise Model" step of `SeperateMDX.demix` / `SeperateMDXC.demix`.
    fn denoise_raw(&mut self, run: &mut FileRun, denoiser: &Path, info: &ModelInfo, raw: &mut Raw, mix: &Stereo) -> Result<()> {
        match raw {
            Raw::Mdx { source, .. } => {
                // primary_stem_native: "No X" and Instrumental models denoise the rest of the mix
                if info.primary.contains("No ") || info.primary == INSTRUMENTAL {
                    let rest = subtract(mix.clone(), &match_len(source, mix.len()));
                    let (clean, _) = self.denoise(run, denoiser, &rest, false)?;
                    *source = subtract(mix.clone(), &clean);
                } else {
                    *source = self.denoise(run, denoiser, source, false)?.0;
                }
            }
            Raw::Mdxc(MdxcSources::Dict(d)) => {
                let has = |n: &str| d.iter().any(|(k, _)| k == n);
                if has(VOCALS) && has(INSTRUMENTAL) {
                    let v = &d.iter().find(|(k, _)| k == VOCALS).expect("checked").1;
                    let v = match_len(&self.denoise(run, denoiser, v, false)?.0, mix.len());
                    let i = subtract(mix.clone(), &v);
                    for (k, a) in d.iter_mut() {
                        if k == VOCALS {
                            *a = v.clone();
                        } else if k == INSTRUMENTAL {
                            *a = i.clone();
                        }
                    }
                }
            }
            Raw::Mdxc(MdxcSources::Array(a)) if info.mdxc_target() == Some(INSTRUMENTAL) => {
                let v = subtract(mix.clone(), &match_len(a, mix.len()));
                let v = match_len(&self.denoise(run, denoiser, &v, false)?.0, mix.len());
                *a = subtract(mix.clone(), &v);
            }
            Raw::Mdxc(MdxcSources::Array(_)) | Raw::Vr(_) | Raw::Apollo(_) | Raw::SamAudio(_) => {}
        }
        Ok(())
    }

    /// `vr_denoiser` with a window-256 export (`deverber`: `UVR-DeEcho-DeReverb`).
    fn denoise(&mut self, run: &mut FileRun, model: &Path, x: &Stereo, deverber: bool) -> Result<(Stereo, Option<Stereo>)> {
        ensure!(model_kind(model) == Kind::Vr, "{}: the denoise/deverb model must be a converted VR model", model.display());
        let role = if deverber { StepRole::Deverb } else { StepRole::Denoise };
        let stage = Instant::now();
        self.load(run, model, Kind::Vr)?;
        let Some((_, Loaded::Vr(m))) = self.model.as_mut() else { unreachable!("loaded above") };
        (run.events)(Event::Step { input: run.input.to_owned(), model: model.to_owned(), role });
        let total = m.denoise_runs(x.len(), deverber)?;
        let memory = run.memory;
        let out = {
            let mut progress = run.progress(total);
            m.denoise(x, deverber, memory.guard.run_options(), &mut progress)?
        };
        run.timings.inference += m.inference_seconds;
        run.timings.separate += stage.elapsed().as_secs_f64();
        run.checkpoint()?;
        Ok(out)
    }

    /// Loads `path` unless it is the model held now (any other model is dropped first).
    fn load(&mut self, run: &mut FileRun, path: &Path, kind: Kind) -> Result<()> {
        let job = run.job;
        let s = &job.session;
        let key = ModelKey {
            path: path.to_owned(),
            backend: s.backend,
            adapter: s.adapter,
            cpu_threads: s.cpu_threads,
            dml_graph_fusion: s.dml_graph_fusion,
            webgpu_vulkan: s.webgpu_vulkan,
            batch: match kind {
                Kind::Mdx => job.options.mdx.batch,
                Kind::Mdxc | Kind::Apollo => 1,
                Kind::Vr => job.options.vr.batch,
                // The plan depends on the chunk length and the channel count: a new one reloads.
                Kind::SamAudio => sam_key(&job.options.sam),
            },
        };
        if self.model.as_ref().is_some_and(|(k, _)| *k == key) {
            return Ok(());
        }
        self.model = None;
        let memory = run.memory;
        let budget = memory.model_budget()?;
        self.fetch_missing(run, path, s.backend, budget)?;
        let load = profile::span("load");
        (run.events)(Event::LoadingModel { model: path.to_owned() });
        let m = match kind {
            Kind::Mdxc => {
                let m = MdxcModel::load(&self.rt, path, s, &memory.guard, budget)?;
                (run.events)(Event::Planned { estimate: m.plan.estimate, budget, runs_per_chunk: m.runs_per_chunk(), batch: None });
                Loaded::Mdxc(Box::new(m))
            }
            Kind::Vr => {
                let m = VrModel::load(&self.rt, path, s, &memory.guard, job.options.vr.batch, budget)?;
                (run.events)(Event::Planned { estimate: m.estimate, budget, runs_per_chunk: 1, batch: Some(m.batch) });
                Loaded::Vr(Box::new(m))
            }
            Kind::Apollo => {
                let m = ApolloModel::load(&self.rt, path, s, &memory.guard, budget)?;
                (run.events)(Event::Planned {
                    estimate: m.model.plan.estimate,
                    budget,
                    runs_per_chunk: m.model.runs_per_chunk(),
                    batch: None,
                });
                Loaded::Apollo(Box::new(m))
            }
            Kind::SamAudio => {
                let m = SamAudioModel::load(&self.rt, path, s, &memory.guard, budget, &job.options.sam)?;
                (run.events)(Event::Planned { estimate: m.estimate, budget, runs_per_chunk: 1, batch: Some(m.batch) });
                Loaded::SamAudio(Box::new(m))
            }
            Kind::Mdx => {
                let m = MdxModel::load(&self.rt, path, s, job.options.mdx.batch, budget)?;
                (run.events)(Event::Planned { estimate: m.estimate, budget, runs_per_chunk: 1, batch: Some(m.batch) });
                Loaded::Mdx(Box::new(m))
            }
        };
        drop(load);
        self.model = Some((key, m));
        memory.check(run.events)?;
        run.checkpoint()
    }

    /// Fetches the graphs the model at `path` runs on `backend` within `budget` (the plan its load
    /// picks) when they are not in its folder. A cancel or memory trip stops the download.
    /// On a GPU backend, a hub export installed without `gpu-proofs.json` gets the hub's.
    fn fetch_missing(&self, run: &mut FileRun, path: &Path, backend: Backend, budget: u64) -> Result<()> {
        if backend != Backend::Cpu
            && !path.join(crate::gpu_safety::PROOFS).is_file()
            && let Some(fetcher) = &self.fetcher
        {
            let guard = &run.memory.guard;
            fetcher.fetch_proofs(path, &|| guard.check().is_err()).map_err(|e| guard.explain(e))?;
        }
        let missing = Fetcher::missing(path, &catalog::run_files(path, backend, budget)?);
        if missing.is_empty() {
            return Ok(());
        }
        let Some(fetcher) = &self.fetcher else {
            bail!("{}: {} missing; download the model again", path.display(), missing.join(", "));
        };
        let memory = run.memory;
        let guard = &memory.guard;
        let mut last: Option<Instant> = None;
        let progress = |p: hub::Progress| {
            if p.done < p.total && last.is_some_and(|t| t.elapsed() < DOWNLOAD_EVENT_EVERY) {
                return;
            }
            last = Some(Instant::now());
            (run.events)(Event::Downloading { model: path.to_owned(), done: p.done, total: p.total });
        };
        fetcher.fetch(path, &missing, progress, &|| guard.check().is_err()).map_err(|e| guard.explain(e))
    }

    /// Runs the model at `path` on `src`: its raw output before UVR's stem logic.
    fn run_model(&mut self, run: &mut FileRun, path: &Path, role: StepRole, src: &Source, vr_stems: StemChoice) -> Result<Raw> {
        let kind = model_kind(path);
        self.load(run, path, kind)?;
        let job = run.job;
        let opts = &job.options;
        // "Denoise Model" turns on UVR's standard denoise too (`is_denoise`: any option but None).
        let mut mdx_opts = opts.mdx.clone();
        mdx_opts.denoise |= job.chain.denoise_model.is_some();
        // VR reads files at each band's rate; an in-memory stem goes through a WAV in the output's depth first
        // (`spec_utils.write_array_to_mem`).
        let vr_input: (Cow<Stereo>, u32) = match &src.native {
            Native::SameAsMix => (Cow::Borrowed(&src.mix), src.rate),
            Native::Resampled(a, r) => (Cow::Borrowed(a), *r),
            Native::InMemoryStem => {
                let mut q = src.mix.clone();
                encode::quantize(&mut q, job.format);
                (Cow::Owned(q), MODEL_RATE)
            }
        };
        let (_, model) = self.model.as_mut().expect("loaded above");
        let rate = match model {
            Loaded::Mdxc(m) => m.manifest.sample_rate,
            // SAM-Audio resamples to its codec's rate and back itself.
            Loaded::Mdx(_) | Loaded::Vr(_) | Loaded::Apollo(_) | Loaded::SamAudio(_) => MODEL_RATE,
        };
        ensure!(
            rate == src.rate,
            "{} runs at {rate} Hz, but this job's audio is at {} Hz (the main models' rate); models of different sample rates cannot be combined",
            path.display(),
            src.rate
        );
        (run.events)(Event::Step { input: run.input.to_owned(), model: path.to_owned(), role });
        let total = match model {
            Loaded::Mdx(m) => m.runs(src.mix.len(), &mdx_opts),
            Loaded::Mdxc(m) => m.runs(src.mix.len(), opts.mdxc_overlap),
            Loaded::Vr(m) => m.runs(vr_input.0.len(), vr_input.1, &opts.vr)?,
            Loaded::Apollo(m) => m.runs(src.mix.len(), opts.apollo_overlap),
            Loaded::SamAudio(m) => m.runs(vr_input.0.len(), vr_input.1, opts.mdxc_stem.as_deref(), &opts.sam)?,
        };
        let stage = Instant::now();
        let step = profile::span("step");
        let memory = run.memory;
        let ro = memory.guard.run_options();
        let mut progress = run.progress(total);
        let (raw, inference) = match model {
            Loaded::Mdx(m) => {
                let source = m.demix(&src.mix, &mdx_opts, ro, &mut progress)?;
                // The band-limited mix spectral inversion uses (`demix(is_match_mix=True)`), while the model is here.
                let band_mix = if opts.mdx.invert_spec { Some(m.band_limited_mix(&src.mix)?) } else { None };
                (Raw::Mdx { source, band_mix, params: m.params.clone() }, m.inference_seconds)
            }
            Loaded::Mdxc(m) => {
                let graph = m.demix(&src.mix, opts.mdxc_overlap, ro, &mut progress)?;
                let man = &m.manifest;
                (Raw::Mdxc(mdxc_sources(man.target_instrument.as_deref(), &src.mix, graph)), m.inference_seconds)
            }
            Loaded::Vr(m) => {
                let stems = m.separate(&vr_input.0, vr_input.1, &opts.vr, vr_stems, ro, &mut progress)?;
                (Raw::Vr(stems), m.inference_seconds)
            }
            Loaded::Apollo(m) => (Raw::Apollo(m.restore(&src.mix, opts.apollo_overlap, ro, &mut progress)?), m.inference_seconds),
            Loaded::SamAudio(m) => {
                // At the file's own rate (the codec resamples to 48 kHz once).
                let stems = m.separate(&vr_input.0, vr_input.1, src.mix.len(), opts.mdxc_stem.as_deref(), &opts.sam, ro, &mut progress)?;
                (Raw::SamAudio(stems), m.inference_seconds)
            }
        };
        drop(progress);
        drop(step);
        run.timings.separate += stage.elapsed().as_secs_f64();
        run.timings.inference += inference;
        run.checkpoint()?;
        Ok(raw)
    }
}

/// When any of one input's outputs already exists, every output of it gets the same short random
/// tag after the input name (`<input>_<tag>_(<stem>)`): earlier results stay, and the files of one
/// run stay recognisable as one set.
fn keep_existing(outputs: &mut [(StemFile, Stereo)], base: &str) {
    if !outputs.iter().any(|(f, _)| f.path.exists()) {
        return;
    }
    let tagged = |path: &Path, tag: &str| {
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let name = match name.strip_prefix(base) {
            Some(rest) => format!("{base}_{tag}{rest}"),
            None => format!("{tag}_{name}"),
        };
        path.with_file_name(name)
    };
    let random = std::hash::RandomState::new();
    for k in 0u64.. {
        let tag = format!("{:06x}", std::hash::BuildHasher::hash_one(&random, k) & 0xff_ffff);
        let renamed: Vec<PathBuf> = outputs.iter().map(|(f, _)| tagged(&f.path, &tag)).collect();
        if renamed.iter().all(|p| !p.exists()) {
            for ((f, _), p) in outputs.iter_mut().zip(renamed) {
                f.path = p;
            }
            return;
        }
    }
}

/// One input's state while the recipe runs.
struct FileRun<'a> {
    job: &'a Job,
    input: &'a Path,
    memory: &'a JobMemory,
    events: &'a mut dyn FnMut(Event),
    feed: &'a dyn Feed,
    /// `<input file stem>`: UVR's `audio_file_base` without its file number.
    base: String,
    out_dir: PathBuf,
    outputs: Vec<(StemFile, Stereo)>,
    timings: Timings,
}

impl<'a> FileRun<'a> {
    fn new(job: &'a Job, input: &'a Path, memory: &'a JobMemory, events: &'a mut dyn FnMut(Event), feed: &'a dyn Feed) -> Self {
        Self {
            job,
            input,
            memory,
            events,
            feed,
            base: input.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            out_dir: job.out_dir(input),
            outputs: Vec::new(),
            timings: Timings::default(),
        }
    }

    /// Between stages and model runs: waits out a pause, then fails once the
    /// job was cancelled ([`yojin::guard::Stopped`]) or the guard tripped.
    fn checkpoint(&self) -> Result<()> {
        self.feed.pause_point();
        self.memory.guard.check()
    }

    /// `<out>/<name>.<ext>`.
    fn stem_path(&self, name: &str) -> PathBuf {
        self.out_dir.join(format!("{name}.{}", self.job.format.extension()))
    }

    /// Queues `audio` (already normalized when asked) to be written to `path`.
    fn save(&mut self, stem: &str, path: PathBuf, mut audio: Stereo) {
        ensemble::normalize(&mut audio, self.job.normalize);
        self.outputs.push((StemFile { stem: stem.to_owned(), path }, audio));
    }

    /// After every model run: progress, VRAM report, pause, guard and cancel checks.
    fn progress(&mut self, total: usize) -> impl FnMut() -> Result<()> + '_ {
        let mut done = 0;
        let input = self.input.to_owned();
        (self.events)(Event::Separating { input: input.clone(), done, total });
        move || {
            done += 1;
            (self.events)(Event::Separating { input: input.clone(), done, total });
            self.memory.check(self.events)?;
            self.checkpoint()
        }
    }
}

enum Native {
    /// File input already at `Source::rate` — borrow `Source::mix` without cloning.
    SameAsMix,
    /// File input at a different sample rate than `Source::rate`.
    Resampled(Stereo, u32),
    /// In-memory chain stem (vocal split, etc.) — quantize for VR as UVR's `write_array_to_mem`.
    InMemoryStem,
}

/// The input of a model step: the mix at the models' rate (`rate`), and for a
/// file the audio at its own rate (VR loads each band from the file at the
/// band's rate).
struct Source {
    mix: Stereo,
    rate: u32,
    native: Native,
}

/// The rate every model of `recipe` runs at (MDX-C: the manifest's `sampleRate`, else 44.1 kHz): the job's
/// audio is resampled to it once and its outputs are written at it.
fn recipe_rate(recipe: &Recipe) -> Result<u32> {
    let mut rates = recipe.models().iter().map(|m| ModelInfo::read(m).map(|i| (i.rate, m)));
    let (rate, first) = rates.next().context("the recipe has no model")??;
    for r in rates {
        let (other, model) = r?;
        ensure!(
            other == rate,
            "{} runs at {rate} Hz and {} at {other} Hz; models of different sample rates cannot be ensembled",
            first.display(),
            model.display()
        );
    }
    Ok(rate)
}

/// A model's output before UVR's stem logic.
enum Raw {
    Mdx {
        source: Stereo,
        band_mix: Option<Stereo>,
        params: MdxParams,
    },
    Mdxc(MdxcSources),
    /// Primary, secondary.
    Vr(Vec<(String, Stereo)>),
    Apollo(Stereo),
    /// Per prompt: the stem and the mix without it.
    SamAudio(Vec<SamStem>),
}

/// What installed UVR's `SeperateMDXC.demix` returns: a dict of named
/// sources, or one array (single targets other than Vocals).
enum MdxcSources {
    Dict(Vec<(String, Stereo)>),
    Array(Stereo),
}

/// `SeperateMDXC.demix`'s target handling: a Vocals target adds
/// `Instrumental = mix - Vocals`; an Instrumental target (and any other
/// single target) returns its array.
fn mdxc_sources(target: Option<&str>, mix: &Stereo, mut graph: Vec<(String, Stereo)>) -> MdxcSources {
    match target {
        Some(VOCALS) => {
            let vocals = match_len(&graph.remove(0).1, mix.len());
            let inst = subtract(mix.clone(), &vocals);
            MdxcSources::Dict(vec![(VOCALS.to_owned(), vocals), (INSTRUMENTAL.to_owned(), inst)])
        }
        Some(_) => MdxcSources::Array(graph.remove(0).1),
        None => MdxcSources::Dict(graph),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StemRole {
    Primary,
    Secondary,
    /// A stem of a model that writes all its stems.
    Other,
}

struct Out {
    name: String,
    audio: Stereo,
    role: StemRole,
}

/// The part a model plays (UVR's `SeperateAttributes` flags).
#[derive(Clone, Copy)]
enum Role<'a> {
    /// A main model outside an ensemble, or in an all-stems ensemble.
    Main { primary_only: bool, secondary_only: bool },
    /// A member of a stem-pair ensemble.
    Pair { primary: &'a str, secondary: &'a str },
    /// A secondary model of a main model whose primary stem is `main_primary` (both stems).
    Secondary { main_primary: &'a str },
    /// The vocal splitter, its stems renamed (both stems).
    Split { primary: &'a str, secondary: &'a str },
}

/// UVR's `seperate()` stem logic, in UVR's order of `final_process` calls.
fn stems(info: &ModelInfo, raw: Raw, mix: &Stereo, role: Role, invert_spec: bool) -> Result<Vec<Out>> {
    let (primary_only, secondary_only) = match role {
        Role::Main { primary_only, secondary_only } => (primary_only, secondary_only),
        _ => (false, false),
    };
    let derive = |primary: &Stereo, band_mix: Option<&Stereo>| -> Stereo {
        if invert_spec { mdx::invert_stem(band_mix.unwrap_or(mix), primary) } else { subtract(mix.clone(), primary) }
    };
    let pair = |p: String, ps: Stereo, s: String, ss: Stereo, secondary_first: bool| -> Vec<Out> {
        let mut v = Vec::with_capacity(2);
        let prim = (!secondary_only).then_some(Out { name: p, audio: ps, role: StemRole::Primary });
        let sec = (!primary_only).then_some(Out { name: s, audio: ss, role: StemRole::Secondary });
        if secondary_first {
            v.extend(sec);
            v.extend(prim);
        } else {
            v.extend(prim);
            v.extend(sec);
        }
        v
    };
    Ok(match raw {
        Raw::Mdx { source, band_mix, params } => {
            let (p, s) = match role {
                Role::Split { primary, secondary } => (primary.to_owned(), secondary.to_owned()),
                _ => (params.primary_stem.clone(), params.secondary_stem()),
            };
            // mdx_net_cut: UVR cuts the mix to the model's band for (labelled) vocal/instrumental primaries.
            let band = band_mix.as_ref().filter(|_| [VOCALS, INSTRUMENTAL].contains(&p.as_str()));
            let secondary = derive(&source, band);
            pair(p, source, s, secondary, true)
        }
        Raw::Vr(mut v) => {
            ensure!(matches!(v.len(), 1 | 2), "VR model returned {} stems", v.len());
            if v.len() == 1 {
                let (name, audio) = v.pop().expect("one stem");
                let stem_role = if secondary_only { StemRole::Secondary } else { StemRole::Primary };
                return Ok(vec![Out { name, audio, role: stem_role }]);
            }
            let (s_name, s) = v.pop().expect("two stems");
            let (p_name, p) = v.pop().expect("two stems");
            let (p_name, s_name) = match role {
                Role::Split { primary, secondary } => (primary.to_owned(), secondary.to_owned()),
                _ => (p_name, s_name),
            };
            pair(p_name, p, s_name, s, false)
        }
        Raw::Mdxc(sources) => mdxc_stems(info, sources, mix, role, invert_spec, pair)?,
        Raw::Apollo(_) => bail!("Apollo restores audio; it has no stems to combine"),
        Raw::SamAudio(_) => bail!("SAM-Audio writes its stems itself; it has no stems to combine"),
    })
}

/// Installed UVR's `SeperateMDXC.seperate` (FINDINGS.md §5) per role.
fn mdxc_stems(
    info: &ModelInfo,
    sources: MdxcSources,
    mix: &Stereo,
    role: Role,
    invert_spec: bool,
    pair: impl Fn(String, Stereo, String, Stereo, bool) -> Vec<Out>,
) -> Result<Vec<Out>> {
    let (instruments, target) = info.mdxc.clone().context("not an MDX-C model")?;
    let stem_list: Vec<String> = match target.as_deref() {
        Some(t) if t != VOCALS => vec![t.to_owned()],
        _ => instruments,
    };
    let derive = |primary: &Stereo| if invert_spec { mdx::invert_stem(mix, primary) } else { subtract(mix.clone(), primary) };
    let mut dict = match sources {
        MdxcSources::Array(a) => {
            // len(stem_list) == 1: the array is the primary under the role's name
            let (p, s) = match role {
                Role::Secondary { main_primary } => (main_primary.to_owned(), uvr::secondary_stem(main_primary)),
                Role::Split { primary, secondary } => (primary.to_owned(), secondary.to_owned()),
                Role::Main { .. } | Role::Pair { .. } => (info.primary.clone(), uvr::secondary_stem(&info.primary)),
            };
            let secondary = derive(&a);
            return Ok(pair(p, a, s, secondary, true));
        }
        MdxcSources::Dict(d) => d,
    };
    let take = |d: &mut Vec<(String, Stereo)>, name: &str| -> Result<Stereo> {
        let i = d.iter().position(|(k, _)| k == name).with_context(|| format!("{} has no {name} stem", info.basename))?;
        Ok(d.remove(i).1)
    };
    let sum_rest = |d: Vec<(String, Stereo)>| -> Result<Stereo> {
        let mut it = d.into_iter().map(|(_, a)| a);
        let first = it.next().context("no stems left to combine")?;
        Ok(it.fold(first, |acc, a| add(acc, &a)))
    };
    Ok(match role {
        Role::Main { .. } if stem_list.len() > 2 && info.primary == ALL_STEMS => {
            // "All Stems": every stem written under its name
            let mut out = Vec::with_capacity(stem_list.len());
            for name in &stem_list {
                out.push(Out { name: name.clone(), audio: take(&mut dict, name)?, role: StemRole::Other });
            }
            out
        }
        Role::Pair { primary, secondary } if stem_list.len() > 2 => {
            // the pair's primary; the other stems combined into its secondary
            let p = take(&mut dict, primary)?;
            pair(primary.to_owned(), p, secondary.to_owned(), sum_rest(dict)?, true)
        }
        Role::Main { .. } | Role::Pair { .. } => {
            // a multi-stem model's selected stem (its complement is not a model stem: the mix minus it)
            let p_name = info.primary.clone();
            let s_name = uvr::secondary_stem(&p_name);
            let p = take(&mut dict, if stem_list.len() > 2 { &p_name } else { &stem_list[0] })?;
            let s = match dict.iter().position(|(k, _)| *k == s_name) {
                Some(i) => dict.remove(i).1,
                None => derive(&p),
            };
            pair(p_name, p, s_name, s, true)
        }
        Role::Secondary { main_primary } => {
            let mut p_name = main_primary.to_owned();
            let s_name = uvr::secondary_stem(main_primary);
            let mut swapped = false;
            let p = if stem_list.len() > 2 {
                if stem_list.contains(&s_name) {
                    swapped = true;
                    p_name = s_name.clone();
                    take(&mut dict, &s_name)?
                } else {
                    take(&mut dict, main_primary)?
                }
            } else if stem_list.contains(&p_name) {
                take(&mut dict, main_primary)?
            } else {
                take(&mut dict, &stem_list[0])?
            };
            let combine = swapped || dict.iter().any(|(k, _)| *k == s_name);
            let s = if combine && stem_list.len() >= 2 {
                if stem_list.len() == 2 { take(&mut dict, &s_name)? } else { sum_rest(dict)? }
            } else {
                derive(&p)
            };
            if swapped {
                // is_temp_stem_swap: the names go back to the main model's pair
                pair(main_primary.to_owned(), p, s_name, s, true)
            } else {
                pair(p_name, p, s_name, s, true)
            }
        }
        Role::Split { primary, secondary } => {
            ensure!(stem_list.len() <= 2, "{}: UVR cannot run a model with more than two stems as the vocal splitter", info.basename);
            let p = take(&mut dict, &stem_list[0])?;
            let s = derive(&p);
            pair(primary.to_owned(), p, secondary.to_owned(), s, true)
        }
    })
}

/// What UVR's `ModelData` knows about a model.
struct ModelInfo {
    path: PathBuf,
    kind: Kind,
    /// UVR's `model_basename` (the model file's stem).
    basename: String,
    /// `ModelData.primary_stem` (= `primary_stem_native` outside the splitter):
    /// MDX-C: the target, the first of two instruments, else "All Stems".
    primary: String,
    /// MDX-C: instruments and target.
    mdxc: Option<(Vec<String>, Option<String>)>,
    /// `check_if_karaokee_model`, from the manifest's `uvrData`.
    flags: ModelFlags,
    /// Sample rate the model runs at: an MDX-C manifest's `sampleRate`, else 44.1 kHz.
    rate: u32,
}

/// UVR model data flags the vocal splitter reads.
#[derive(Debug, Clone, Copy, Default)]
struct ModelFlags {
    is_karaoke: bool,
    is_bv_model: bool,
    /// `is_bv_model_rebalanced`: `reduce_mix_bv`'s reduction rate (0 = off).
    bv_rebalance: f64,
}

impl ModelFlags {
    fn from_uvr(data: &serde_json::Map<String, serde_json::Value>) -> Self {
        let flag = |k: &str| data.get(k).and_then(serde_json::Value::as_bool).unwrap_or(false);
        let is_bv_model = flag("is_bv_model");
        Self {
            is_karaoke: flag("is_karaoke"),
            is_bv_model,
            bv_rebalance: if is_bv_model {
                data.get("is_bv_model_rebalanced").and_then(serde_json::Value::as_f64).unwrap_or(0.0)
            } else {
                0.0
            },
        }
    }
}

impl ModelInfo {
    fn read(path: &Path) -> Result<Self> {
        let kind = model_kind(path);
        let stem_of = |file: &str| Path::new(file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        // installed ModelData: MDX models read the flags only when the data names `is_karaoke`
        let mdx_flags = |data: &serde_json::Map<String, serde_json::Value>| {
            if data.contains_key("is_karaoke") { ModelFlags::from_uvr(data) } else { ModelFlags::default() }
        };
        Ok(match kind {
            Kind::Mdx => {
                let p = mdx::Package::read(path)?;
                Self {
                    path: path.to_owned(),
                    kind,
                    basename: stem_of(&p.source.file),
                    primary: p.params()?.primary_stem,
                    mdxc: None,
                    flags: mdx_flags(&p.uvr_data),
                    rate: MODEL_RATE,
                }
            }
            Kind::Mdxc => {
                let m = mdxc::Manifest::read(path)?;
                let primary = match (&m.target_instrument, m.instruments.len()) {
                    (Some(t), _) => t.clone(),
                    (None, 2) => m.instruments[0].clone(),
                    (None, _) => ALL_STEMS.to_owned(),
                };
                let mut flags = mdx_flags(&m.uvr_data);
                if m.target_instrument.is_some()
                    && m.instruments.iter().any(|s| s == VOCALS)
                    && m.instruments.iter().any(|s| s == INSTRUMENTAL)
                {
                    flags.is_karaoke = false;
                }
                Self {
                    path: path.to_owned(),
                    kind,
                    basename: stem_of(&m.source.file),
                    primary,
                    mdxc: Some((m.instruments, m.target_instrument)),
                    flags,
                    rate: m.sample_rate,
                }
            }
            Kind::Vr => {
                let m = vr::Manifest::read(path)?;
                let flags = ModelFlags::from_uvr(&m.uvr_data);
                Self {
                    path: path.to_owned(),
                    kind,
                    basename: stem_of(&m.source.file),
                    primary: m.primary_stem,
                    mdxc: None,
                    flags,
                    rate: MODEL_RATE,
                }
            }
            Kind::Apollo => Self {
                path: path.to_owned(),
                kind,
                basename: path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
                primary: apollo::STEM.to_owned(),
                mdxc: None,
                flags: ModelFlags::default(),
                rate: MODEL_RATE,
            },
            Kind::SamAudio => {
                let m = sam_audio::Manifest::read(path)?;
                Self {
                    path: path.to_owned(),
                    kind,
                    basename: m.source.file.clone(),
                    primary: ALL_STEMS.to_owned(),
                    mdxc: None,
                    flags: ModelFlags::default(),
                    rate: MODEL_RATE,
                }
            }
        })
    }

    fn mdxc_target(&self) -> Option<&str> {
        self.mdxc.as_ref().and_then(|(_, t)| t.as_deref())
    }
}

/// `mix − source`, sample by sample.
fn subtract(mut mix: Stereo, source: &Stereo) -> Stereo {
    for (d, v) in mix.channels_mut().into_iter().zip(source.channels()) {
        d.iter_mut().zip(v).for_each(|(a, b)| *a -= b);
    }
    mix
}

/// `a + b` over `a`'s length (`b` as long or longer).
fn add(mut a: Stereo, b: &Stereo) -> Stereo {
    for (d, v) in a.channels_mut().into_iter().zip(b.channels()) {
        d.iter_mut().zip(v).for_each(|(x, y)| *x += y);
    }
    a
}

fn negate(mut a: Stereo) -> Stereo {
    a.channels_mut().into_iter().for_each(|c| c.iter_mut().for_each(|v| *v = -*v));
    a
}

/// `spec_utils.match_array_shapes`: cut to `len` samples or zero-pad to it.
fn match_len(x: &Stereo, len: usize) -> Stereo {
    let mut out = x.clone();
    for c in out.channels_mut() {
        c.resize(len, 0.0);
    }
    out
}

/// `spec_utils.combine_arrarys`: zeros as long as the longest input, plus
/// every input cut or padded to it, in order.
fn combine_arrays(inputs: &[&Stereo]) -> Stereo {
    let len = inputs.iter().map(|x| x.len()).max().unwrap_or(0);
    inputs.iter().fold(Stereo::zeros(len), |acc, x| add(acc, &match_len(x, len)))
}

/// `spec_utils.reduce_mix_bv`: the instrumental scaled by `1 - rate`, plus the vocals.
fn reduce_mix_bv(inst: &Stereo, vocals: &Stereo, rate: f64) -> Stereo {
    let g = (1.0 - rate) as f32;
    let mut scaled = inst.clone();
    scaled.channels_mut().into_iter().for_each(|c| c.iter_mut().for_each(|v| *v *= g));
    combine_arrays(&[&scaled, vocals])
}

/// Budget for GPU backends without VRAM accounting (non-Windows for now):
/// models plan as if this were all the VRAM there is.
const NO_VRAM_INFO_BUDGET: u64 = 2 * 1024 * 1024 * 1024;

/// A job's memory guard ([`yojin::guard`]) plus the adapter it reports VRAM for.
struct JobMemory {
    guard: MemoryGuard,
    cpu: bool,
    #[cfg(windows)]
    gpu: Option<yojin::gpu::Gpu>,
}

impl JobMemory {
    fn new(cfg: &SessionConfig, cap: Option<u64>) -> Result<Self> {
        if cfg.backend == Backend::Cpu {
            ensure!(cap.is_none(), "a VRAM limit applies to GPU backends only");
            return Ok(Self {
                guard: MemoryGuard::start(None)?,
                cpu: true,
                #[cfg(windows)]
                gpu: None,
            });
        }
        #[cfg(windows)]
        {
            let gpu = yojin::gpu::Gpu::open(cfg.adapter)?;
            let limit = gpu.limit(cap)?;
            Ok(Self { guard: MemoryGuard::start(Some((cfg.adapter, limit)))?, cpu: false, gpu: Some(gpu) })
        }
        #[cfg(not(windows))]
        {
            if cap.is_some() {
                anyhow::bail!("VRAM limits need DXGI and are Windows-only for now");
            }
            Ok(Self { guard: MemoryGuard::start(None)?, cpu: false })
        }
    }

    /// Reports the VRAM peak since the last check; fails once the guard tripped.
    fn check(&self, events: &mut dyn FnMut(Event)) -> Result<()> {
        #[cfg(windows)]
        if let (Some(gpu), Some(limit)) = (&self.gpu, self.guard.vram_limit) {
            let s = gpu.state()?;
            events(Event::Vram { usage: self.guard.take_vram_peak(s.usage), budget: s.budget, limit });
        }
        #[cfg(not(windows))]
        let _ = events;
        self.guard.check()
    }

    /// What a model may plan to use: the VRAM limit minus what the process
    /// holds now (GPU), or free RAM above the guard's floor (CPU).
    fn model_budget(&self) -> Result<u64> {
        #[cfg(windows)]
        if let (Some(gpu), Some(limit)) = (&self.gpu, self.guard.vram_limit) {
            return Ok(limit.saturating_sub(gpu.state()?.usage));
        }
        if self.cpu {
            let free = yojin::guard::free_memory().context("no free-memory reading on this platform")?;
            return Ok(free.saturating_sub(yojin::guard::RAM_FLOOR));
        }
        Ok(NO_VRAM_INFO_BUDGET)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(l: &[f32]) -> Stereo {
        Stereo { l: l.to_vec(), r: l.iter().map(|v| v * 2.0).collect() }
    }

    #[test]
    fn reduce_mix_bv_scales_the_instrumental_and_pads() {
        let out = reduce_mix_bv(&s(&[1.0, 1.0, 1.0]), &s(&[0.5, 0.5]), 0.9);
        assert!((out.l[0] - 0.6).abs() < 1e-6 && (out.l[2] - 0.1).abs() < 1e-6);
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn mdxc_secondary_role_swaps_names_back() {
        let info = ModelInfo {
            path: PathBuf::new(),
            kind: Kind::Mdxc,
            basename: "four".into(),
            primary: "All Stems".into(),
            mdxc: Some((vec!["Bass".into(), "Drums".into(), "Other".into(), "Vocals".into()], None)),
            flags: ModelFlags::default(),
            rate: MODEL_RATE,
        };
        let dict = ["Bass", "Drums", "Other", "Vocals"].iter().enumerate().map(|(i, n)| (n.to_string(), s(&[i as f32]))).collect();
        let pair = |p: String, ps: Stereo, sn: String, ss: Stereo, _first: bool| {
            vec![Out { name: p, audio: ps, role: StemRole::Primary }, Out { name: sn, audio: ss, role: StemRole::Secondary }]
        };
        // main primary "No Drums": the model's Drums is the secondary-of-primary, so it is taken and the names swap back
        let outs =
            mdxc_stems(&info, MdxcSources::Dict(dict), &s(&[0.0]), Role::Secondary { main_primary: "No Drums" }, false, pair).unwrap();
        assert_eq!(outs[0].name, "No Drums");
        assert_eq!(outs[0].audio.l, vec![1.0]);
        assert_eq!(outs[1].name, "Drums");
        assert_eq!(outs[1].audio.l, vec![0.0 + 2.0 + 3.0]);
    }

    #[test]
    fn existing_outputs_are_kept_and_the_new_set_shares_one_tag() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch/keep_existing_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let outputs = |names: &[&str]| -> Vec<(StemFile, Stereo)> {
            names.iter().map(|n| (StemFile { stem: (*n).into(), path: dir.join(format!("song_({n}).wav")) }, s(&[0.0]))).collect()
        };
        let mut fresh = outputs(&["Vocals", "Instrumental"]);
        keep_existing(&mut fresh, "song");
        assert_eq!(fresh[0].0.path, dir.join("song_(Vocals).wav"), "nothing exists: names unchanged");

        std::fs::write(dir.join("song_(Vocals).wav"), b"old").unwrap();
        let mut again = outputs(&["Vocals", "Instrumental"]);
        keep_existing(&mut again, "song");
        let names: Vec<String> = again.iter().map(|(f, _)| f.path.file_name().unwrap().to_string_lossy().into_owned()).collect();
        let tag = names[0].strip_prefix("song_").and_then(|r| r.strip_suffix("_(Vocals).wav")).unwrap();
        assert_eq!(tag.len(), 6);
        assert_eq!(names[1], format!("song_{tag}_(Instrumental).wav"), "one tag for the whole set");
        assert_eq!(std::fs::read(dir.join("song_(Vocals).wav")).unwrap(), b"old");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn mdxc_selected_stem_writes_it_and_the_mix_minus_it() {
        let names = ["Kick", "Snare", "Toms", "Hh", "Cymbals"];
        let mut info = ModelInfo {
            path: PathBuf::new(),
            kind: Kind::Mdxc,
            basename: "drumsep".into(),
            primary: ALL_STEMS.into(),
            mdxc: Some((names.iter().map(|n| n.to_string()).collect(), None)),
            flags: ModelFlags::default(),
            rate: MODEL_RATE,
        };
        let dict = || names.iter().enumerate().map(|(i, n)| (n.to_string(), s(&[i as f32 + 1.0]))).collect();
        let pair = |p: String, ps: Stereo, sn: String, ss: Stereo, _first: bool| {
            vec![Out { name: p, audio: ps, role: StemRole::Primary }, Out { name: sn, audio: ss, role: StemRole::Secondary }]
        };
        let main = || Role::Main { primary_only: false, secondary_only: false };
        let all = mdxc_stems(&info, MdxcSources::Dict(dict()), &s(&[20.0]), main(), false, pair).unwrap();
        assert_eq!(all.iter().map(|o| o.name.as_str()).collect::<Vec<_>>(), names);
        info.primary = "Toms".into();
        let one = mdxc_stems(&info, MdxcSources::Dict(dict()), &s(&[20.0]), main(), false, pair).unwrap();
        assert_eq!((one[0].name.as_str(), one[0].audio.l[0]), ("Toms", 3.0));
        assert_eq!((one[1].name.as_str(), one[1].audio.l[0]), ("No Toms", 17.0), "the complement is the mix minus the stem");
    }
}
