//! `separate` and `compare`.

use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

use anyhow::{Context, Result, anyhow, bail, ensure};
use clap::Args;
use sabitori_core::{
    apollo, audio,
    catalog::{self, CatalogModel, Family},
    encode::OutputFormat,
    gpu_safety, hub,
    mdx::MdxOptions,
    recipe::{Chain, Deverb, DeverbStems, Ensemble, EnsembleStems, ModelOptions, Recipe, SecondaryModel, StemClass, VocalSplit},
    sam_audio::SamOptions,
    separate::{Event, FileResult, Inputs, Job, QueueEvent, Separator, StemChoice},
    vr::{self, VrOptions},
};
use serde::Serialize;
use yojin::{
    guard::gib,
    runtime::{Backend, Runtime, SessionConfig, default_cpu_threads},
    safety::Policy,
};

/// UVR's fixed chain models (`UVR.py` `DENOISER_MODEL_PATH`, `DEVERBER_MODEL_PATH`).
const DENOISER: &str = "UVR-DeNoise-Lite";
const DEVERBER: &str = "UVR-DeEcho-DeReverb";

#[derive(Args)]
pub struct SeparateArgs {
    /// Audio files to separate.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
    /// Model: a name from the models dir (`sabitori-cli models`; e.g. Kim_Vocal_2,
    /// model_bs_roformer_ep_317_sdr_12.9755, 1_HP-UVR, Vocal_Restore) or an export folder.
    /// Apollo restores each input to `<input>_restored.<ext>`.
    #[arg(long, short, required_unless_present = "ensemble", conflicts_with = "ensemble")]
    model: Option<String>,
    /// UVR "Ensemble Mode": two or more models (names or paths), comma-separated.
    #[arg(long, value_delimiter = ',', num_args = 1..)]
    ensemble: Vec<String>,
    /// Ensemble algorithm: a pair "<primary>/<secondary>" of Max Spec, Min Spec, Average for a stem
    /// pair (default "Max Spec/Min Spec"); one of them for --ensemble-stems all.
    #[arg(long, requires = "ensemble")]
    algorithm: Option<String>,
    /// Ensemble stem pair "<primary>/<secondary>" (e.g. Vocals/Instrumental, Other/No Other), or
    /// "all" (UVR's 4-stem / multi-stem ensemble: every stem two or more models write).
    #[arg(long, default_value = "Vocals/Instrumental", requires = "ensemble")]
    ensemble_stems: String,
    /// UVR "Ensemble Wavforms": Min/Max Spec pick samples instead of spectrogram bins.
    #[arg(long, requires = "ensemble")]
    wave_ensemble: bool,
    /// Do not keep each ensemble model's stems (UVR "Save All Outputs" is on by default; they go to
    /// `<out>/Ensembled_Outputs_<unix time>/`).
    #[arg(long, requires = "ensemble")]
    no_save_all: bool,
    /// Secondary model: [mdx:|vr:][voc-inst|other|drums|bass=]MODEL[@SCALE] (repeatable). The
    /// architecture prefix picks UVR's MDX or VR table (default: both); the class is the main model's
    /// primary stem class (default voc-inst); the scale defaults to --secondary-scale or UVR's (0.9
    /// voc-inst, 0.7 other, 0.5 drums/bass).
    #[arg(long = "secondary")]
    secondary: Vec<String>,
    /// Scale of --secondary entries without @SCALE: main stem * scale + secondary stem * (1 - scale).
    #[arg(long)]
    secondary_scale: Option<f64>,
    /// UVR "Vocal Splitter": a model run on the main model's vocals for lead and backing vocals.
    #[arg(long)]
    vocal_split: Option<String>,
    /// With --vocal-split: also write the instrumental plus each split stem (UVR "Save Split Instrumentals").
    #[arg(long, requires = "vocal_split")]
    save_split_inst: bool,
    /// UVR "Deverb Vocals" on main, lead, backing or all vocal stems (UVR-DeEcho-DeReverb, converted
    /// with tools/convert_vr.py --window 256); writes `<stem>_deverbed` and `<stem>_reverb_only`.
    #[arg(long, value_parser = parse_deverb)]
    deverb: Option<DeverbStems>,
    /// UVR "Denoise Output: Denoise Model" (UVR-DeNoise-Lite, converted with --window 256); for MDX-Net
    /// it includes the standard denoise pass, as in UVR.
    #[arg(long, conflicts_with = "denoise")]
    denoise_model: bool,
    /// Output folder. Default: each input's folder.
    #[arg(long, short)]
    out: Option<PathBuf>,
    #[arg(long, value_parser = super::parse_backend, default_value = "directml")]
    backend: Backend,
    /// GPU adapter index (DXGI order for DirectML, Dawn order for WebGPU).
    #[arg(long, default_value_t = 0)]
    adapter: u32,
    /// Intra-op threads for the CPU backend.
    #[arg(long, default_value_t = default_cpu_threads())]
    threads: usize,
    /// Run DirectML without graph fusion (less VRAM, slower).
    #[arg(long)]
    no_fusion: bool,
    /// Run WebGPU on Vulkan instead of Direct3D 12 (Windows).
    #[arg(long)]
    vulkan: bool,
    /// Chunks (MDX) or windows (VR) per model run: more is faster on large GPUs and uses more VRAM.
    #[arg(long, default_value_t = 1)]
    batch: usize,
    /// MDX-Net chunk overlap: "default" (UVR's) or a fraction in [0, 1).
    #[arg(long, default_value = "default", value_parser = parse_overlap)]
    overlap: Overlap,
    /// MDX-C (Roformer, SCNet) overlap: chunks start every chunk/N samples (UVR default 2).
    #[arg(long, default_value_t = sabitori_core::mdxc::DEFAULT_OVERLAP)]
    mdxc_overlap: usize,
    /// A multi-stem MDX-C model (more than two stems): write only this stem and `No <stem>`
    /// (UVR's stem selector; default: every stem). With --stems primary|secondary as for two stems.
    /// A SAM-Audio model: one of its prompts' stems, and the mix without it.
    #[arg(long, visible_alias = "stem")]
    mdxc_stem: Option<String>,
    /// SAM-Audio sampler steps, two model runs each (its own: 16).
    #[arg(long, default_value_t = sabitori_core::sam_audio::DEFAULT_STEPS)]
    sam_steps: usize,
    /// SAM-Audio chunk length in seconds (it was trained on about 10 s clips).
    #[arg(long, default_value_t = sabitori_core::sam_audio::DEFAULT_CHUNK_SECONDS)]
    sam_chunk: f64,
    /// SAM-Audio cross-fade between chunks, seconds.
    #[arg(long, default_value_t = sabitori_core::sam_audio::DEFAULT_OVERLAP_SECONDS)]
    sam_overlap: f64,
    /// SAM-Audio noise seed (same seed, same output).
    #[arg(long, default_value_t = 0)]
    sam_seed: u64,
    /// SAM-Audio: separate the mono downmix, as SAM-Audio itself does (half the work; mono stems).
    #[arg(long)]
    sam_mono: bool,
    /// Apollo overlap: chunks start every chunk/N samples, 0 = every chunk (UVR default 2).
    #[arg(long, default_value_t = sabitori_core::apollo::DEFAULT_OVERLAP)]
    apollo_overlap: usize,
    /// Apollo chunk size in seconds (UVR 1–50, default 5): picks the export converted for it
    /// (tools/convert_apollo.py --chunk-size N).
    #[arg(long)]
    apollo_chunk: Option<usize>,
    /// UVR "Denoise Output: Standard" (two model runs per chunk).
    #[arg(long)]
    denoise: bool,
    /// UVR "Spectral Inversion" for the secondary stem.
    #[arg(long)]
    invert_spec: bool,
    /// Override the model's volume compensation.
    #[arg(long)]
    compensate: Option<f32>,
    /// VR "Aggression Setting", 0–50 (UVR default 5).
    #[arg(long, default_value_t = 5)]
    aggression: i32,
    /// VR "TTA": a second pass shifted by half a window, averaged.
    #[arg(long)]
    tta: bool,
    /// VR "Post-Process": fade in sections the mask already passes everywhere.
    #[arg(long)]
    post_process: bool,
    /// VR post-process threshold (UVR default 0.2).
    #[arg(long, default_value_t = 0.2)]
    threshold: f64,
    /// VR "High-End Process": mirror the high end the model's bands cut off.
    #[arg(long)]
    high_end: bool,
    /// Which stems to write: both, primary, secondary.
    #[arg(long, default_value = "both", value_parser = parse_stems)]
    stems: StemChoice,
    /// wav, wav24, wav32f, flac, flac24, mp3, mp3-<kbps>. Ensemble members and the VR vocal
    /// splitter's input go through this format's WAV depth, as in UVR.
    #[arg(long, default_value = "wav")]
    format: OutputFormat,
    /// Scale stems that peak above full scale down to it.
    #[arg(long)]
    normalize: bool,
    /// VRAM limit in GB (GPU backends). Default: the OS budget minus a quarter of it (at least 1 GB); a limit
    /// given here may go up to the budget minus 1 GB.
    #[arg(long)]
    vram_limit_gb: Option<f64>,
}

#[derive(Clone, Copy)]
pub struct Overlap(Option<f32>);

fn parse_overlap(s: &str) -> Result<Overlap, String> {
    if s.eq_ignore_ascii_case("default") {
        return Ok(Overlap(None));
    }
    let v: f32 = s.parse().map_err(|_| format!("overlap must be \"default\" or a number, not {s:?}"))?;
    if !(0.0..1.0).contains(&v) {
        return Err(format!("overlap must be in [0, 1), got {v}"));
    }
    Ok(Overlap(Some(v)))
}

fn parse_stems(s: &str) -> Result<StemChoice, String> {
    match s.to_ascii_lowercase().as_str() {
        "both" => Ok(StemChoice::Both),
        "primary" => Ok(StemChoice::Primary),
        "secondary" => Ok(StemChoice::Secondary),
        _ => Err(format!("stems must be both, primary or secondary, not {s:?}")),
    }
}

fn parse_deverb(s: &str) -> Result<DeverbStems, String> {
    DeverbStems::parse(s).map_err(|e| e.to_string())
}

/// Model lookup by name in the models dir; the catalog is scanned once.
struct Models {
    dir: PathBuf,
    catalog: Option<Vec<CatalogModel>>,
}

impl Models {
    fn catalog(&mut self) -> Result<&[CatalogModel]> {
        if self.catalog.is_none() {
            self.catalog = Some(catalog::scan(&self.dir)?);
        }
        Ok(self.catalog.as_deref().expect("scanned above"))
    }

    fn find(&mut self, name: &str) -> Result<&CatalogModel> {
        let dir = self.dir.clone();
        self.catalog()?.iter().find(|m| m.name.eq_ignore_ascii_case(name)).ok_or_else(|| {
            anyhow!(
                "no model named {name:?} in the models dir {} (`sabitori-cli models` lists them; package MDX-Net models with \
                 `sabitori-cli package-mdx`, convert the others with tools/convert*.py)",
                dir.display()
            )
        })
    }

    /// A model argument: an export folder, or a runnable model's name in the models dir.
    /// `apollo_chunk` picks an Apollo model's export by chunk size (default: UVR's 5 s).
    fn resolve(&mut self, arg: &str, apollo_chunk: Option<usize>) -> Result<PathBuf> {
        let path = Path::new(arg);
        if path.is_file() {
            bail!(
                "{arg} is a model file; Sabitori runs exports from the models dir: package an MDX-Net .onnx with \
                 `sabitori-cli package-mdx`, convert other models with tools/convert*.py, then pass the model's name"
            );
        }
        if path.join(sabitori_core::mdxc::MANIFEST).is_file() {
            if let Some(chunk) = apollo_chunk {
                let m = sabitori_core::mdxc::Manifest::read(path)?;
                let have = m.chunk / audio::MODEL_RATE as usize;
                if m.model_type != apollo::MODEL_TYPE || have * audio::MODEL_RATE as usize != m.chunk || have != chunk {
                    bail!("{arg} is not an Apollo export for {chunk} s chunks; --apollo-chunk picks a model name's export");
                }
            }
            return Ok(path.to_owned());
        }
        let found = self.find(arg)?;
        if found.family == Family::Apollo {
            let chunk = apollo_chunk.unwrap_or(apollo::DEFAULT_CHUNK_SECONDS);
            return match found.converted.iter().find(|c| c.dim_t == chunk) {
                Some(c) => Ok(c.dir.clone()),
                None => bail!(
                    "{} has no export for {chunk} s chunks; run tools/convert_apollo.py --model {} --chunk-size {chunk}",
                    found.name,
                    found.file
                ),
            };
        }
        if apollo_chunk.is_some() {
            bail!("--apollo-chunk applies to Apollo models; {} is {}", found.name, found.family.label());
        }
        match &found.run_path {
            Some(p) => Ok(p.clone()),
            // Only a VR model whose one export is the deverb/denoise chain's window lands here.
            None => bail!(
                "{} has only the deverb/denoise chain's window-{} export; convert its own with tools/convert_vr.py --model {}",
                found.name,
                vr::DENOISER_WINDOW,
                found.file
            ),
        }
    }

    /// UVR's fixed chain model `name`, as its window-256 export (`vr_denoiser`'s crop size).
    fn chain_model(&mut self, name: &str) -> Result<PathBuf> {
        catalog::chain_export(self.catalog()?, name)
    }
}

/// `[mdx:|vr:][class=]MODEL[@SCALE]`.
fn add_secondary(chain: &mut Chain, spec: &str, default_scale: Option<f64>, models: &mut Models) -> Result<()> {
    let (arches, rest) = match spec.split_once(':') {
        Some(("mdx", r)) => ((true, false), r),
        Some(("vr", r)) => ((false, true), r),
        _ => ((true, true), spec),
    };
    let (class, rest) = match rest.split_once('=') {
        Some((c, r)) => (StemClass::parse(c)?, r),
        None => (StemClass::VocInst, rest),
    };
    let (name, scale) = match rest.rsplit_once('@') {
        Some((n, s)) => (n, s.parse::<f64>().map_err(|_| anyhow!("bad secondary scale in {spec:?}"))?),
        None => (rest, default_scale.unwrap_or_else(|| class.default_scale())),
    };
    let model = SecondaryModel { model: models.resolve(name, None)?, scale };
    if arches.0 {
        chain.secondary.mdx.set(class, model.clone());
    }
    if arches.1 {
        chain.secondary.vr.set(class, model);
    }
    Ok(())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SeparateReport {
    recipe: Recipe,
    #[serde(skip_serializing_if = "Chain::is_empty")]
    chain: Chain,
    backend: Backend,
    files: Vec<FileResult>,
    seconds: f64,
    /// Highest VRAM use of this process during the run, bytes (the engine
    /// samples it every 2 ms; DXGI, so Windows GPU backends only).
    #[serde(skip_serializing_if = "Option::is_none")]
    vram_peak: Option<u64>,
    /// Every model's memory plan, in load order.
    plans: Vec<PlanReport>,
}

/// A model's memory plan as the engine reported it (`Event::Planned`), bytes.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PlanReport {
    model: PathBuf,
    estimate: u64,
    budget: u64,
    runs_per_chunk: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    batch: Option<usize>,
}

pub fn separate(json: bool, a: SeparateArgs) -> Result<bool> {
    let mut models = Models { dir: catalog::models_dir()?, catalog: None };
    let recipe = match &a.model {
        Some(m) => Recipe::Single { model: models.resolve(m, a.apollo_chunk)? },
        None => {
            ensure!(a.apollo_chunk.is_none(), "--apollo-chunk applies to a single Apollo model");
            let stems = if a.ensemble_stems.eq_ignore_ascii_case("all") {
                EnsembleStems::All
            } else {
                let (p, s) = a
                    .ensemble_stems
                    .split_once('/')
                    .ok_or_else(|| anyhow!("--ensemble-stems must be \"<primary>/<secondary>\" or all, not {:?}", a.ensemble_stems))?;
                EnsembleStems::Pair { primary: p.to_owned(), secondary: s.to_owned() }
            };
            let algorithm = match (&a.algorithm, &stems) {
                (Some(alg), _) => alg.clone(),
                (None, EnsembleStems::Pair { .. }) => "Max Spec/Min Spec".to_owned(),
                (None, EnsembleStems::All) => bail!("--ensemble-stems all needs --algorithm \"Max Spec\", \"Min Spec\" or Average"),
            };
            let models = a.ensemble.iter().map(|m| models.resolve(m, None)).collect::<Result<Vec<_>>>()?;
            Recipe::Ensemble(Ensemble { models, stems, algorithm, wave: a.wave_ensemble, save_all: !a.no_save_all })
        }
    };
    let mut chain = Chain::default();
    for spec in &a.secondary {
        add_secondary(&mut chain, spec, a.secondary_scale, &mut models)?;
    }
    if let Some(v) = &a.vocal_split {
        chain.vocal_split = Some(VocalSplit { model: models.resolve(v, None)?, save_inst: a.save_split_inst });
    }
    if let Some(stems) = a.deverb {
        chain.deverb = Some(Deverb { model: models.chain_model(DEVERBER)?, stems });
    }
    if a.denoise_model {
        chain.denoise_model = Some(models.chain_model(DENOISER)?);
    }

    let mut session = SessionConfig::new(a.backend);
    session.optimized_cache = Some(catalog::ort_cache_dir()?);
    session.adapter = a.adapter;
    session.cpu_threads = a.threads;
    session.dml_graph_fusion = !a.no_fusion;
    session.webgpu_vulkan = a.vulkan;
    session.safety = Some(gpu_safety::safety(Policy::Proven)?);
    let job = Job {
        recipe: recipe.clone(),
        chain: chain.clone(),
        options: ModelOptions {
            mdx: MdxOptions {
                overlap: a.overlap.0,
                batch: a.batch,
                denoise: a.denoise,
                compensate: a.compensate,
                invert_spec: a.invert_spec,
            },
            mdxc_overlap: a.mdxc_overlap,
            mdxc_stem: a.mdxc_stem.clone(),
            apollo_overlap: a.apollo_overlap,
            sam: SamOptions {
                steps: a.sam_steps,
                chunk_seconds: a.sam_chunk,
                overlap_seconds: a.sam_overlap,
                seed: a.sam_seed,
                mono: a.sam_mono,
            },
            vr: VrOptions {
                aggression: a.aggression,
                tta: a.tta,
                post_process: a.post_process,
                post_process_threshold: a.threshold,
                high_end: a.high_end,
                batch: a.batch,
            },
        },
        stems: a.stems,
        format: a.format,
        normalize: a.normalize,
        out_dir: a.out.clone(),
        session,
        vram_cap: a.vram_limit_gb.map(|gb| (gb * 1024.0 * 1024.0 * 1024.0) as u64),
    };
    let rt = Arc::new(Runtime::beside_exe().context("starting ONNX Runtime")?);
    let mut separator = Separator::new(rt).with_fetcher(Arc::new(hub::Fetcher::from_env()));
    let count = a.inputs.len();
    let started = Instant::now();
    let results: Mutex<Vec<FileResult>> = Mutex::new(Vec::with_capacity(a.inputs.len()));
    let last_pct = Mutex::new(usize::MAX);
    let vram_peak = AtomicU64::new(0);
    let plans: Mutex<Vec<PlanReport>> = Mutex::new(Vec::new());
    let loading: Mutex<Option<PathBuf>> = Mutex::new(None);
    separator.run_queue(&job, &Inputs::new(&a.inputs), &|e| match e {
        QueueEvent::File { file } => eprintln!("[{}/{count}] {}", file + 1, a.inputs[file].display()),
        QueueEvent::Engine { event, .. } => {
            match &event {
                Event::Vram { usage, .. } if *usage > vram_peak.fetch_max(*usage, Ordering::Relaxed) => {
                    eprintln!("VRAM peak {}", gib(*usage));
                }
                Event::LoadingModel { model } => *loading.lock().expect("loading lock") = Some(model.clone()),
                &Event::Planned { estimate, budget, runs_per_chunk, batch } => {
                    let model = loading.lock().expect("loading lock").clone().unwrap_or_default();
                    plans.lock().expect("plans lock").push(PlanReport { model, estimate, budget, runs_per_chunk, batch });
                }
                _ => {}
            }
            report(event, &mut last_pct.lock().expect("progress lock"))
        }
        QueueEvent::FileDone { result, .. } => results.lock().expect("results lock").push(result),
    })
    .map_err(|e| {
        if gpu_safety::is_unproven(&e) {
            e.context("prove each graph on this backend first: `sabitori-cli probe --prove <graph> --backend <backend>`, one graph per process (onboard.ps1 does this)")
        } else if gpu_safety::is_gpu_fault(&e) {
            e.context("GPU work stopped: see `sabitori-cli gpu-safety`")
        } else {
            e
        }
    })?;
    let files = results.into_inner().expect("results lock");
    let vram_peak = Some(vram_peak.into_inner()).filter(|&p| p > 0);
    let plans = plans.into_inner().expect("plans lock");
    let report = SeparateReport { recipe, chain, backend: a.backend, files, seconds: started.elapsed().as_secs_f64(), vram_peak, plans };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        for f in &report.files {
            println!(
                "{}: {:.1} s of audio in {:.2} s ({:.1}x realtime)",
                f.input.display(),
                f.audio_seconds,
                f.seconds,
                f.audio_seconds / f.seconds
            );
            for s in &f.stems {
                println!("  {:<14} {}", s.stem, s.path.display());
            }
        }
        println!("total {:.2} s (model loads included)", report.seconds);
        if let Some(p) = report.vram_peak {
            println!("peak VRAM {}", gib(p));
        }
    }
    Ok(true)
}

/// Progress on stderr: one line per stage, an updating percentage while separating.
fn report(e: Event, last_pct: &mut usize) {
    match e {
        Event::LoadingModel { model } => eprintln!("loading {}", model.display()),
        Event::Decoding { input } => eprintln!("decoding {}", input.display()),
        Event::Step { model, role, .. } => {
            *last_pct = usize::MAX;
            eprintln!("{role:?}: {}", model.display())
        }
        Event::Separating { done, total, .. } => {
            let pct = done * 100 / total.max(1);
            if pct != *last_pct {
                *last_pct = pct;
                eprint!("\rseparating {pct:>3}% ({done}/{total})");
                if done == total {
                    eprintln!();
                }
                let _ = std::io::stderr().flush();
            }
        }
        // The writer runs alongside the next file's separation.
        Event::Writing { path } => eprintln!("writing {}", path.display()),
        Event::Downloading { model, done, total } => {
            eprint!("\rdownloading {}: {} / {}   ", model.display(), gib(done), gib(total));
            if done == total {
                eprintln!();
            }
            let _ = std::io::stderr().flush();
        }
        Event::Planned { estimate, budget, runs_per_chunk, batch } => {
            let batch = batch.map(|b| format!("batch {b}, ")).unwrap_or_default();
            eprintln!("plan: {batch}{runs_per_chunk} runs per chunk, memory bound {} of {} available", gib(estimate), gib(budget))
        }
        // New peaks are printed by the caller; the maximum goes into `vramPeak`.
        Event::Vram { .. } => {}
    }
}

#[derive(Args)]
pub struct CompareArgs {
    /// Reference audio (e.g. the Python reference's stem).
    reference: PathBuf,
    /// Audio to score against it.
    estimate: PathBuf,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CompareReport {
    /// Samples compared per channel (the shorter file's length).
    samples: usize,
    length_difference: i64,
    /// Signal-to-distortion ratio per channel, dB (∞ when identical).
    sdr_db: Vec<f64>,
    max_abs_diff: f32,
}

/// SDR and peak difference between two decoded files at the same sample rate.
pub fn compare(json: bool, a: CompareArgs) -> Result<bool> {
    let r = audio::decode(&a.reference)?;
    let e = audio::decode(&a.estimate)?;
    if r.sample_rate != e.sample_rate || r.channels.len() != e.channels.len() {
        bail!("format mismatch: {} Hz × {} vs {} Hz × {}", r.sample_rate, r.channels.len(), e.sample_rate, e.channels.len());
    }
    let n = r.channels[0].len().min(e.channels[0].len());
    let mut sdr_db = Vec::with_capacity(r.channels.len());
    let mut max_abs_diff = 0.0f32;
    for (rc, ec) in r.channels.iter().zip(&e.channels) {
        let (mut sig, mut err) = (0.0f64, 0.0f64);
        for (&x, &y) in rc[..n].iter().zip(&ec[..n]) {
            sig += (x as f64).powi(2);
            err += (x as f64 - y as f64).powi(2);
            max_abs_diff = max_abs_diff.max((x - y).abs());
        }
        sdr_db.push(10.0 * (sig / err).log10());
    }
    let report =
        CompareReport { samples: n, length_difference: e.channels[0].len() as i64 - r.channels[0].len() as i64, sdr_db, max_abs_diff };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "{} samples (length difference {}), SDR {} dB, max |diff| {:.3e}",
            report.samples,
            report.length_difference,
            report.sdr_db.iter().map(|d| format!("{d:.2}")).collect::<Vec<_>>().join(" / "),
            report.max_abs_diff
        );
    }
    Ok(true)
}
