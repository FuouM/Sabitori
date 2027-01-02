//! `sabitori-cli`: the scriptable surface. With `--json`, every command prints
//! exactly one JSON document to stdout; human text and logs go to stderr. A
//! failed command exits non-zero.

mod download_cmd;
mod separate_cmd;

use std::{path::PathBuf, process::ExitCode};

use anyhow::{Context, Result, anyhow, bail};
use clap::{Args, Parser, Subcommand};
use sabitori_core::{catalog, gpu_safety, update};
use serde::Serialize;
use yojin::{
    calibrate::calibrate,
    guard::gib,
    probe::{ProbeIo, ProbeReport, probe},
    runtime::{Backend, EpDevice, Runtime, SessionConfig, default_cpu_threads},
    safety::{Ledger, Policy, Proofs, utc},
};

#[derive(Parser)]
#[command(name = "sabitori-cli", version, about)]
struct Cli {
    /// Print one JSON document to stdout instead of text.
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List execution-provider devices and GPU adapters with their VRAM.
    Backends,
    /// Load a model on each backend and run it on zeros: a first run, then timed warm runs.
    Probe {
        model: PathBuf,
        /// Backends to try (repeatable): directml, webgpu, cpu. Default: all.
        #[arg(long = "backend", value_parser = parse_backend)]
        backends: Vec<Backend>,
        #[command(flatten)]
        session: SessionArgs,
        /// Pin a free input dimension: NAME=SIZE (repeatable).
        #[arg(long = "dim", value_parser = parse_dim)]
        dims: Vec<(String, i64)>,
        /// Feed an input from a raw little-endian f32 file: NAME=PATH (repeatable; others get zeros).
        #[arg(long = "feed", value_parser = parse_feed)]
        feeds: Vec<(String, PathBuf)>,
        /// Write every output to DIR as `<backend>_<name>.f32` plus `<backend>_shapes.json`.
        #[arg(long)]
        dump: Option<PathBuf>,
        /// Timed warm runs after the first; the median and the fastest are reported.
        #[arg(long, default_value_t = 1)]
        runs: usize,
        /// GPU backends: run the graph even when no proof says it runs there (its first run may hang
        /// the GPU; prove one graph per process). A run that ends records a proof in the models dir's
        /// GPU safety ledger.
        #[arg(long)]
        prove: bool,
    },
    /// Measure a model's memory pool factor: load and run it (guarded, one session at a time)
    /// at every combination of the given dimension sizes; peak VRAM (GPU) or private commit
    /// (CPU) against the graph's static peak live memory.
    Calibrate {
        model: PathBuf,
        /// Backend to measure: directml, webgpu or cpu.
        #[arg(long, value_parser = parse_backend)]
        backend: Backend,
        #[command(flatten)]
        session: SessionArgs,
        /// Sizes of a free input dimension: NAME=A,B,C (repeatable; every combination is a point).
        #[arg(long = "dim", value_parser = parse_dim_sizes, required = true)]
        dims: Vec<(String, Vec<i64>)>,
    },
    /// GPU safety ledger of the models dir: the lockout, faults, first runs in progress and the
    /// proofs recorded on this machine. A GPU backend runs only graphs proven on it; the first GPU
    /// fault locks GPU work until it is cleared here.
    GpuSafety {
        /// Clear the lockout (after checking the GPU; a reboot may be needed after a driver reset).
        #[arg(long)]
        clear: bool,
        /// Also forget the recorded faults.
        #[arg(long, requires = "clear")]
        clear_faults: bool,
        #[command(subcommand)]
        action: Option<GpuSafetyAction>,
    },
    /// Separate audio files into stems: one model or an ensemble, with UVR's secondary models,
    /// vocal splitter, deverb and denoise model.
    Separate(Box<separate_cmd::SeparateArgs>),
    /// Score an audio file against a reference: SDR per channel and peak difference.
    Compare(separate_cmd::CompareArgs),
    /// List the models in the models dir (SABITORI_MODELS_DIR, else `models/` next to the exe).
    Models,
    /// List the models on the hub (Hugging Face FuouM/Sabitori_UVR, or SABITORI_HUB_URL) or download them into the models dir.
    Download(download_cmd::DownloadArgs),
    /// List an export folder's graph files with the backends that may run each (the hub index's
    /// `backends` per file).
    ExportFiles {
        /// The export folder (holding manifest.json).
        dir: PathBuf,
    },
    /// Update this portable folder to the latest GitHub release: only the files that changed are
    /// downloaded (SABITORI_UPDATE_URL overrides the release URL). Restart the app afterwards.
    Update {
        /// Only report what an update would download.
        #[arg(long)]
        check: bool,
    },
    /// Write update.json for a portable folder (release builds), signed when SABITORI_UPDATE_KEY
    /// holds the release key.
    #[command(hide = true)]
    UpdateManifest {
        dir: PathBuf,
        #[arg(long)]
        version: String,
        /// The release's portable zip of DIR: the release copy of update.json names it.
        #[arg(long, requires = "out")]
        archive: Option<PathBuf>,
        /// Folder to write update.json(.sig) to (default: DIR).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Make a new release signing key: the private seed goes to FILE, the public key to stdout.
    #[command(hide = true)]
    UpdateKeygen {
        #[arg(long)]
        out: PathBuf,
    },
    /// Package UVR MDX-Net models into the models dir (`<name>-mdx/`: the .onnx copied as is plus a
    /// manifest with UVR's model data for it).
    PackageMdx {
        /// UVR MDX-Net .onnx files, or model names in the UVR folder's MDX_Net_Models. None: every
        /// .onnx of the UVR folder.
        models: Vec<String>,
        /// UVR install folder. Default: SABITORI_UVR_DIR.
        #[arg(long)]
        uvr_dir: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum GpuSafetyAction {
    /// Write the proofs recorded on this machine to FILE (a contribution for the published exports).
    Export {
        #[arg(long)]
        out: PathBuf,
    },
    /// Add the proofs of FILE (a contribution) to the `gpu-proofs.json` of every export holding a
    /// graph they prove (matched by sha256).
    Merge {
        file: PathBuf,
        /// Models dir to merge into. Default: the models dir.
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// Add this machine's proofs of the graphs in the export folder DIR to its `gpu-proofs.json`.
    Ship { dir: PathBuf },
    /// Forget the proofs of graphs (e.g. one recorded by a run during which the GPU failed
    /// unnoticed): they go from this machine's ledger and from the `gpu-proofs.json` of every
    /// export in the models dir and of the named folders. Those graphs need a new proof to run on
    /// a GPU backend.
    Forget {
        /// Export folders (every .onnx in them), .onnx files or graph sha256s.
        #[arg(required = true)]
        targets: Vec<String>,
    },
    /// Prove export folders' graphs on GPU backends on this machine: each graph not yet proven on
    /// this adapter runs in its own guarded `probe --prove` process (its first run may hang the
    /// GPU). Stops at the first GPU fault or lockout. Each export then ships the proofs of its
    /// graphs in its `gpu-proofs.json`.
    Prove {
        /// Export folders.
        #[arg(required_unless_present = "all")]
        dirs: Vec<PathBuf>,
        /// Every export in the models dir.
        #[arg(long, conflicts_with = "dirs")]
        all: bool,
        /// GPU backends to prove (repeatable): directml, webgpu. Default: both.
        #[arg(long = "backend", value_parser = parse_backend)]
        backends: Vec<Backend>,
        /// GPU adapter index.
        #[arg(long, default_value_t = 0)]
        adapter: u32,
        /// Seconds one probe may take; a probe past it is killed, which locks GPU work (its first
        /// run did not end).
        #[arg(long, default_value_t = 300)]
        timeout: u64,
    },
}

/// Session options shared by `probe` and `calibrate`.
#[derive(Args)]
struct SessionArgs {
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
}

impl SessionArgs {
    fn config(&self, backend: Backend) -> Result<SessionConfig> {
        let mut session = SessionConfig::new(backend);
        session.adapter = self.adapter;
        session.cpu_threads = self.threads;
        session.dml_graph_fusion = !self.no_fusion;
        session.webgpu_vulkan = self.vulkan;
        session.safety = Some(gpu_safety::safety(Policy::Proven)?);
        Ok(session)
    }
}

fn parse_backend(s: &str) -> Result<Backend, String> {
    s.parse().map_err(|e: anyhow::Error| e.to_string())
}

fn parse_feed(s: &str) -> Result<(String, PathBuf), String> {
    let (name, path) = s.split_once('=').ok_or("expected NAME=PATH")?;
    Ok((name.to_owned(), PathBuf::from(path)))
}

fn parse_dim(s: &str) -> Result<(String, i64), String> {
    let (name, size) = s.split_once('=').ok_or("expected NAME=SIZE")?;
    let size = size.parse().map_err(|_| format!("bad size in {s:?}"))?;
    Ok((name.to_owned(), size))
}

fn parse_dim_sizes(s: &str) -> Result<(String, Vec<i64>), String> {
    let (name, sizes) = s.split_once('=').ok_or("expected NAME=A,B,C")?;
    let sizes = sizes.split(',').map(|v| v.trim().parse().map_err(|_| format!("bad size in {s:?}"))).collect::<Result<_, _>>()?;
    Ok((name.to_owned(), sizes))
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let json = cli.json;
    match run(cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            if json {
                println!(
                    "{}",
                    serde_json::json!({
                        "error": format!("{e:#}"),
                        "gpuFault": gpu_safety::is_gpu_fault(&e),
                        "unproven": gpu_safety::is_unproven(&e),
                    })
                );
            } else {
                eprintln!("error: {e:#}");
            }
            ExitCode::FAILURE
        }
    }
}

/// `Ok(false)`: the command ran but reported a failure (e.g. a backend failed).
fn run(cli: Cli) -> Result<bool> {
    match cli.command {
        Command::Backends => backends(cli.json),
        Command::Probe { model, backends, session, dims, feeds, dump, runs, prove } => {
            let backends = if backends.is_empty() { Backend::ALL.to_vec() } else { backends };
            let mut session = session.config(Backend::Cpu)?;
            session.dimension_overrides = dims;
            // A graph of an export folder: the folder's shipped proofs count.
            if let Some(dir) = model.parent() {
                session = gpu_safety::for_export(&session, dir)?;
            }
            probe_cmd(cli.json, &model, &backends, &session, &ProbeIo { feeds, dump, runs, prove })
        }
        Command::Calibrate { model, backend, session, dims } => {
            // Every combination of the sizes, the last dimension varying fastest.
            let points = dims.iter().fold(vec![Vec::new()], |points: Vec<Vec<(String, i64)>>, (name, sizes)| {
                points
                    .iter()
                    .flat_map(|p| {
                        sizes.iter().map(move |&size| {
                            let mut point = p.clone();
                            point.push((name.clone(), size));
                            point
                        })
                    })
                    .collect()
            });
            let mut cfg = session.config(backend)?;
            if let Some(dir) = model.parent() {
                cfg = gpu_safety::for_export(&cfg, dir)?;
            }
            calibrate_cmd(cli.json, &model, &cfg, &points)
        }
        Command::GpuSafety { clear, clear_faults, action } => gpu_safety_cmd(cli.json, clear, clear_faults, action),
        Command::Separate(a) => separate_cmd::separate(cli.json, *a),
        Command::Compare(a) => separate_cmd::compare(cli.json, a),
        Command::Models => models_cmd(cli.json),
        Command::Download(a) => download_cmd::download(cli.json, a),
        Command::ExportFiles { dir } => download_cmd::export_files(cli.json, &dir),
        Command::Update { check } => update_cmd(cli.json, check),
        Command::UpdateManifest { dir, version, archive, out } => {
            let key = std::env::var(update::KEY_ENV).ok().filter(|k| !k.trim().is_empty());
            let out = out.unwrap_or_else(|| dir.clone());
            let m = update::write_release(&dir, &version, archive.as_deref(), &out, key.as_deref())?;
            let signed = if key.is_some() { "signed" } else { "unsigned: no SABITORI_UPDATE_KEY" };
            eprintln!("{}: {} files, version {version}, {signed}", out.join(update::MANIFEST).display(), m.files.len());
            Ok(true)
        }
        Command::UpdateKeygen { out } => {
            anyhow::ensure!(!out.exists(), "{} exists; refusing to overwrite a key", out.display());
            let (key, public) = update::keygen()?;
            std::fs::write(&out, key)?;
            println!("{public}");
            Ok(true)
        }
        Command::PackageMdx { models, uvr_dir } => package_mdx_cmd(cli.json, &models, uvr_dir.or_else(catalog::uvr_dir_from_env)),
    }
}

fn gpu_safety_cmd(json: bool, clear: bool, clear_faults: bool, action: Option<GpuSafetyAction>) -> Result<bool> {
    let ledger = gpu_safety::ledger()?;
    match action {
        Some(GpuSafetyAction::Export { out }) => {
            let proofs = ledger.local_proofs()?;
            proofs.write(&out)?;
            eprintln!("{} proof(s) written to {}", proofs.proofs.len(), out.display());
            if json {
                println!("{}", serde_json::json!({ "out": out, "proofs": proofs.proofs.len() }));
            }
            return Ok(true);
        }
        Some(GpuSafetyAction::Merge { file, models_dir }) => {
            anyhow::ensure!(file.is_file(), "{} not found", file.display());
            let proofs = Proofs::read(&file)?;
            let models_dir = match models_dir {
                Some(d) => d,
                None => catalog::models_dir()?,
            };
            let ledger = Ledger::new(models_dir.join(gpu_safety::LEDGER));
            let merged = gpu_safety::ship_all(&ledger, &models_dir, &proofs.proofs)?;
            report_shipped(json, &merged)?;
            return Ok(true);
        }
        Some(GpuSafetyAction::Ship { dir }) => {
            let added = gpu_safety::ship(&ledger, &dir, &ledger.local_proofs()?.proofs)?;
            report_shipped(json, &[(dir, added)])?;
            return Ok(true);
        }
        Some(GpuSafetyAction::Forget { targets }) => {
            let f = gpu_safety::forget(&ledger, &catalog::models_dir()?, &targets)?;
            eprintln!("{} graph(s): {} proof(s) forgotten in {}", f.graphs.len(), f.local, ledger.path().display());
            for (dir, n) in &f.shipped {
                eprintln!("{}: {n} proof(s) forgotten in {}", dir.display(), gpu_safety::PROOFS);
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&f)?);
            }
            return Ok(true);
        }
        Some(GpuSafetyAction::Prove { dirs, all, backends, adapter, timeout }) => {
            let dirs = if all { gpu_safety::exports(&catalog::models_dir()?)? } else { dirs };
            let backends = if backends.is_empty() { vec![Backend::Directml, Backend::Webgpu] } else { backends };
            anyhow::ensure!(!backends.contains(&Backend::Cpu), "the CPU backend needs no proof");
            return prove_cmd(json, &ledger, &dirs, &backends, adapter, std::time::Duration::from_secs(timeout));
        }
        None => {}
    }
    if clear {
        ledger.clear(true, clear_faults)?;
        eprintln!("GPU lockout cleared{}", if clear_faults { ", faults forgotten" } else { "" });
    }
    let state = ledger.state()?;
    if json {
        println!("{}", serde_json::to_string_pretty(&state)?);
        return Ok(true);
    }
    println!("ledger: {}", state.path.display());
    match &state.lockout {
        Some(f) => println!("LOCKED: {f}\n  clear with `sabitori-cli gpu-safety --clear` once the GPU works again"),
        None => println!("no lockout"),
    }
    for f in &state.faults {
        println!("  fault: {f}");
    }
    for p in &state.pending {
        println!("  first run in progress: {} on {} (process {}, since {})", p.file, p.backend, p.pid, utc(p.time));
    }
    println!("{} proof(s) recorded on this machine", state.proofs.len());
    Ok(true)
}

/// One graph of `gpu-safety prove`.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ProveOutcome {
    export: PathBuf,
    graph: String,
    backend: Backend,
    /// `proven` (a proof from this adapter existed), `proved`, or `failed`.
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

/// `gpu-safety prove`: one `probe --prove` process per unproven graph; stops at the first lockout.
fn prove_cmd(
    json: bool,
    ledger: &Ledger,
    dirs: &[PathBuf],
    backends: &[Backend],
    adapter: u32,
    timeout: std::time::Duration,
) -> Result<bool> {
    let rt = Runtime::beside_exe().context("starting ONNX Runtime")?;
    let exe = std::env::current_exe().context("locating sabitori-cli")?;
    let mut outcomes: Vec<ProveOutcome> = Vec::new();
    let mut shipped = Vec::new();
    let mut stopped = None;
    'exports: for dir in dirs {
        let proofs = Proofs::read(&dir.join(gpu_safety::PROOFS))?.proofs;
        for &backend in backends {
            let mut cfg = SessionConfig::new(backend);
            cfg.adapter = adapter;
            let device = rt.device(&cfg)?;
            for g in gpu_safety::probe_graphs(dir, backend)? {
                if let Some(f) = ledger.state()?.lockout {
                    stopped = Some(f.to_string());
                    break 'exports;
                }
                let path = dir.join(&g.file);
                let sha = ledger.graph_hash(&path)?;
                let mut outcome = ProveOutcome { export: dir.clone(), graph: g.file.clone(), backend, status: "proven", error: None };
                if !ledger.proven_on(&proofs, &sha, backend, &device)? {
                    if !json {
                        eprintln!("proving {} on {backend}", path.display());
                    }
                    let mut argv: Vec<std::ffi::OsString> = vec![
                        "--json".into(),
                        "probe".into(),
                        "--prove".into(),
                        path.clone().into(),
                        "--backend".into(),
                        backend.id().into(),
                    ];
                    argv.extend(["--adapter".into(), adapter.to_string().into()]);
                    for (n, v) in &g.dims {
                        argv.extend(["--dim".into(), format!("{n}={v}").into()]);
                    }
                    if !g.dml_graph_fusion {
                        argv.push("--no-fusion".into());
                    }
                    let error = probe_process(&exe, &argv, timeout)?;
                    outcome.status = if error.is_none() { "proved" } else { "failed" };
                    outcome.error = error;
                }
                if !json {
                    eprintln!(
                        "  {:<8} {:<7} {}{}",
                        backend.label(),
                        outcome.status,
                        g.file,
                        outcome.error.as_deref().map_or(String::new(), |e| format!(": {e}"))
                    );
                }
                outcomes.push(outcome);
            }
        }
        shipped.push((dir.clone(), gpu_safety::ship(ledger, dir, &ledger.local_proofs()?.proofs)?));
    }
    // A probe that died or was killed during its first run becomes the lockout here.
    if stopped.is_none()
        && let Some(f) = ledger.state()?.lockout
    {
        stopped = Some(f.to_string());
    }
    let ok = stopped.is_none() && outcomes.iter().all(|o| o.status != "failed");
    if json {
        let shipped: Vec<_> = shipped.iter().map(|(dir, added)| serde_json::json!({ "dir": dir, "added": added })).collect();
        println!(
            "{}",
            serde_json::to_string_pretty(
                &serde_json::json!({ "results": outcomes, "shipped": shipped, "gpuFault": stopped.is_some(), "stopped": stopped })
            )?
        );
    } else {
        for (dir, added) in shipped.iter().filter(|(_, n)| *n > 0) {
            eprintln!("{}: {added} new proof(s) in {}", dir.display(), gpu_safety::PROOFS);
        }
        if let Some(s) = &stopped {
            eprintln!("STOPPED, GPU work is locked: {s}\n  clear with `sabitori-cli gpu-safety --clear` once the GPU works again");
        }
    }
    Ok(ok)
}

/// Runs `sabitori-cli <argv>` (a JSON probe of one graph on one backend) and returns its error,
/// `None` when the graph ran with finite outputs. Past `timeout` the process is killed.
fn probe_process(exe: &std::path::Path, argv: &[std::ffi::OsString], timeout: std::time::Duration) -> Result<Option<String>> {
    use std::{io::Read, process::Stdio};
    let mut child = std::process::Command::new(exe).args(argv).stdout(Stdio::piped()).stderr(Stdio::inherit()).spawn()?;
    let mut stdout = child.stdout.take().context("probe stdout")?;
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        stdout.read_to_string(&mut s).map(|_| s)
    });
    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait()? {
            break Some(status);
        }
        if std::time::Instant::now() >= deadline {
            child.kill()?;
            child.wait()?;
            break None;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    };
    let out = reader.join().map_err(|_| anyhow!("probe output reader panicked"))??;
    let Some(status) = status else { return Ok(Some(format!("killed after {} s", timeout.as_secs()))) };
    let report: serde_json::Value = match serde_json::from_str(&out) {
        Ok(v) => v,
        Err(_) => return Ok(Some(format!("probe exited with {status} without a report"))),
    };
    let result = &report["results"][0];
    Ok(if let Some(e) = report["error"].as_str().or(result["error"].as_str()) {
        Some(e.to_owned())
    } else if result["outputsFinite"].as_bool() == Some(true) {
        None
    } else {
        Some("non-finite output".to_owned())
    })
}

fn report_shipped(json: bool, shipped: &[(PathBuf, usize)]) -> Result<()> {
    if json {
        let list: Vec<_> = shipped.iter().map(|(dir, added)| serde_json::json!({ "dir": dir, "added": added })).collect();
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "exports": list }))?);
    } else if shipped.iter().all(|(_, n)| *n == 0) {
        eprintln!("no new proofs for these exports");
    } else {
        for (dir, added) in shipped.iter().filter(|(_, n)| *n > 0) {
            eprintln!("{}: {added} new proof(s) in {}", dir.display(), gpu_safety::PROOFS);
        }
    }
    Ok(())
}

fn update_cmd(json: bool, check_only: bool) -> Result<bool> {
    let dir = update::app_dir()?;
    update::cleanup(&dir);
    let updater = update::Updater::from_env();
    let plan = updater.check(&dir)?;
    if json && check_only {
        println!("{}", serde_json::to_string_pretty(&plan)?);
        return Ok(true);
    }
    if !plan.newer {
        eprintln!("up to date: {} (latest release {})", plan.current, plan.latest);
        return Ok(true);
    }
    eprintln!("{} -> {}: {} files, {}", plan.current, plan.latest, plan.files.len(), gib(plan.bytes));
    for f in &plan.files {
        eprintln!("  {}", f.path);
    }
    if check_only {
        return Ok(true);
    }
    let mut last = std::time::Instant::now();
    updater.download(
        &plan,
        &dir,
        |p| {
            if p.done == p.total || last.elapsed().as_millis() >= 200 {
                last = std::time::Instant::now();
                eprint!("\r  {} / {}   ", gib(p.done), gib(p.total));
            }
        },
        &|| false,
    )?;
    eprintln!();
    update::apply(&plan, &dir)?;
    eprintln!("updated to {}; restart the app if it is running", plan.latest);
    if json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    }
    Ok(true)
}

fn models_cmd(json: bool) -> Result<bool> {
    let dir = catalog::models_dir()?;
    let models = catalog::scan(&dir)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "modelsDir": dir, "models": models }))?);
        return Ok(true);
    }
    println!("models dir: {}", dir.display());
    for m in &models {
        // MDX-Net has one package, nothing to pick between.
        let variants = if m.family == catalog::Family::MdxNet {
            String::new()
        } else {
            let list: Vec<String> =
                m.converted.iter().map(|c| format!("{}{}", c.dim_t, if Some(&c.dir) == m.run_path.as_ref() { "*" } else { "" })).collect();
            format!(" [{}]", list.join(", "))
        };
        let stems = m.converted.first().map(|c| c.stems.join("/")).unwrap_or_default();
        println!("  {:<26} {}  {stems}{variants}", m.family.label(), m.name);
    }
    if models.is_empty() {
        println!("  (no models: package MDX-Net models with `sabitori-cli package-mdx`, convert others with tools/convert*.py)");
    }
    Ok(true)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Packaged {
    model: PathBuf,
    #[serde(skip_serializing_if = "Option::is_none")]
    dir: Option<PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

/// Packages each MDX-Net model; fails (exit non-zero) when any of them failed.
fn package_mdx_cmd(json: bool, models: &[String], uvr_dir: Option<PathBuf>) -> Result<bool> {
    let uvr_models = uvr_dir.as_ref().map(|d| d.join("models").join("MDX_Net_Models"));
    let files: Vec<PathBuf> = if models.is_empty() {
        let Some(dir) = &uvr_models else {
            bail!("name .onnx files, or pass --uvr-dir (or set {}) to package every MDX-Net model", catalog::UVR_DIR_ENV)
        };
        let mut files = Vec::new();
        for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let path = entry?.path();
            if path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
                files.push(path);
            }
        }
        files.sort();
        files
    } else {
        models
            .iter()
            .map(|m| {
                let path = PathBuf::from(m);
                match &uvr_models {
                    _ if path.is_file() => Ok(path),
                    Some(dir) if dir.join(format!("{m}.onnx")).is_file() => Ok(dir.join(format!("{m}.onnx"))),
                    _ => Err(anyhow!(
                        "{m} is not a file{}",
                        uvr_models.as_ref().map_or(String::new(), |d| format!(" nor a model in {}", d.display()))
                    )),
                }
            })
            .collect::<Result<_>>()?
    };
    let models_dir = catalog::models_dir()?;
    let mut out = Vec::with_capacity(files.len());
    for model in files {
        let r = catalog::package_mdx(&model, &models_dir);
        if !json {
            match &r {
                Ok(dir) => eprintln!("{} -> {}", model.display(), dir.display()),
                Err(e) => eprintln!("{}: FAILED {e:#}", model.display()),
            }
        }
        let (dir, error) = match r {
            Ok(d) => (Some(d), None),
            Err(e) => (None, Some(format!("{e:#}"))),
        };
        out.push(Packaged { model, dir, error });
    }
    let ok = out.iter().all(|p| p.error.is_none());
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "modelsDir": models_dir, "packaged": out }))?);
    }
    Ok(ok)
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct BackendsReport {
    runtime_dir: PathBuf,
    ep_devices: Vec<EpDevice>,
    #[cfg(windows)]
    adapters: Vec<AdapterReport>,
}

#[cfg(windows)]
#[derive(Serialize)]
struct AdapterReport {
    #[serde(flatten)]
    info: yojin::gpu::AdapterInfo,
    vram: yojin::gpu::VramState,
}

fn backends(json: bool) -> Result<bool> {
    let rt = Runtime::beside_exe()?;
    #[cfg(windows)]
    let adapters = yojin::gpu::adapters()?
        .into_iter()
        .map(|info| {
            let vram = yojin::gpu::Gpu::open(info.index)?.state()?;
            Ok(AdapterReport { info, vram })
        })
        .collect::<Result<Vec<_>>>()?;
    let report = BackendsReport {
        runtime_dir: rt.dir().to_owned(),
        ep_devices: rt.devices(),
        #[cfg(windows)]
        adapters,
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(true);
    }
    println!("runtime: {}", report.runtime_dir.display());
    println!("execution-provider devices:");
    for d in &report.ep_devices {
        println!("  {:<28} {:<6} vendor={} id={}", d.ep, d.kind, d.vendor, d.device_id);
    }
    #[cfg(windows)]
    {
        println!("DXGI adapters:");
        for a in &report.adapters {
            println!(
                "  [{}] {}{} dedicated={} budget={} usage={}",
                a.info.index,
                a.info.name,
                if a.info.software { " (software)" } else { "" },
                gib(a.info.dedicated),
                gib(a.vram.budget),
                gib(a.vram.usage)
            );
        }
    }
    Ok(true)
}

#[derive(Serialize)]
#[serde(untagged)]
enum ProbeOutcome {
    Ok(ProbeReport),
    #[serde(rename_all = "camelCase")]
    Failed {
        backend: Backend,
        error: String,
        /// A lost GPU device or a lockout ([`gpu_safety::is_gpu_fault`]): no further GPU work.
        gpu_fault: bool,
        /// No proof admits the graph on this backend (probe with --prove).
        unproven: bool,
    },
}

/// Probes `model` on each backend, with `session`'s other settings.
fn probe_cmd(json: bool, model: &std::path::Path, backends: &[Backend], session: &SessionConfig, io: &ProbeIo) -> Result<bool> {
    if !model.is_file() {
        return Err(anyhow!("model not found: {}", model.display()));
    }
    let rt = Runtime::beside_exe().context("starting ONNX Runtime")?;
    let mut outcomes = Vec::with_capacity(backends.len());
    for &backend in backends {
        let mut cfg = session.clone();
        cfg.backend = backend;
        if !json {
            eprintln!("probing {backend}...");
        }
        outcomes.push(match probe(&rt, model, &cfg, io) {
            Ok(r) => ProbeOutcome::Ok(r),
            Err(e) => ProbeOutcome::Failed {
                backend,
                error: format!("{e:#}"),
                gpu_fault: gpu_safety::is_gpu_fault(&e),
                unproven: gpu_safety::is_unproven(&e),
            },
        });
    }
    let all_ok = outcomes.iter().all(|o| matches!(o, ProbeOutcome::Ok(r) if r.outputs_finite));
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "model": model, "results": outcomes }))?);
        return Ok(all_ok);
    }
    for o in &outcomes {
        match o {
            ProbeOutcome::Ok(r) => {
                println!(
                    "{:<8} ok   load {:>8.1} ms  first run {:>8.1} ms  run {:>8.1} ms (min {:.1}){}",
                    r.backend.label(),
                    r.load_ms,
                    r.first_run_ms,
                    r.run_ms,
                    r.run_ms_min,
                    if r.outputs_finite { "" } else { "  NON-FINITE OUTPUT" }
                );
                if let Some(a) = &r.advisory {
                    println!("         note: {a}");
                }
            }
            ProbeOutcome::Failed { backend, error, .. } => println!("{:<8} FAIL {error}", backend.label()),
        }
    }
    if let Some(ProbeOutcome::Ok(r)) = outcomes.iter().find(|o| matches!(o, ProbeOutcome::Ok(_))) {
        for (kind, list) in [("in ", &r.inputs), ("out", &r.outputs)] {
            for t in list {
                println!("  {kind} {} {} {:?}", t.name, t.dtype, t.shape);
            }
        }
    }
    Ok(all_ok)
}

/// Calibrates `model` on `cfg` at every point; fails (exit non-zero) when a
/// point stopped calibration early.
fn calibrate_cmd(json: bool, model: &std::path::Path, cfg: &SessionConfig, points: &[Vec<(String, i64)>]) -> Result<bool> {
    if !model.is_file() {
        return Err(anyhow!("model not found: {}", model.display()));
    }
    let rt = Runtime::beside_exe().context("starting ONNX Runtime")?;
    if !json {
        eprintln!("calibrating on {} at {} point(s)...", cfg.backend, points.len());
    }
    let r = calibrate(&rt, model, cfg, points)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&r)?);
        return Ok(r.error.is_none());
    }
    println!("{}: base {}, weights {}", r.backend.label(), gib(r.base), gib(r.weights));
    println!("  {:<28} {:>10} {:>10} {:>10} {:>8}", "point", "live", "baseline", "delta", "ratio");
    for p in &r.points {
        let dims = p.dims.iter().map(|(n, v)| format!("{n}={v}")).collect::<Vec<_>>().join(" ");
        println!("  {dims:<28} {:>10} {:>10} {:>10} {:>8.3}", gib(p.live), gib(p.baseline), gib(p.delta), p.ratio);
    }
    println!("{}", r.margin);
    if let Some(e) = &r.error {
        println!("stopped: {e}");
    }
    Ok(r.error.is_none())
}
