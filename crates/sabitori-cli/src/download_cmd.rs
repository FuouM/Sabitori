//! `download`: lists the hub's models and downloads their exports into the models dir.
//! `export-files`: an export's graph files and the backends that run each.

use std::{
    io::Write,
    path::Path,
    time::{Duration, Instant},
};

use anyhow::{Result, bail, ensure};
use clap::Args;
use sabitori_core::{
    catalog,
    hub::{self, Hub, HubExport, HubModel, Progress},
};
use serde::Serialize;
use yojin::{guard::gib, runtime::Backend};

#[derive(Args)]
pub struct DownloadArgs {
    /// Models to download, by name as `--list` shows it.
    #[arg(conflicts_with_all = ["list", "all"])]
    names: Vec<String>,
    /// List the hub's models with their exports and installed state.
    #[arg(long, conflicts_with = "all")]
    list: bool,
    /// Download this export of each named model (MDX-C segment, VR window, Apollo chunk seconds;
    /// 256: the deverb/denoise chain's window of UVR-DeEcho-DeReverb / UVR-DeNoise-Lite). Default:
    /// the export the catalog runs.
    #[arg(long, conflicts_with_all = ["list", "all"])]
    variant: Option<usize>,
    /// Download the default export of every model on the hub.
    #[arg(long)]
    all: bool,
    /// Only the graphs this backend may run (directml, webgpu, cpu). Default: every backend's.
    /// A job fetches what its plan runs when it is missing, so this can be left to `separate`.
    #[arg(long, value_parser = super::parse_backend, conflicts_with = "list")]
    backend: Option<Backend>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
enum Status {
    Downloaded,
    /// Already installed: nothing fetched.
    Installed,
    Failed,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Downloaded<'a> {
    name: &'a str,
    dir: &'a str,
    variant: usize,
    size: u64,
    status: Status,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

pub fn download(json: bool, a: DownloadArgs) -> Result<bool> {
    ensure!(a.list || a.all || !a.names.is_empty(), "name the models to download, or pass --list or --all");
    let hub = Hub::from_env();
    let models_dir = catalog::models_dir()?;
    if !json {
        eprintln!("hub: {}", hub.base());
    }
    let index = hub.fetch_index()?;
    if a.list {
        list(json, hub.base(), index.models, &models_dir)?;
        return Ok(true);
    }
    let picked: Vec<(&HubModel, &HubExport)> = if a.all {
        index.models.iter().filter_map(|m| m.default_export().map(|e| (m, e))).collect()
    } else {
        a.names.iter().map(|name| pick(&index.models, name, a.variant)).collect::<Result<_>>()?
    };
    let select = |f: &hub::HubFile| a.backend.is_none_or(|b| f.used_by(b));
    let mut results = Vec::with_capacity(picked.len());
    for (i, (m, e)) in picked.iter().enumerate() {
        let label = format!("{} ({}, variant {})", m.name, e.dir, e.variant);
        let installed = hub::installed(e, &models_dir);
        let missing: u64 =
            e.files.iter().filter(|f| select(f) && (!installed || !models_dir.join(&e.dir).join(&f.path).is_file())).map(|f| f.size).sum();
        let (status, error) = if missing == 0 {
            eprintln!("[{}/{}] {label}: installed", i + 1, picked.len());
            (Status::Installed, None)
        } else {
            eprintln!("[{}/{}] {label}: {}", i + 1, picked.len(), gib(missing));
            match hub.download(e, &models_dir, &select, progress_printer(), &|| false) {
                Ok(()) => {
                    eprintln!("\r  done{:32}", "");
                    (Status::Downloaded, None)
                }
                Err(err) => {
                    eprintln!("\r  failed: {err:#}");
                    (Status::Failed, Some(format!("{err:#}")))
                }
            }
        };
        results.push(Downloaded { name: &m.name, dir: &e.dir, variant: e.variant, size: e.size, status, error });
    }
    let ok = results.iter().all(|r| r.error.is_none());
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({ "hub": hub.base(), "modelsDir": models_dir, "exports": results }))?
        );
    }
    Ok(ok)
}

/// Prints the graph files of the export in `dir` with the backends that may run each
/// ([`catalog::export_files`]); `publish_hf.py` writes them into the hub index.
pub fn export_files(json: bool, dir: &Path) -> Result<bool> {
    let files = catalog::export_files(dir)?;
    if json {
        let files: Vec<_> = files.iter().map(|(path, backends)| serde_json::json!({ "path": path, "backends": backends })).collect();
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "dir": dir, "files": files }))?);
        return Ok(true);
    }
    for (path, backends) in &files {
        let names: Vec<&str> = backends.iter().map(|b| b.id()).collect();
        println!("{path}  {}", names.join(", "));
    }
    Ok(true)
}

/// `name`'s export: `variant`, else the one the catalog runs. Names match case-insensitively.
fn pick<'a>(models: &'a [HubModel], name: &str, variant: Option<usize>) -> Result<(&'a HubModel, &'a HubExport)> {
    let Some(m) = models.iter().find(|m| m.name.eq_ignore_ascii_case(name)) else {
        bail!("the hub has no model named {name:?} (see download --list)");
    };
    let export = match variant {
        Some(v) => m.export(v),
        None => m.default_export(),
    };
    let Some(e) = export else {
        let have: Vec<String> = m.exports.iter().map(|e| e.variant.to_string()).collect();
        bail!("{}: no export {} on the hub (variants: {})", m.name, variant.map_or("to run".into(), |v| format!("{v}")), have.join(", "));
    };
    Ok((m, e))
}

/// Prints `done / total` to stderr at most every 200 ms, on one line.
fn progress_printer() -> impl FnMut(Progress) {
    let mut last: Option<Instant> = None;
    move |p: Progress| {
        if p.done < p.total && last.is_some_and(|t| t.elapsed() < Duration::from_millis(200)) {
            return;
        }
        last = Some(Instant::now());
        let pct = if p.total == 0 { 100.0 } else { p.done as f64 * 100.0 / p.total as f64 };
        eprint!("\r  {} / {} ({pct:.0}%)   ", gib(p.done), gib(p.total));
        let _ = std::io::stderr().flush();
    }
}

fn list(json: bool, base: &str, models: Vec<HubModel>, models_dir: &std::path::Path) -> Result<()> {
    let listed = hub::listing(models, models_dir);
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "hub": base, "modelsDir": models_dir, "models": listed }))?);
        return Ok(());
    }
    let mut family = None;
    for m in &listed {
        if family != Some(m.family) {
            family = Some(m.family);
            println!("{}", m.family.label());
        }
        println!("  {}  [{}]  by {}  license: {}", m.name, m.model_type.as_deref().unwrap_or("-"), m.author, m.license);
        for e in &m.exports {
            let mark = match (e.installed, e.missing == hub::BackendBytes::default()) {
                (false, _) => "-",
                (true, true) => "installed",
                (true, false) => "installed (graphs fetched when used)",
            };
            let default = if e.default { " (default)" } else { "" };
            let s = e.sizes;
            println!(
                "    variant {:<5} {:>9}  (DirectML {}, WebGPU {}, CPU {})  {mark}{default}",
                e.variant,
                gib(e.size),
                gib(s.directml),
                gib(s.webgpu),
                gib(s.cpu)
            );
        }
    }
    Ok(())
}
