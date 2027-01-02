//! GPU safety ([`yojin::safety`]) in Sabitori: the ledger is
//! `<models dir>/.gpu-safety.json`; an export folder may ship proofs for its
//! graphs in `gpu-proofs.json`, which every load of that export passes to the
//! gate.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use yojin::{
    runtime::{Backend, SessionConfig},
    safety::{DeviceLost, GpuLockout, Ledger, Policy, Proof, Proofs, Safety, Unproven},
};

use crate::{catalog, mdx, mdxc, sam_audio, vr};

/// The ledger's file name in the models dir.
pub const LEDGER: &str = ".gpu-safety.json";

/// An export folder's shipped proofs.
pub const PROOFS: &str = "gpu-proofs.json";

/// The ledger of the models dir.
pub fn ledger() -> Result<Ledger> {
    Ok(Ledger::new(catalog::models_dir()?.join(LEDGER)))
}

/// The gate for a job's or a probe's sessions (shipped proofs come with each
/// export's load, [`for_export`]).
pub fn safety(policy: Policy) -> Result<Safety> {
    Ok(Safety { policy, ..Safety::new(ledger()?) })
}

/// `cfg` for the graphs of the export in `dir`: its shipped proofs join the gate.
pub fn for_export(cfg: &SessionConfig, dir: &Path) -> Result<SessionConfig> {
    let mut cfg = cfg.clone();
    if let Some(safety) = &mut cfg.safety {
        safety.shipped = Proofs::read(&dir.join(PROOFS))?.proofs.into();
    }
    Ok(cfg)
}

/// A graph of an export that a backend runs, as a probe loads it to prove it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProbeGraph {
    pub file: String,
    /// Free dimensions pinned small: a sliced stage's `rows`, a batch of 1.
    pub dims: Vec<(String, i64)>,
    /// DirectML graph fusion as the export's plan runs the graph.
    pub dml_graph_fusion: bool,
}

/// Rows a sliced stage is proven with: proofs do not depend on pinned sizes.
const PROBE_ROWS: usize = 8;

/// Every graph `backend` may run from the export in `dir` (its stages and each coarse plan for
/// that backend), once per graph and fusion setting.
pub fn probe_graphs(dir: &Path, backend: Backend) -> Result<Vec<ProbeGraph>> {
    let mut out: Vec<ProbeGraph> = Vec::new();
    let mut add = |g: ProbeGraph| {
        if !out.iter().any(|o| o.file == g.file && o.dml_graph_fusion == g.dml_graph_fusion) {
            out.push(g);
        }
    };
    if let Ok(p) = mdx::Package::read(dir) {
        add(ProbeGraph { file: p.onnx, dims: vec![(mdx::BATCH_DIM.to_owned(), 1)], dml_graph_fusion: true });
    } else if let Ok(m) = vr::Manifest::read(dir) {
        add(ProbeGraph { file: m.for_backend(backend).0.to_owned(), dims: vec![(vr::BATCH_DIM.to_owned(), 1)], dml_graph_fusion: true });
    } else if let Ok(m) = sam_audio::Manifest::read(dir) {
        if m.backends.contains(&backend) {
            m.probe_graphs().into_iter().for_each(add);
        }
    } else {
        let m = mdxc::Manifest::read(dir)?;
        let plans = m.plans.iter().filter(|p| p.backends.contains(&backend)).map(|p| (&p.stages, p.dml_graph_fusion));
        for (stages, fused) in std::iter::once((&m.stages, true)).chain(plans) {
            for s in stages {
                // The graph leaves a sliced stage's row axis free as dimension `rows` (mdxc's Stage dims).
                let dims = s.rows.as_ref().map(|r| vec![("rows".to_owned(), r.size.min(PROBE_ROWS) as i64)]).unwrap_or_default();
                add(ProbeGraph {
                    file: s.for_backend(backend).0.to_owned(),
                    dims,
                    dml_graph_fusion: (fused && !s.directml_unfused) || backend != Backend::Directml,
                });
            }
        }
    }
    Ok(out)
}

/// Every export folder in `models_dir`.
pub fn exports(models_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(models_dir).with_context(|| format!("reading {}", models_dir.display()))? {
        let dir = entry?.path();
        if dir.join(mdxc::MANIFEST).is_file() && !dir.to_string_lossy().ends_with(catalog::PARTIAL_SUFFIX) {
            out.push(dir);
        }
    }
    out.sort();
    Ok(out)
}

/// A job or probe stopped for GPU safety: a lost device or a lockout.
pub fn is_gpu_fault(e: &anyhow::Error) -> bool {
    e.is::<DeviceLost>() || e.is::<GpuLockout>()
}

/// A graph the gate refused because no proof admits it.
pub fn is_unproven(e: &anyhow::Error) -> bool {
    e.is::<Unproven>()
}

/// The sha256 of every `.onnx` file in `dir`.
fn graphs(ledger: &Ledger, dir: &Path) -> Result<Vec<String>> {
    let mut graphs = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        if path.is_file() && path.extension().is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
            graphs.push(ledger.graph_hash(&path)?);
        }
    }
    Ok(graphs)
}

/// Adds the proofs of `dir`'s graphs (by sha256) among `proofs` to its
/// `gpu-proofs.json`; returns how many were new.
pub fn ship(ledger: &Ledger, dir: &Path, proofs: &[Proof]) -> Result<usize> {
    let graphs = graphs(ledger, dir)?;
    let mine: Vec<Proof> = proofs.iter().filter(|p| graphs.contains(&p.graph)).cloned().collect();
    if mine.is_empty() {
        return Ok(0);
    }
    let file = dir.join(PROOFS);
    let mut shipped = Proofs::read(&file)?;
    let added = shipped.merge(mine);
    if added > 0 {
        shipped.write(&file)?;
    }
    Ok(added)
}

/// [`ship`] into every export of `models_dir`; returns the exports that
/// gained proofs, with the count.
pub fn ship_all(ledger: &Ledger, models_dir: &Path, proofs: &[Proof]) -> Result<Vec<(PathBuf, usize)>> {
    let mut out = Vec::new();
    for dir in exports(models_dir)? {
        let added = ship(ledger, &dir, proofs)?;
        if added > 0 {
            out.push((dir, added));
        }
    }
    Ok(out)
}

/// What [`forget`] dropped.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Forgotten {
    /// The graphs (sha256) whose proofs were dropped.
    pub graphs: Vec<String>,
    /// Proofs dropped from the ledger.
    pub local: usize,
    /// Proofs dropped from each `gpu-proofs.json` that held some.
    pub shipped: Vec<(PathBuf, usize)>,
}

/// Drops every proof of the graphs `targets` name: an export folder (its
/// `.onnx` files), a `.onnx` file, or a graph sha256. The proofs go from the
/// ledger and from the `gpu-proofs.json` of every export in `models_dir` and
/// of the named folders; those graphs then need a new proof to run on a GPU.
pub fn forget(ledger: &Ledger, models_dir: &Path, targets: &[String]) -> Result<Forgotten> {
    let mut graphs_of = Vec::new();
    let mut dirs = exports(models_dir)?;
    for t in targets {
        let path = Path::new(t);
        if path.is_dir() {
            graphs_of.extend(graphs(ledger, path)?);
            dirs.push(path.to_owned());
        } else if path.is_file() {
            graphs_of.push(ledger.graph_hash(path)?);
            dirs.extend(path.parent().map(Path::to_owned));
        } else if t.len() == 64 && t.bytes().all(|b| b.is_ascii_hexdigit()) {
            graphs_of.push(t.to_ascii_lowercase());
        } else {
            anyhow::bail!("{t}: not an export folder, a graph file or a graph sha256");
        }
    }
    graphs_of.sort();
    graphs_of.dedup();
    let local = ledger.forget(&graphs_of)?;
    // One visit per folder, however it was named.
    let mut seen = Vec::new();
    let mut shipped = Vec::new();
    for dir in dirs {
        let key = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if seen.contains(&key) {
            continue;
        }
        seen.push(key);
        let file = dir.join(PROOFS);
        let mut proofs = Proofs::read(&file)?;
        let dropped = proofs.forget(&graphs_of);
        if dropped > 0 {
            proofs.write(&file)?;
            shipped.push((dir, dropped));
        }
    }
    Ok(Forgotten { graphs: graphs_of, local, shipped })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use yojin::{runtime::Backend, safety::Device};

    use super::*;

    /// sha256 of `abc`, the graph file the tests write.
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

    fn proof(graph: &str) -> Proof {
        proof_on(graph, Backend::Directml)
    }

    fn proof_on(graph: &str, backend: Backend) -> Proof {
        Proof {
            graph: graph.into(),
            file: "stage0.onnx".into(),
            backend,
            device: Device { vendor_id: 0x10de, adapter: "RTX".into(), driver: "1.2.3.4".into() },
            ort: "rel-1.24.4".into(),
            dml_graph_fusion: true,
            webgpu_vulkan: false,
            dims: BTreeMap::new(),
            time: 1,
        }
    }

    /// A models dir under .scratch with one export holding `stage0.onnx` (`abc`).
    fn models(name: &str) -> (PathBuf, PathBuf) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.scratch").join(name);
        let _ = std::fs::remove_dir_all(&root);
        let export = root.join("model-t256");
        std::fs::create_dir_all(&export).unwrap();
        std::fs::write(export.join(crate::mdxc::MANIFEST), b"{}").unwrap();
        std::fs::write(export.join("stage0.onnx"), b"abc").unwrap();
        (root, export)
    }

    #[test]
    fn ship_adds_proofs_of_the_folders_graphs_once() {
        let (root, export) = models("gpu_safety_test");
        let ledger = Ledger::new(root.join(LEDGER));
        let proofs = [proof(ABC), proof("not-here")];
        assert_eq!(ship_all(&ledger, &root, &proofs).unwrap(), vec![(export.clone(), 1)]);
        assert!(ship_all(&ledger, &root, &proofs).unwrap().is_empty(), "nothing new the second time");
        assert_eq!(Proofs::read(&export.join(PROOFS)).unwrap().proofs, vec![proof(ABC)]);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn forget_drops_the_graphs_proofs_from_ledger_and_exports() {
        let (root, export) = models("gpu_safety_forget_test");
        let ledger = Ledger::new(root.join(LEDGER));
        let other = "ab".repeat(32);
        ledger.import(&Proofs { proofs: vec![proof(ABC), proof_on(ABC, Backend::Webgpu), proof(&other)] }).unwrap();
        Proofs { proofs: vec![proof(ABC), proof(&other)] }.write(&export.join(PROOFS)).unwrap();
        // By export folder: its graph's proofs go, on every backend; others stay.
        let f = forget(&ledger, &root, &[export.to_string_lossy().into_owned()]).unwrap();
        assert_eq!((f.graphs, f.local, f.shipped), (vec![ABC.to_owned()], 2, vec![(export.clone(), 1)]));
        assert_eq!(ledger.local_proofs().unwrap().proofs, vec![proof(&other)]);
        assert_eq!(Proofs::read(&export.join(PROOFS)).unwrap().proofs, vec![proof(&other)]);
        // By sha256 (any case): the exports in the models dir lose it too.
        let f = forget(&ledger, &root, &[other.to_ascii_uppercase()]).unwrap();
        assert_eq!((f.local, f.shipped), (1, vec![(export.clone(), 1)]));
        assert!(ledger.local_proofs().unwrap().proofs.is_empty());
        assert!(forget(&ledger, &root, &["no-such-thing".into()]).is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }
}
