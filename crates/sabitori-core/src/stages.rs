//! Staged model runs, shared by every family whose network is exported as
//! ONNX stage graphs (MDX-C: Roformers, SCNet, MDX23C, Bandit, and Apollo
//! through it; VR). Families describe their stages; [`fit`] picks the first
//! candidate stage list whose memory bound fits the budget and its slice
//! heights, and [`Runner`] loads the stage sessions under the memory guard and
//! runs them: row-sliced stages slice by slice (gather, zero-padded last
//! slice, scatter), intermediates held on the host until their last reader,
//! or on the WebGPU device between stages that run whole.

use std::{collections::BTreeMap, path::Path};

use anyhow::{Context, Result, ensure};
use ort::{
    memory::MemoryInfo,
    session::{RunOptions, Session, SessionInputValue},
    value::{DynValue, TensorRef},
};
use serde::{Deserialize, Serialize};
use yojin::{
    guard::{MemoryGuard, gib},
    plan::{self, Factor},
    runtime::{Backend, Model, Runtime, SessionConfig, default_cpu_threads},
};

use crate::separate::profile;

/// A stage's row-independent axis: the stage runs in slices along it.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StageRows {
    /// Full extent of the independent axis.
    pub size: usize,
    /// Where that axis sits in each input and output.
    pub axes: BTreeMap<String, usize>,
}

/// A stage run's activation memory as a function of its slice height:
/// `fixed + per_row * rows` (peak live bytes), and the same for its widest
/// single tensor.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StageMemory {
    pub per_row: u64,
    pub fixed: u64,
    pub widest_per_row: u64,
    pub widest_fixed: u64,
}

impl StageMemory {
    pub fn at(self, rows: usize) -> u64 {
        self.fixed + self.per_row * rows as u64
    }
}

/// Largest buffer the WebGPU EP keeps in its reuse cache (its biggest bucket is
/// 160 MB). Slices whose tensors all fit run from cached buffers; larger ones
/// are created and destroyed every run, which is slower and holds more memory.
const WEBGPU_CACHED_BUFFER: u64 = 128 * 1024 * 1024;

/// What a backend's allocator holds over a run's peak live memory, as a
/// ratio. WebGPU's buffer cache: 3.5x of the largest run (BS-Roformer peaks:
/// 2.23 GiB staged for 0.30 GB live, 2.57 GiB in whole layers for 0.51 GB
/// live; the 5-stem MDX23C drumsep, whose widest tensor of 256 MiB is past
/// the cache's buckets, holds 3.05x its 1.14 GiB live). DirectML and CPU
/// pools round up and keep scratch per session: 3x (one DirectML session at
/// 6 BS-Roformer band rows holds 0.56 GB for a 0.30 GB bound; all 26 stages:
/// 2.1x; the 256-frame MDX23C conv nets 2.7x of 0.29 GiB, measured).
/// DirectML without graph fusion: 5x, hundreds of tensor sizes each keep
/// their own bucket (BS-Roformer whole graph: 2.5 GB of pool for 0.58 GB live).
pub fn pool_factor(backend: Backend, dml_fused: bool) -> Factor {
    match backend {
        Backend::Webgpu => Factor::new(7, 2),
        Backend::Directml if !dml_fused => Factor::new(5, 1),
        Backend::Directml | Backend::Cpu => Factor::new(3, 1),
    }
}

/// One stage as the planner sees it.
#[derive(Debug, Clone, Copy)]
pub struct Part<'a> {
    /// The stage's graph, named in errors.
    pub graph: &'a str,
    /// Extent of the axis the stage may run in slices of (MDX-C rows, VR
    /// batch); `None`: it runs whole.
    pub rows: Option<usize>,
    pub memory: StageMemory,
    /// Weight bytes.
    pub weights: u64,
    /// A measured WebGPU pool factor for this stage's own run, replacing
    /// [`pool_factor`]'s 3.5x in [`webgpu_pool`] (`ManifestStage::webgpu_pool_factor`).
    pub webgpu_pool_factor: Option<u64>,
}

/// One way to run a model: its stages and how their pools behave.
#[derive(Debug, Clone)]
pub struct Candidate<'a> {
    pub parts: Vec<Part<'a>>,
    /// Whether DirectML fuses the graphs (selects [`pool_factor`]).
    pub dml_fused: bool,
    /// A measured DirectML/CPU pool factor replacing the backend's.
    pub pool_factor: Option<u64>,
    /// WebGPU: cap slices so the widest tensor stays in the EP's buffer
    /// cache ([`WEBGPU_CACHED_BUFFER`]). Off where the sliced axis is the
    /// user's batch size (VR).
    pub cache_slices: bool,
}

/// What [`fit`] chose.
#[derive(Debug, Clone)]
pub struct Fit {
    /// Index of the candidate that fits.
    pub candidate: usize,
    /// Slice height per stage; `None` for stages that run whole.
    pub rows: Vec<Option<usize>>,
    /// The model's memory bound with these slices, bytes.
    pub estimate: u64,
}

/// The first of `candidates` (fastest first) whose bound fits `budget` bytes
/// on `backend`, with its slice heights; the last candidate's error when none
/// fits.
pub fn fit(candidates: &[Candidate], backend: Backend, budget: u64) -> Result<Fit> {
    let mut last = None;
    for (k, c) in candidates.iter().enumerate() {
        match fit_parts(c, backend, budget) {
            Ok((rows, estimate)) => return Ok(Fit { candidate: k, rows, estimate }),
            Err(e) => last = Some(e),
        }
    }
    Err(last.unwrap_or_else(|| anyhow::anyhow!("no stage plan for {backend:?}")))
}

/// Slice heights and the memory bound of a candidate within `budget` bytes.
///
/// Every stage run's peak live memory is scaled by the backend's pool
/// factor ([`pool_factor`]): allocators round buffers up and keep scratch.
/// WebGPU runs every session on one device whose buffer cache reuses freed
/// buffers of the same size: the bound is the weights, the largest stage run
/// and, once each, the runs of stages with other tensor sizes
/// ([`webgpu_pool`]). DirectML and CPU sessions each keep their own pool at
/// its peak, so their bound is the weights plus every stage's run
/// ([`fit_session_pools`]).
fn fit_parts(c: &Candidate, backend: Backend, budget: u64) -> Result<(Vec<Option<usize>>, u64)> {
    let parts: Vec<_> = c.parts.iter().map(|p| (p.rows, p.memory)).collect();
    let fixed = plan::base_memory(backend) + c.parts.iter().map(|p| p.weights).sum::<u64>();
    let avail = budget.saturating_sub(fixed);
    ensure!(avail > 0, "the model's weights and runtime need {}; only {} is available", gib(fixed), gib(budget));
    let pool = c.pool_factor.filter(|_| backend != Backend::Webgpu).map_or(pool_factor(backend, c.dml_fused), |f| Factor::new(f, 1));
    let factor = |bytes: u64| pool.apply(bytes);
    // What the stage runs' peak live memory may add up to.
    let pool_budget = pool.live_within(avail);
    if backend != Backend::Webgpu {
        let rows = fit_session_pools(&parts, pool_budget).map_err(|need| {
            anyhow::anyhow!("the model needs {} even in one-row slices; only {} is available", gib(fixed + factor(need)), gib(budget))
        })?;
        let estimate = fixed + factor(parts.iter().zip(&rows).map(|((_, mem), r)| mem.at(r.unwrap_or(0))).sum());
        return Ok((rows, estimate));
    }
    // WebGPU: one stage run's peak live memory may take the whole pool; the
    // other stage profiles come on top, so slices get thinner until it fits.
    let mut per_stage = pool_budget;
    loop {
        let mut rows = Vec::with_capacity(parts.len());
        for (i, (r, mem)) in parts.iter().enumerate() {
            rows.push(match r {
                Some(size) => {
                    let fit = per_stage.saturating_sub(mem.fixed) / mem.per_row.max(1);
                    ensure!(
                        fit >= 1,
                        "stage {i} ({}) needs {} for one row; only {} is available per stage",
                        c.parts[i].graph,
                        gib(mem.at(1)),
                        gib(per_stage)
                    );
                    // Also keep the widest tensor cacheable (speed and memory
                    // both suffer past the EP's largest buffer bucket).
                    let cached = if c.cache_slices {
                        (WEBGPU_CACHED_BUFFER.saturating_sub(mem.widest_fixed) / mem.widest_per_row.max(1)).max(1)
                    } else {
                        fit
                    };
                    Some((fit.min(cached) as usize).min(*size))
                }
                None => {
                    // Whole stages cannot shrink: checked against the full pool.
                    ensure!(
                        mem.fixed <= pool_budget,
                        "stage {i} ({}) needs {}; only {} is available per stage",
                        c.parts[i].graph,
                        gib(mem.fixed),
                        gib(pool_budget)
                    );
                    None
                }
            });
        }
        let stage_factors: Vec<_> = c.parts.iter().map(|p| p.webgpu_pool_factor.map_or(pool, |f| Factor::new(f, 1))).collect();
        let estimate = fixed + webgpu_pool(&parts, &rows, &stage_factors);
        if estimate <= budget {
            return Ok((rows, estimate));
        }
        ensure!(
            rows.iter().any(|r| r.is_some_and(|n| n > 1)),
            "the model needs {} even in the smallest slices; only {} is available",
            gib(estimate),
            gib(budget)
        );
        per_stage = per_stage * 7 / 8;
    }
}

/// Slice heights for sessions that each keep their own pool: every stage's
/// run counts, so their sum must fit `pool`. Every sliced stage gets one row
/// first; the rest of the pool goes out in equal shares, re-split among the
/// stages that can still grow, so a few large stages never starve the others
/// (an even split of the whole pool refused BS-Roformer under a 4 GB cap: 24
/// transformer stages at 45 MB each, one time row needing 49 MB). Errors with
/// the one-row total when even that does not fit.
fn fit_session_pools(parts: &[(Option<usize>, StageMemory)], pool: u64) -> std::result::Result<Vec<Option<usize>>, u64> {
    let mut rows: Vec<Option<usize>> = parts.iter().map(|(r, mem)| r.map(|size| if mem.per_row == 0 { size } else { 1 })).collect();
    let need: u64 = parts.iter().zip(&rows).map(|((_, mem), r)| mem.at(r.unwrap_or(0))).sum();
    let mut left = pool.checked_sub(need).ok_or(need)?;
    loop {
        let open: Vec<usize> = (0..parts.len()).filter(|&i| matches!((parts[i].0, rows[i]), (Some(size), Some(n)) if n < size)).collect();
        if open.is_empty() {
            return Ok(rows);
        }
        let share = left / open.len() as u64;
        let mut grew = false;
        for i in open {
            let (Some(size), mem) = parts[i] else { continue };
            let n = rows[i].unwrap_or(1);
            let add = ((share / mem.per_row) as usize).min(size - n);
            if add > 0 {
                rows[i] = Some(n + add);
                left -= add as u64 * mem.per_row;
                grew = true;
            }
        }
        if !grew {
            return Ok(rows);
        }
    }
}

/// WebGPU's buffer cache over a model's stage runs: the largest run scaled by
/// its pool factor (`factors`, per stage: the backend's 3.5x or the stage's
/// measured one; the run whose scaled pool is largest), plus every other
/// distinct stage profile's run once (its tensor sizes keep their own cached
/// buffers). SCNet's encoder, two dual-path shapes and decoder peaked at
/// 3.61 GiB, 2.7 GB of it pool, for a largest run of 0.70 GB and 1.28 GB in
/// the other profiles: pool bound 3.3 GB.
fn webgpu_pool(parts: &[(Option<usize>, StageMemory)], rows: &[Option<usize>], factors: &[Factor]) -> u64 {
    let mut profiles: Vec<(u64, u64, u64, u64)> = parts
        .iter()
        .zip(rows)
        .zip(factors)
        .map(|(((_, mem), r), f)| {
            let run = mem.at(r.unwrap_or(0));
            (f.apply(run), run, mem.per_row, mem.fixed)
        })
        .collect();
    profiles.sort_unstable();
    profiles.dedup();
    let largest = profiles.pop().map_or(0, |p| p.0);
    largest + profiles.iter().map(|p| p.1).sum::<u64>()
}

/// One stage as the runner sees it.
#[derive(Debug, Clone)]
pub struct Stage {
    /// Graph file in the model folder (the backend's variant).
    pub graph: String,
    /// The stage's name in errors.
    pub name: String,
    /// Tensor names: a feed of [`Runner::run`] or an earlier stage's output.
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    /// The graph's own names of `inputs` and `outputs`, in order: the same,
    /// except where a graph runs again on other tensors.
    pub graph_inputs: Vec<String>,
    pub graph_outputs: Vec<String>,
    /// The row axis of every input and output and the planned slice height;
    /// `None`: the stage runs whole.
    pub slices: Option<(StageRows, usize)>,
    /// Free dimensions pinned in this stage's session (static shapes for
    /// GPU EPs), e.g. `rows` at the slice height.
    pub dims: Vec<(String, i64)>,
    /// `false`: DirectML graph fusion off for this stage's session, whatever
    /// the session config says (`ManifestStage::directml_unfused`).
    pub dml_graph_fusion: bool,
}

enum Data {
    Host {
        shape: Vec<i64>,
        data: Vec<f32>,
    },
    /// An ORT tensor (on the WebGPU device or host-resident), kept zero-copy
    /// until a sliced stage or caller needs a `Vec<f32>`.
    Value(DynValue),
}

/// A stage input: a host slice or an owned ORT `DynValue`.
enum Input<'a> {
    Host(&'a [i64], &'a [f32]),
    Value(&'a DynValue),
}

/// Host buffers [`Runner::run`] reuses across runs; owned by the caller so
/// they live only as long as its loop (a kept model holds no host tensors).
#[derive(Default)]
pub struct Tensors {
    /// Slot names matching the last [`Runner`].
    names: Vec<String>,
    /// Tensors stages wrote, indexed by slot until their last reader ran.
    slots: Vec<Option<Data>>,
    /// Released tensor buffers, reused for later outputs.
    spare: Vec<Vec<f32>>,
    /// One input slice per input of a row-sliced stage.
    slices: Vec<Vec<f32>>,
}

impl Tensors {
    fn sync(&mut self, names: &[String]) {
        if self.names != names {
            self.names.clear();
            self.names.extend_from_slice(names);
            self.slots.clear();
            self.slots.resize_with(names.len(), || None);
        }
    }

    /// A kept output of the last run.
    pub fn get(&self, name: &str) -> Option<&[f32]> {
        let slot = self.names.iter().position(|n| n == name)?;
        match self.slots.get(slot)?.as_ref()? {
            Data::Host { data, .. } => Some(data.as_slice()),
            Data::Value(v) => v.try_extract_tensor::<f32>().ok().map(|(_, s)| s),
        }
    }

    /// Moves a kept output of the last run out, e.g. to another thread; its
    /// buffer may come back through [`give`](Self::give).
    pub fn take(&mut self, name: &str) -> Option<Vec<f32>> {
        let slot = self.names.iter().position(|n| n == name)?;
        match self.slots.get_mut(slot)?.take()? {
            Data::Host { data, .. } => Some(data),
            Data::Value(v) => {
                let mut span = profile::span("ort.out");
                let (_, s) = v.try_extract_tensor::<f32>().ok()?;
                span.bytes(size_of_val(s));
                let mut buf = self.spare.pop().unwrap_or_default();
                buf.clear();
                buf.extend_from_slice(s);
                Some(buf)
            }
        }
    }

    /// A buffer for later outputs (one [`take`](Self::take) moved out).
    pub fn give(&mut self, buf: Vec<f32>) {
        self.spare.push(buf);
    }

    /// Moves a released tensor's host buffer to the spares.
    fn recycle(&mut self, data: Data) {
        if let Data::Host { data, .. } = data {
            self.spare.push(data);
        }
    }
}

struct StageAxes {
    in_axes: Vec<usize>,
    out_axes: Vec<usize>,
}

/// A model's stage sessions, loaded.
pub struct Runner {
    /// Error label (`"MDX-C stage 3 (...)"`).
    family: &'static str,
    stages: Vec<Stage>,
    /// One session per distinct graph (with its pinned dims and fusion).
    sessions: Vec<Model>,
    /// Per stage: index into `sessions`.
    session_of: Vec<usize>,
    /// Distinct stage-produced tensor names (index = slot id).
    names: Vec<String>,
    /// Per stage: input slot id (`None` = feed).
    in_slots: Vec<Vec<Option<usize>>>,
    /// Per stage: output slot id.
    out_slots: Vec<Vec<usize>>,
    /// Per stage: slot ids to release after it runs.
    release_slots: Vec<Vec<usize>>,
    /// Precomputed row axes for sliced stages.
    slice_axes: Vec<Option<StageAxes>>,
    /// The WebGPU device's memory ([`Runtime::device_memory`]) when some
    /// stage outputs stay there.
    device: Option<MemoryInfo<'static>>,
    /// Per stage: runs in one piece (unsliced, or one slice of the full
    /// height that reads or writes device tensors).
    whole: Vec<bool>,
    /// Per stage output: kept on the device for the stages reading it.
    on_device: Vec<Vec<bool>>,
}

impl Runner {
    /// Loads every stage of `dir` with `cfg` plus the stage's pinned dims and
    /// the export's shipped GPU proofs ([`crate::gpu_safety::for_export`]), on
    /// half the CPU threads at once ([`Runtime::sessions`]); `guard` is checked
    /// after each session, so a load that trips it stops the loads not yet
    /// started. `check` then sees each session in order (shape checks).
    /// Outputs in `keep` stay held after a run; every other tensor is released
    /// after its last reader (or right after the stage writing it, when
    /// nothing reads it).
    ///
    /// On WebGPU, an output stays on the device when the stage writing it and
    /// every stage up to its last reader run whole and read it: it never
    /// visits the host (WebGPU's host round trip is ~0.58 ms/MiB), and while
    /// held it is always an input of the running stage, so the stage's
    /// planned live memory already counts it.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        rt: &Runtime,
        dir: &Path,
        cfg: &SessionConfig,
        guard: &MemoryGuard,
        family: &'static str,
        stages: Vec<Stage>,
        keep: &[&str],
        mut check: impl FnMut(&Stage, &Session) -> Result<()>,
    ) -> Result<Self> {
        let cfg = &crate::gpu_safety::for_export(cfg, dir)?;
        // Stages running the same graph the same way share its session.
        let same = |a: &Stage, b: &Stage| a.graph == b.graph && a.dims == b.dims && a.dml_graph_fusion == b.dml_graph_fusion;
        let mut distinct: Vec<usize> = Vec::new();
        let mut session_of = Vec::with_capacity(stages.len());
        for (i, stage) in stages.iter().enumerate() {
            session_of.push(distinct.iter().position(|&d| same(&stages[d], stage)).unwrap_or(distinct.len()));
            if session_of[i] == distinct.len() {
                distinct.push(i);
            }
        }
        let models: Vec<_> = distinct
            .iter()
            .map(|&i| {
                let stage = &stages[i];
                let mut stage_cfg = cfg.clone();
                stage_cfg.dml_graph_fusion &= stage.dml_graph_fusion;
                stage_cfg.dimension_overrides.retain(|(n, _)| !stage.dims.iter().any(|(d, _)| d == n));
                stage_cfg.dimension_overrides.extend(stage.dims.iter().cloned());
                (dir.join(&stage.graph), stage_cfg)
            })
            .collect();
        let threads = (default_cpu_threads() / 2).max(1);
        let sessions = rt.sessions(&models, threads, &|| guard.check())?;
        for (stage, &s) in stages.iter().zip(&session_of) {
            check(stage, &sessions[s])?;
        }
        let mut names: Vec<String> = Vec::new();
        for stage in &stages {
            for out in &stage.outputs {
                if !names.contains(out) {
                    names.push(out.clone());
                }
            }
        }
        let in_slots: Vec<Vec<Option<usize>>> =
            stages.iter().map(|s| s.inputs.iter().map(|n| names.iter().position(|o| o == n)).collect()).collect();
        let out_slots: Vec<Vec<usize>> =
            stages.iter().map(|s| s.outputs.iter().map(|n| names.iter().position(|o| o == n).unwrap()).collect()).collect();
        let mut release_slots = vec![Vec::new(); stages.len()];
        for (i, stage) in stages.iter().enumerate() {
            for (name, &slot) in stage.outputs.iter().zip(&out_slots[i]) {
                if !keep.contains(&name.as_str()) {
                    let last = stages.iter().rposition(|s| s.inputs.contains(name)).unwrap_or(i).max(i);
                    release_slots[last].push(slot);
                }
            }
        }
        let slice_axes: Vec<Option<StageAxes>> = stages
            .iter()
            .map(|s| {
                s.slices
                    .as_ref()
                    .map(|(sr, _)| {
                        let axis_of = |name: &str| sr.axes.get(name).copied().with_context(|| format!("no row axis for {name:?}"));
                        Ok(StageAxes {
                            in_axes: s.inputs.iter().map(|n| axis_of(n)).collect::<Result<Vec<_>>>()?,
                            out_axes: s.outputs.iter().map(|n| axis_of(n)).collect::<Result<Vec<_>>>()?,
                        })
                    })
                    .transpose()
            })
            .collect::<Result<_>>()?;
        let device = rt.device_memory(cfg.backend);
        // One slice of the whole height is the same run as an unsliced one.
        let single = |s: &Stage| s.slices.as_ref().is_none_or(|(sr, r)| *r == sr.size);
        let on_device: Vec<Vec<bool>> = stages
            .iter()
            .enumerate()
            .map(|(i, stage)| {
                stage
                    .outputs
                    .iter()
                    .map(|name| {
                        let readers = &stages[i + 1..];
                        let Some(last) = readers.iter().rposition(|s| s.inputs.contains(name)) else { return false };
                        device.is_some()
                            && !keep.contains(&name.as_str())
                            && single(stage)
                            && readers[..=last].iter().all(|s| single(s) && s.inputs.contains(name))
                    })
                    .collect()
            })
            .collect();
        let whole = stages
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let device_input =
                    stages[..i].iter().zip(&on_device).any(|(w, d)| w.outputs.iter().zip(d).any(|(o, &d)| d && s.inputs.contains(o)));
                s.slices.is_none() || (single(s) && (device_input || on_device[i].contains(&true)))
            })
            .collect();
        Ok(Self {
            family,
            stages,
            sessions,
            session_of,
            names,
            in_slots,
            out_slots,
            release_slots,
            slice_axes,
            device: device.filter(|_| on_device.iter().flatten().any(|&d| d)),
            whole,
            on_device,
        })
    }

    /// Session runs one [`run`](Self::run) makes with the planned slices.
    pub fn runs(&self) -> usize {
        self.stages.iter().map(|s| s.slices.as_ref().map_or(1, |(sr, r)| sr.size.div_ceil(*r))).sum()
    }

    /// Runs every stage once on `feeds` (name, shape, data). A stage reads
    /// feeds or tensors earlier stages wrote; a row-sliced stage runs once per
    /// slice of its planned height (the last slice zero-padded to it: the
    /// graph's shape is static) and its outputs are assembled from the
    /// slices. Tensors past their last reader move to the spare buffers.
    /// Every session run uses `run` (the job's [`MemoryGuard`] options).
    pub fn run(&mut self, feeds: &[(&str, &[i64], &[f32])], b: &mut Tensors, run: &RunOptions) -> Result<()> {
        b.sync(&self.names);
        let family = self.family;
        for (i, stage) in self.stages.iter().enumerate() {
            let session = &mut self.sessions[self.session_of[i]];
            let what = || format!("{family} stage {i} ({})", stage.name);
            let mut written: Vec<(usize, Data)> = Vec::with_capacity(stage.outputs.len());
            {
                let mut inputs: Vec<(&str, Input)> = Vec::with_capacity(stage.inputs.len());
                for ((name, graph_name), &in_slot) in stage.inputs.iter().zip(&stage.graph_inputs).zip(&self.in_slots[i]) {
                    let input = if let Some(slot) = in_slot {
                        let d = b.slots[slot].as_ref().with_context(|| format!("stage {i}: no tensor {name:?}"))?;
                        match d {
                            Data::Host { shape, data } => Input::Host(shape, data),
                            Data::Value(value) => Input::Value(value),
                        }
                    } else {
                        let &(_, shape, data) =
                            feeds.iter().find(|f| f.0 == name).with_context(|| format!("stage {i}: no feed {name:?}"))?;
                        Input::Host(shape, data)
                    };
                    inputs.push((graph_name, input));
                }
                if self.whole[i] {
                    let device = self.device.as_ref().filter(|_| self.on_device[i].contains(&true));
                    run_whole(session, &inputs, &stage.graph_outputs, &self.out_slots[i], &self.on_device[i], device, &mut written, run)
                        .with_context(what)?;
                } else {
                    let (sr, r) = stage.slices.as_ref().with_context(|| format!("stage {i}: not sliced"))?;
                    let axes = self.slice_axes[i].as_ref().with_context(|| format!("stage {i}: no slice axes"))?;
                    let host = inputs
                        .iter()
                        .map(|(name, input)| match input {
                            Input::Host(shape, data) => Ok((*name, *shape, *data)),
                            Input::Value(v) => {
                                let (shape, data) = v
                                    .try_extract_tensor::<f32>()
                                    .with_context(|| format!("stage {i}: {name:?} is on the device, the stage runs in slices"))?;
                                Ok((*name, &**shape, data))
                            }
                        })
                        .collect::<Result<Vec<_>>>()?;
                    run_sliced(
                        session,
                        &host,
                        &stage.graph_outputs,
                        &self.out_slots[i],
                        sr,
                        axes,
                        *r,
                        (&mut b.slices, &mut b.spare),
                        &mut written,
                        run,
                    )
                    .with_context(what)?;
                }
            }
            for (slot, data) in written {
                if let Some(old) = b.slots[slot].replace(data) {
                    b.recycle(old);
                }
            }
            for &slot in &self.release_slots[i] {
                if let Some(old) = b.slots[slot].take() {
                    b.recycle(old);
                }
            }
        }
        Ok(())
    }
}

/// One run of a stage in one piece. With `device`, the outputs marked in
/// `on_device` stay there (I/O binding); all outputs are held zero-copy as [`Data::Value`].
#[allow(clippy::too_many_arguments)]
fn run_whole(
    session: &mut Model,
    inputs: &[(&str, Input)],
    outputs: &[String],
    out_slots: &[usize],
    on_device: &[bool],
    device: Option<&MemoryInfo>,
    written: &mut Vec<(usize, Data)>,
    run: &RunOptions,
) -> Result<()> {
    let mut span = profile::span("ort.run");
    for (_, input) in inputs {
        if let Input::Host(_, data) = input {
            span.bytes(size_of_val(*data));
        }
    }
    match device {
        Some(device) => {
            let mut bind = session.create_binding()?;
            for (name, input) in inputs {
                match input {
                    Input::Host(shape, data) => bind.bind_input(*name, &*TensorRef::from_array_view((shape.to_vec(), *data))?)?,
                    Input::Value(value) => bind.bind_input(*name, *value)?,
                }
            }
            let host = MemoryInfo::default();
            for (name, &d) in outputs.iter().zip(on_device) {
                bind.bind_output_to_device(name.as_str(), if d { device } else { &host })?;
            }
            let mut values = session.run_binding(&bind, run)?;
            drop(span);
            for (name, &slot) in outputs.iter().zip(out_slots) {
                let value = values.remove(name.as_str()).with_context(|| format!("no output {name:?}"))?;
                written.push((slot, Data::Value(value)));
            }
        }
        None => {
            let mut feeds: Vec<(&str, SessionInputValue)> = Vec::with_capacity(inputs.len());
            for (name, input) in inputs {
                feeds.push((
                    *name,
                    match input {
                        Input::Host(shape, data) => TensorRef::from_array_view((shape.to_vec(), *data))?.into(),
                        Input::Value(value) => (*value).into(),
                    },
                ));
            }
            let mut values = session.run(feeds, run)?;
            drop(span);
            for (name, &slot) in outputs.iter().zip(out_slots) {
                let value = values.remove(name.as_str()).with_context(|| format!("no output {name:?}"))?;
                written.push((slot, Data::Value(value)));
            }
        }
    }
    Ok(())
}

/// Runs a stage slice by slice, `r` rows each (the last slice zero-padded),
/// and assembles its outputs on the host. `bufs`: [`Tensors`]' input slices
/// and spare buffers.
#[allow(clippy::too_many_arguments)]
fn run_sliced(
    session: &mut Model,
    inputs: &[(&str, &[i64], &[f32])],
    outputs: &[String],
    out_slots: &[usize],
    sr: &StageRows,
    axes: &StageAxes,
    r: usize,
    (slices, spare): (&mut Vec<Vec<f32>>, &mut Vec<Vec<f32>>),
    written: &mut Vec<(usize, Data)>,
    run: &RunOptions,
) -> Result<()> {
    let in_axes = &axes.in_axes;
    let out_axes = &axes.out_axes;
    slices.resize_with(inputs.len().max(slices.len()), Vec::new);
    let mut assembled: Vec<(Vec<i64>, Vec<f32>)> = Vec::with_capacity(outputs.len());
    let mut start = 0;
    while start < sr.size {
        let n = r.min(sr.size - start);
        // A full slice along a leading axis is already contiguous in the source: feed it as is.
        let direct = |shape: &[i64], axis: usize| n == r && around(shape, axis).0 == 1;
        let copy = profile::span("host.copy");
        for (((_, shape, data), buf), &axis) in inputs.iter().zip(slices.iter_mut()).zip(in_axes) {
            if !direct(shape, axis) {
                gather(data, shape, axis, start, n, r, buf);
            }
        }
        drop(copy);
        let mut span = profile::span("ort.run");
        let mut feeds = Vec::with_capacity(inputs.len());
        for (((name, shape, data), buf), &axis) in inputs.iter().zip(slices.iter()).zip(in_axes) {
            let mut s = shape.to_vec();
            s[axis] = r as i64;
            let inner = around(shape, axis).1;
            let rows = if direct(shape, axis) { &data[start * inner..(start + r) * inner] } else { &buf[..] };
            span.bytes(size_of_val(rows));
            feeds.push((*name, TensorRef::from_array_view((s, rows))?));
        }
        let values = session.run(feeds, run)?;
        drop(span);
        let mut out_span = profile::span("ort.out");
        for ((j, name), &axis) in outputs.iter().enumerate().zip(out_axes) {
            let (shape, data) = values[name.as_str()].try_extract_tensor::<f32>()?;
            out_span.bytes(size_of_val(data));
            if assembled.len() == j {
                let mut full = shape.to_vec();
                full[axis] = sr.size as i64;
                // Every row is written by a slice below; no need to clear what the buffer held.
                let mut buf = spare.pop().unwrap_or_default();
                buf.resize(full.iter().product::<i64>() as usize, 0.0);
                assembled.push((full, buf));
            }
            scatter(data, shape, axis, start, n, &mut assembled[j].1, sr.size);
        }
        start += n;
    }
    for (&slot, (shape, data)) in out_slots.iter().zip(assembled) {
        written.push((slot, Data::Host { shape, data }));
    }
    Ok(())
}

/// Elements before and after `axis` of a row-major tensor.
fn around(shape: &[i64], axis: usize) -> (usize, usize) {
    let outer = shape[..axis].iter().product::<i64>() as usize;
    let inner = shape[axis + 1..].iter().product::<i64>() as usize;
    (outer, inner)
}

/// Rows `start..start + n` along `axis` of `src` (shape `shape`) into `dst`,
/// laid out with `rows` along that axis; rows past `n` are zero.
fn gather(src: &[f32], shape: &[i64], axis: usize, start: usize, n: usize, rows: usize, dst: &mut Vec<f32>) {
    let (outer, inner) = around(shape, axis);
    let size = shape[axis] as usize;
    dst.resize(outer * rows * inner, 0.0);
    for o in 0..outer {
        let from = (o * size + start) * inner;
        let block = &mut dst[o * rows * inner..][..rows * inner];
        block[..n * inner].copy_from_slice(&src[from..from + n * inner]);
        block[n * inner..].fill(0.0);
    }
}

/// The first `n` rows along `axis` of a slice (shape `shape`) into rows
/// `start..start + n` of `dst`, whose axis has `size` rows.
fn scatter(src: &[f32], shape: &[i64], axis: usize, start: usize, n: usize, dst: &mut [f32], size: usize) {
    let (outer, inner) = around(shape, axis);
    let rows = shape[axis] as usize;
    for o in 0..outer {
        dst[(o * size + start) * inner..][..n * inner].copy_from_slice(&src[o * rows * inner..][..n * inner]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    /// Slicing a tensor along any axis into padded slices and scattering them
    /// back reproduces it, uneven last slice included.
    #[test]
    fn row_slices_round_trip() {
        let shape = [3i64, 5, 4];
        let src: Vec<f32> = (0..60).map(|v| v as f32).collect();
        for axis in 0..3 {
            let size = shape[axis] as usize;
            let rows = 2;
            let mut out = vec![-1.0f32; src.len()];
            let mut buf = Vec::new();
            let mut start = 0;
            while start < size {
                let n = rows.min(size - start);
                gather(&src, &shape, axis, start, n, rows, &mut buf);
                let mut slice_shape = shape;
                slice_shape[axis] = rows as i64;
                assert_eq!(buf.len(), slice_shape.iter().product::<i64>() as usize);
                scatter(&buf, &slice_shape, axis, start, n, &mut out, size);
                start += n;
            }
            assert_eq!(out, src, "axis {axis}");
        }
    }

    fn mem(fixed_mb: u64, per_row_mb: u64) -> StageMemory {
        StageMemory { per_row: per_row_mb * MB, fixed: fixed_mb * MB, widest_per_row: 0, widest_fixed: 0 }
    }

    fn part(fixed_mb: u64, per_row_mb: u64, rows: Option<usize>, weights_mb: u64) -> Part<'static> {
        Part { graph: "s.onnx", rows, memory: mem(fixed_mb, per_row_mb), weights: weights_mb * MB, webgpu_pool_factor: None }
    }

    /// A stage's measured WebGPU factor replaces 3.5x for its own run: HTDemucs' decoder (258 MB live) held
    /// 5.7x in a guarded probe; with 7x the bound covers it, without it the bound falls short.
    #[test]
    fn webgpu_stage_factor_replaces_the_default() {
        let parts = |decoder: Option<u64>| {
            let mut p = vec![part(281, 0, None, 21), part(157, 0, None, 25), part(105, 0, None, 25)];
            p.push(Part { webgpu_pool_factor: decoder, ..part(258, 0, None, 29) });
            candidate(p)
        };
        let budget = 8 << 30;
        let base = plan::base_memory(Backend::Webgpu) + 100 * MB;
        let default = fit(&[parts(None)], Backend::Webgpu, budget).unwrap().estimate;
        // 3.5 x the encoder's 281 MB (the largest run) + the other three runs once
        assert_eq!(default, base + 281 * MB * 7 / 2 + (157 + 105 + 258) * MB);
        let measured = fit(&[parts(Some(7))], Backend::Webgpu, budget).unwrap().estimate;
        // 7 x the decoder's 258 MB now scales the largest pool; the encoder counts once
        assert_eq!(measured, base + 258 * MB * 7 + (281 + 157 + 105) * MB);
        // the measured single-stage peak (base, weights and 5.7 x live) fits under it, not under the default
        let peak = plan::base_memory(Backend::Webgpu) + 29 * MB + 258 * MB * 57 / 10;
        assert!(measured >= peak && default + 300 * MB < measured);
        // DirectML ignores it
        assert_eq!(
            fit(&[parts(Some(7))], Backend::Directml, budget).unwrap().estimate,
            fit(&[parts(None)], Backend::Directml, budget).unwrap().estimate
        );
    }

    fn candidate(parts: Vec<Part<'static>>) -> Candidate<'static> {
        Candidate { parts, dml_fused: true, pool_factor: None, cache_slices: true }
    }

    /// WebGPU's cache keeps every stage shape's buffers: the bound must cover
    /// SCNet's measured 3.61 GiB peak (encoder, 4 + 4 dual-path stages of two
    /// shapes, decoder), and stages of a shared shape count once.
    #[test]
    fn webgpu_bound_covers_every_stage_profile() {
        let mut parts = vec![part(248, 0, None, 10)];
        for i in 0..8 {
            parts.push(if i % 2 == 0 { part(695, 0, None, 11) } else { part(698, 0, None, 38) });
        }
        parts.push(part(332, 0, None, 16));
        let budget = 7 << 30;
        let fit = fit(&[candidate(parts)], Backend::Webgpu, budget).unwrap();
        assert!(fit.estimate >= 3_876_000_000, "bound {} below the measured peak", fit.estimate);
        assert!(fit.estimate < 5 << 30, "duplicate shapes counted more than once: {}", fit.estimate);

        // A sliced stage next to a large whole one: slices shrink until the
        // whole bound fits.
        let parts = vec![part(0, 50, Some(62), 10), part(800, 0, None, 10)];
        let budget = 4 << 30;
        let fit = super::fit(&[candidate(parts)], Backend::Webgpu, budget).unwrap();
        assert!(fit.estimate <= budget, "bound {} over budget", fit.estimate);
        assert!(fit.rows[0].is_some_and(|n| n >= 1));
    }

    /// The first candidate that fits wins; when none does, the last one's error.
    #[test]
    fn first_fitting_candidate() {
        let big = candidate(vec![part(6000, 0, None, 10)]);
        let small = candidate(vec![part(0, 50, Some(62), 10)]);
        let fit = fit(&[big.clone(), small], Backend::Directml, 4 << 30).unwrap();
        assert_eq!(fit.candidate, 1);
        assert!(super::fit(&[big], Backend::Directml, 4 << 30).is_err());
    }

    /// Per-session pools: when an even split of the pool leaves a stage less
    /// than one row, every stage still gets a row, the total stays within the
    /// pool, and the rest goes to the stages that can grow.
    #[test]
    fn session_pools_give_every_stage_a_row_first() {
        // 12 heavy stages (49 MB per row, 62 rows), 12 light ones (2 MB per row,
        // 801 rows), one whole 300 MB stage; 24 x 45 MB even split would fail.
        let mut parts: Vec<(Option<usize>, StageMemory)> = (0..12).flat_map(|_| [(Some(62), mem(0, 49)), (Some(801), mem(0, 2))]).collect();
        parts.push((None, mem(300, 0)));
        let pool = 300 * MB + 24 * 45 * MB;
        let rows = fit_session_pools(&parts, pool).unwrap();
        let used: u64 = parts.iter().zip(&rows).map(|((_, m), r)| m.at(r.unwrap_or(0))).sum();
        assert!(used <= pool, "{used} over {pool}");
        assert!(rows.iter().zip(&parts).all(|(r, (size, _))| r.is_some() == size.is_some() && r.is_none_or(|n| n >= 1)));
        assert!(rows[1].unwrap() > 1, "light stages grow into the rest: {rows:?}");
        // Not even one row each: the error carries the one-row total.
        assert_eq!(fit_session_pools(&parts, 100 * MB), Err(300 * MB + 12 * 51 * MB));
    }
}
