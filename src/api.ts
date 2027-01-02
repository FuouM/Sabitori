/** Typed bridge to the Rust commands in src-tauri/src/lib.rs. */
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

export type Backend = "directml" | "webgpu" | "cpu";

export interface EpDevice {
  ep: string;
  vendor: string;
  kind: string;
  deviceId: number;
}

/** DXGI adapter; `index` is DirectML's device id. Present on Windows only. */
export interface AdapterInfo {
  index: number;
  name: string;
  dedicated: number;
  software: boolean;
}

export interface SystemInfo {
  version: string;
  runtimeDir: string;
  epDevices: EpDevice[];
  adapters?: AdapterInfo[];
  cpuThreads: number;
  backends: { id: Backend; label: string }[];
  /** SABITORI_UVR_DIR, if set: the Import dialog's default UVR folder. */
  uvrDir: string | null;
}

export type Family = "mdxNet" | "mdxC" | "vr" | "apollo" | "samAudio";

export const FAMILY_LABELS: Record<Family, string> = {
  mdxNet: "MDX-Net",
  mdxC: "Roformer / SCNet / MDX-C",
  vr: "VR Arch",
  apollo: "Apollo",
  samAudio: "SAM-Audio",
};

/** A model in the models dir (`scan_models`): every export of one UVR model file. */
export interface CatalogModel {
  family: Family;
  /** The source file's stem, as UVR shows it. */
  name: string;
  /** The UVR model file the exports came from. */
  file: string;
  /** UVR's tail MD5 of that file. */
  hash: string;
  /** The export the engine loads; null = no runnable export (a VR model with only the deverb/denoise chain's window). */
  runPath: string | null;
  /** Exports; `dimT`: MDX-C segment, VR window, Apollo chunk seconds, SAM-Audio precision bits, 0 for MDX-Net. */
  converted: { dir: string; bytes: number; dimT: number; modelType: string; stems: string[] }[];
  /** UVR's `ModelData.primary_stem` (MDX-Net: model data; MDX-C: target, first of two instruments, else "All Stems"; VR: parameters);
   * null = no runnable export, Apollo or SAM-Audio. */
  primaryStem: string | null;
  /** UVR's `mdx_model_stems`: an MDX-C model's target instrument, else its instruments; [] for other families. */
  mdxStems: string[];
  /** The stems a single run writes (file tags `<input>_(<stem>)`): primary and secondary, or every stem of a multi-stem model. */
  outputs: string[];
  /** The secondary stem of each of `outputs` ("No Kick"): written beside one stem a multi-stem model was asked for. */
  complements: string[];
}

export interface VramState {
  budget: number;
  usage: number;
}

export type StemChoice = "both" | "primary" | "secondary";

export type OutputFormat = { kind: "wav"; bits: 16 | 24 | 32 } | { kind: "flac"; bits: 16 | 24 } | { kind: "mp3"; kbps: number };

/** UVR's ensemble algorithms. */
export type EnsembleAlgorithm = "Max Spec" | "Min Spec" | "Average";

/** UVR "Ensemble Mode" (`Ensembler`). */
export interface Ensemble {
  /** Engine paths (catalog `runPath`s), two or more. */
  models: string[];
  /** A stem pair (each model's primary and secondary stem), or every stem two or more models write. */
  stems: { kind: "pair"; primary: string; secondary: string } | { kind: "all" };
  /** Pair: `"<primary>/<secondary>"` (e.g. "Max Spec/Min Spec"); all: one algorithm. */
  algorithm: `${EnsembleAlgorithm}/${EnsembleAlgorithm}` | EnsembleAlgorithm;
  /** UVR "Ensemble Wavforms". Default false. */
  wave?: boolean;
  /** UVR "Save All Outputs": keep each model's stems in `<out>/Ensembled_Outputs_<unix time>/`. Default true. */
  saveAll?: boolean;
}

export type Recipe = { kind: "single"; model: string } | ({ kind: "ensemble" } & Ensemble);

/** UVR's VR Architecture settings (defaults: aggression 5, threshold 0.2, the rest off). The batch is `StartJob.batch`. */
export interface VrOptions {
  /** "Aggression Setting", 0–50. */
  aggression: number;
  tta: boolean;
  postProcess: boolean;
  postProcessThreshold: number;
  /** "High-End Process" (mirroring). */
  highEnd: boolean;
}

/** A job's settings; its files are the queue's queued items (files added while it runs join it). */
export interface StartJob {
  recipe: Recipe;
  backend: Backend;
  adapter: number;
  cpuThreads: number;
  dmlGraphFusion: boolean;
  /** WebGPU on Vulkan instead of Direct3D 12 (Windows, single GPU). */
  webgpuVulkan: boolean;
  batch: number;
  /** null = UVR's default overlap. */
  overlap: number | null;
  /** MDX-C (Roformer, SCNet) overlap N. */
  mdxcOverlap: number;
  /** A multi-stem MDX-C model's one stem (UVR's stem selector): that stem and "No <stem>"; null = every stem.
   * The same for a SAM-Audio model's prompts. */
  mdxcStem: string | null;
  /** Apollo overlap 0–50 (UVR's default 2); the chunk size is the Apollo export's (`recipe.model`). */
  apolloOverlap: number;
  vr: VrOptions;
  sam: SamOptions;
  denoise: boolean;
  invertSpec: boolean;
  stems: StemChoice;
  format: OutputFormat;
  normalize: boolean;
  /** null = next to each input. */
  outDir: string | null;
  /** Bytes; null = the OS budget. */
  vramCap: number | null;
  keepLoaded: boolean;
  /** Process priority while the job runs. */
  priority: Priority;
  /** Run only these queue items (requeued first when processed); absent = every queued item. */
  only?: number[];
}

/** `models_location`: the models folder in use. */
export interface ModelsLocation {
  dir: string;
  /** SABITORI_MODELS_DIR sets it; the `modelsDir` setting is ignored. */
  fromEnv: boolean;
}

export type Priority = "normal" | "belowNormal";

/** `waveform`: min/max of equal spans of a file, one entry per channel. */
export interface Peaks {
  sampleRate: number;
  frames: number;
  channels: { min: number[]; max: number[] }[];
}

export interface StemFile {
  stem: string;
  path: string;
}

export interface FileResult {
  input: string;
  stems: StemFile[];
  audioSeconds: number;
  seconds: number;
  timings: { decode: number; separate: number; inference: number; secondary: number; write: number };
}

export type EngineEvent =
  | { type: "loadingModel"; model: string }
  | { type: "step"; input: string; model: string; role: "main" | "secondary" | "vocalSplit" | "denoise" | "deverb" }
  | { type: "decoding"; input: string }
  | { type: "separating"; input: string; done: number; total: number }
  | { type: "writing"; path: string }
  /** The graphs `model` runs on this backend were missing: `done` of `total` bytes fetched from the hub before its load. */
  | { type: "downloading"; model: string; done: number; total: number }
  | { type: "vram"; usage: number; budget: number; limit: number }
  /** `batch`: chunks/windows per run of a batched model (MDX-Net, VR): the asked batch or the largest smaller one whose bound fits; null for staged models. */
  | { type: "planned"; estimate: number; budget: number; runsPerChunk: number; batch: number | null };

/** The `job` event; `file` is the queue item id. */
export type JobEvent =
  | { type: "file"; file: number }
  | { type: "engine"; file: number; event: EngineEvent }
  | { type: "fileDone"; file: number; result: FileResult }
  | { type: "done" }
  | { type: "cancelled" }
  /** `memory`: the memory guard refused or stopped the job, or the model's plan does not fit the VRAM limit. `gpu`: GPU safety stopped it. */
  | { type: "failed"; message: string; memory: boolean; gpu: GpuStop | null };

/** Why GPU safety stopped a job: a lost GPU device or the lockout after one (`fault`), or a graph never proven on the backend. */
export type GpuStop = "fault" | "unproven";

export type QueueItemState =
  | { kind: "queued" }
  | { kind: "running" }
  | { kind: "done"; result: FileResult }
  /** `memory`: the memory guard stopped it (VRAM over the job limit, or RAM/commit under the floor), or the model's plan does not fit the VRAM limit. `gpu`: GPU safety stopped it (the job ends). */
  | { kind: "failed"; message: string; memory: boolean; gpu: GpuStop | null }
  | { kind: "cancelled" };

export interface QueueItem {
  id: number;
  path: string;
  state: QueueItemState;
}

/** The `queue` event and `queue_snapshot`: the backend queue after every change. */
export interface QueueSnapshot {
  items: QueueItem[];
  paused: boolean;
  /** A job's worker is alive. */
  running: boolean;
}

/** SAM-Audio settings (`sam_audio::SamOptions`). */
export interface SamOptions {
  /** Midpoint ODE steps (two model runs each); 16 is the model's own. */
  steps: number;
  chunkSeconds: number;
  overlapSeconds: number;
  seed: number;
  /** Separate the mono downmix, as SAM-Audio itself does: half the work, mono stems. */
  mono: boolean;
}

/** A multi-stem MDX-C model, or a SAM-Audio model: UVR's stem selector applies (every stem, or one and its complement). */
export function isMultiStem(m: CatalogModel | undefined): boolean {
  return m?.family === "samAudio" || (m?.family === "mdxC" && m.outputs.length > 2);
}

/** "Vocals / Instrumental", or "5 stems: Kick, Snare, …". */
export function stemSummary(stems: string[]): string {
  return stems.length <= 2 ? stems.join(" / ") : `${stems.length} stems: ${stems.join(", ")}`;
}

/** Output-type groups in list order; other single-instrument models get their instrument's name, after these. */
const OUTPUT_GROUPS = ["Vocals / Instrumental", "Multi-stem", "Drums", "Drum parts", "Bass", "Guitar", "Piano", "Other"] as const;
const OUTPUT_GROUPS_LAST = ["Echo & reverb", "Noise", "Crowd", "Speech / Music / Effects", "Similarity", "Restoration"] as const;

/** The kind of output a model writes, from its stems ("No Drums" counts as Drums; an instrument and "Other", as a
 * two-instrument model's manifest lists them, counts as that instrument): the model lists' groups. */
export function outputGroup(family: Family, stems: readonly string[]): string {
  if (family === "apollo") return "Restoration";
  let base = [...new Set(stems.map((s) => s.replace(/^no\s+/i, "").toLowerCase()))];
  if (base.length === 2 && base.includes("other")) base = base.filter((s) => s !== "other");
  const has = (s: string) => base.includes(s);
  if (has("kick") || has("snare")) return "Drum parts";
  if (has("speech") || has("dialog") || has("effects")) return "Speech / Music / Effects";
  if (base.length > 2 || (base.length === 2 && !(has("vocals") && has("instrumental")))) return "Multi-stem";
  if (has("vocals") || has("instrumental")) return "Vocals / Instrumental";
  if (has("reverb") || has("echo") || has("dry")) return "Echo & reverb";
  const one = base[0];
  if (one === undefined) return "Other";
  return one.charAt(0).toUpperCase() + one.slice(1);
}

/** List order of `outputGroup` names. */
export function compareOutputGroups(a: string, b: string): number {
  const rank = (g: string) => {
    const i = (OUTPUT_GROUPS as readonly string[]).indexOf(g);
    if (i >= 0) return i;
    const j = (OUTPUT_GROUPS_LAST as readonly string[]).indexOf(g);
    return j >= 0 ? 1000 + j : 500;
  };
  return rank(a) - rank(b) || a.localeCompare(b);
}

export function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path;
}

export const GIB = 1024 ** 3;
/** VRAM a job leaves free under an OS budget: a quarter of it, at least 1 GB (`gpu::Gpu::headroom`). */
export function vramHeadroom(budget: number): number {
  return Math.max(GIB, Math.floor(budget / 4));
}
/** The most a VRAM limit set by hand may be: the OS budget minus 1 GB (`gpu::Gpu::ceiling`). */
export function vramCeiling(budget: number): number {
  return Math.max(0, budget - GIB);
}

export function formatGb(bytes: number): string {
  return `${(bytes / GIB).toFixed(1)} GB`;
}

/** File sizes: GB with two decimals from 1 GB, else whole MB (at least 1). */
export function formatBytes(bytes: number): string {
  return bytes >= GIB ? `${(bytes / GIB).toFixed(2)} GB` : `${Math.max(1, Math.round(bytes / 1024 ** 2))} MB`;
}

export function errorText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}

/** A command's answer with its failure as a value: async memos made with `loadingValue: null` show it in place. */
export type Settled<T> = { ok: true; value: T } | { ok: false; error: string };

export function settle<T>(p: Promise<T>): Promise<Settled<T>> {
  return p.then<Settled<T>, Settled<T>>(
    (value) => ({ ok: true, value }),
    (e: unknown) => ({ ok: false, error: errorText(e) }),
  );
}

/** The answer; undefined while loading or on failure. */
export function settledValue<T>(r: Settled<T> | null): T | undefined {
  return r?.ok ? r.value : undefined;
}

/** The failure; null while loading or on success. */
export function settledError(r: Settled<unknown> | null): string | null {
  return r && !r.ok ? r.error : null;
}

export const AUDIO_EXTENSIONS = ["wav", "flac", "mp3", "m4a", "aac", "ogg", "oga", "aif", "aiff"];

/** A GPU fault the safety ledger recorded; `time` in Unix seconds. */
export interface GpuFault {
  kind: "deviceLost" | "processEnded";
  graph: string;
  file: string;
  backend: Backend;
  adapter: string;
  message: string;
  pid: number;
  time: number;
}

/** The models folder's GPU safety ledger (`.gpu-safety.json`). */
export interface GpuSafetyInfo {
  ledger: {
    path: string;
    /** The fault that locked GPU work; null = GPU work allowed. */
    lockout: GpuFault | null;
    faults: GpuFault[];
    pending: { file: string; backend: Backend; pid: number; time: number }[];
    /** Proofs recorded on this machine. */
    proofs: unknown[];
  };
  /** This process lost its GPU device: GPU work needs an app restart. */
  restart: GpuFault | null;
}

export const api = {
  systemInfo: () => invoke<SystemInfo>("system_info"),
  vram: (adapter: number) => invoke<VramState>("vram", { adapter }),
  scanModels: () => invoke<CatalogModel[]>("scan_models"),
  modelsLocation: () => invoke<ModelsLocation>("models_location"),
  startJob: (request: StartJob) => invoke<void>("start_job", { request }),
  cancelJob: () => invoke<void>("cancel_job"),
  queueSnapshot: () => invoke<QueueSnapshot>("queue_snapshot"),
  queueAdd: (paths: string[]) => invoke<void>("queue_add", { paths }),
  queueRemove: (ids: number[]) => invoke<void>("queue_remove", { ids }),
  queueReorder: (id: number, to: number) => invoke<void>("queue_reorder", { id, to }),
  queueRetry: (id: number) => invoke<void>("queue_retry", { id }),
  queueCancel: (id: number) => invoke<void>("queue_cancel", { id }),
  queuePause: (paused: boolean) => invoke<void>("queue_pause", { paused }),
  unloadModel: () => invoke<void>("unload_model"),
  gpuSafety: () => invoke<GpuSafetyInfo>("gpu_safety"),
  /** Clears the GPU lockout; `faults` also forgets the recorded faults. */
  clearGpuLockout: (faults: boolean) => invoke<GpuSafetyInfo>("clear_gpu_lockout", { faults }),
  /** settings.json next to the executable (SABITORI_SETTINGS); null = no file yet. */
  loadSettings: () => invoke<Record<string, unknown> | null>("load_settings"),
  saveSettings: (settings: unknown) => invoke<void>("save_settings", { settings }),
  waveform: (path: string, columns: number) => invoke<Peaks>("waveform", { path, columns }),
  /** Lets the asset protocol serve queue item `id`'s input and outputs (`convertFileSrc`). */
  allowMedia: (id: number) => invoke<void>("allow_media", { id }),
  onJob: (fn: (e: JobEvent) => void): Promise<UnlistenFn> => listen<JobEvent>("job", (e) => fn(e.payload)),
  onQueue: (fn: (s: QueueSnapshot) => void): Promise<UnlistenFn> => listen<QueueSnapshot>("queue", (e) => fn(e.payload)),
};
