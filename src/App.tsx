import { affects, createEffect, createMemo, createSignal, createStore, flush, isPending, onFlush, onSettled, reconcile, refresh, Show } from "solid-js";
import { open } from "@tauri-apps/plugin-dialog";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { Banner, Button, GroupBox, Icon, IconText, Inspector, Loading as Spinner, PathField, ProgressBar, SegmentedSwitch, Select, Switch, type SelectOption } from "soulwindow/solid";
import { LcdDigits, MenuBar, Splitter } from "soulwindow/solid/pro";
import {
  api,
  AUDIO_EXTENSIONS,
  errorText,
  FAMILY_LABELS,
  formatBytes,
  formatGb,
  GIB,
  settle,
  settledError,
  settledValue,
  type Settled,
  vramCeiling,
  vramHeadroom,
  type Backend,
  fileName,
  isMultiStem,
  compareOutputGroups,
  outputGroup,
  stemSummary,
  type JobEvent,
  type OutputFormat,
  type Priority,
  type StemChoice,
  type SystemInfo,
  type CatalogModel,
  type ModelsLocation,
  type GpuSafetyInfo,
} from "./api";
import { sw, swSignals } from "./theme";
import { ManageModels } from "./ManageModels";
import { Update } from "./Update";
import { faultText, GpuSafety } from "./GpuSafety";
import { downloadApi, type HubIndex } from "./downloadApi";
import { Models } from "./Models";
import { createQueue, QueueList } from "./Queue";
import { buildRecipe, DROPPED_SETTINGS, ensembleMembers, isAllStems, RECIPE_DEFAULTS, RecipePanel, type RecipeSettings } from "./Recipe";
import { apolloExport, ApolloOptionsPanel, FAMILY_DEFAULTS, SamOptionsPanel, VrOptionsPanel, type FamilySettings } from "./FamilyOptions";
import { machine, PRESET_LABELS, presetResources, type ResourcePreset, type Resources } from "./resources";
import { createSettingsSaver, type LoadedSettings } from "./settingsFile";
import { VramMeter } from "./VramMeter";
import { createPlayer, formatTime, Lanes } from "./Player";
import { Row } from "./Row";
import { ModelPicker, type GroupedOption, type OptionGroup, type PickerSection } from "./ModelPicker";

const FORMATS: { id: string; label: string; format: OutputFormat }[] = [
  { id: "wav16", label: "WAV · 16-bit", format: { kind: "wav", bits: 16 } },
  { id: "wav24", label: "WAV · 24-bit", format: { kind: "wav", bits: 24 } },
  { id: "wav32f", label: "WAV · 32-bit float", format: { kind: "wav", bits: 32 } },
  { id: "flac16", label: "FLAC · 16-bit", format: { kind: "flac", bits: 16 } },
  { id: "flac24", label: "FLAC · 24-bit", format: { kind: "flac", bits: 24 } },
  { id: "mp3-320", label: "MP3 · 320 kbps", format: { kind: "mp3", kbps: 320 } },
  { id: "mp3-192", label: "MP3 · 192 kbps", format: { kind: "mp3", kbps: 192 } },
  { id: "mp3-128", label: "MP3 · 128 kbps", format: { kind: "mp3", kbps: 128 } },
];

/** UVR's MDX-Net overlap choices; "" is its "Default" (chunks overlap by n_fft). */
const OVERLAPS = ["", "0.25", "0.5", "0.75", "0.99"];

const OVERLAP_TIP = "More overlap: smoother joins between chunks, more model runs.";

interface Settings extends RecipeSettings, FamilySettings {
  backend: Backend;
  adapter: number;
  /** 0 = every logical core. */
  cpuThreads: number;
  dmlGraphFusion: boolean;
  webgpuVulkan: boolean;
  /** 0 = the most allowed: OS budget minus the headroom. */
  vramCapGb: number;
  batch: number;
  keepLoaded: boolean;
  priority: Priority;
  /** Eco / Balanced / Max derive the knobs above from the machine; Custom uses them. */
  resourcePreset: ResourcePreset;
  /** UVR install folder; "" = SABITORI_UVR_DIR. Only Models › Import models reads it. */
  uvrDir: string;
  /** Models folder (`catalog::models_dir`, which the CLI reads too); "" = `models/` next to the executable. */
  modelsDir: string;
  /** A multi-stem model's one stem (UVR's stem selector); "" = every stem. Kept across models that lack it. */
  mdxcStem: string;
  /** View › Model list: one list grouped by family, or a family select then a model select. */
  modelPicker: "flat" | "tiered";
  /** Help › Check for updates at startup: look up the latest release once per start (off: only when asked). */
  checkUpdates: boolean;
  /** Queue dock width and player lanes height, px (their splitters). */
  queueWidth: number;
  playerHeight: number;
  /** Path of the selected model; "" = first ready model. */
  model: string;
  overlap: string;
  /** UVR "Overlap" for MDX-C models (chunks every chunk/N); UVR's default is 2. */
  mdxcOverlap: number;
  denoise: boolean;
  invertSpec: boolean;
  stems: StemChoice;
  format: string;
  normalize: boolean;
  /** Where stems go: next to each input, or `outDir`. */
  outMode: "next" | "custom";
  /** The custom output folder, kept while "Next to input" is chosen; "" = none picked yet. */
  outDir: string;
}

/** `next` with the unchanged entries of `prev`: Select keys its options by identity, so a rebuilt list (a VRAM poll, a
 * rescan) would recreate every row. */
function keepOptions(prev: SelectOption[] | undefined, next: SelectOption[]): SelectOption[] {
  return next.map((o) => prev?.find((p) => p.value === o.value && p.label === o.label) ?? o);
}

/** Earlier settings files: knob values from before the presets stay as Custom, a chosen output folder becomes Custom,
 * and the chain fields the app no longer sets are dropped. */
function savedSettings(saved: LoadedSettings): Partial<Settings> {
  if (!saved.value) return {};
  const v: Record<string, unknown> = { ...saved.value };
  for (const key of DROPPED_SETTINGS) delete v[key];
  if (!("resourcePreset" in v)) v.resourcePreset = "custom";
  if (!("outMode" in v)) v.outMode = typeof v.outDir === "string" && v.outDir ? "custom" : "next";
  return v as Partial<Settings>;
}

/** Model-list value prefix of a hub model not downloaded yet (`hub:<export dir>`). */
const HUB_PREFIX = "hub:";

/** The last two components of a folder path, for menu labels (menu rows are one line). */
function shortPath(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts.length > 2 ? `…\\${parts.slice(-2).join("\\")}` : path;
}

/** Focus is in a text control: Space types there. */
function typing(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName));
}

export function App(props: { saved: LoadedSettings }) {
  // Async memos born with `null`: nothing suspends while the first answer is in flight, and failures are values.
  const infoResult = createMemo<Settled<SystemInfo> | null>(() => settle(api.systemInfo()), { loadingValue: null });
  const info = () => settledValue(infoResult());
  const [settings, setSettings] = createStore<Settings>({
    backend: "directml",
    adapter: 0,
    cpuThreads: 0,
    dmlGraphFusion: true,
    webgpuVulkan: false,
    vramCapGb: 0,
    batch: 1,
    keepLoaded: true,
    priority: "normal",
    resourcePreset: "balanced",
    uvrDir: "",
    modelsDir: "",
    mdxcStem: "",
    modelPicker: "flat",
    checkUpdates: false,
    queueWidth: 300,
    playerHeight: 168,
    model: "",
    overlap: "",
    mdxcOverlap: 2,
    denoise: false,
    invertSpec: false,
    stems: "both",
    format: "wav16",
    normalize: false,
    outMode: "next",
    outDir: "",
    ...RECIPE_DEFAULTS,
    ...FAMILY_DEFAULTS,
    ...savedSettings(props.saved),
  });
  // Labels the engine's model paths (`modelName` is defined below).
  const queue = createQueue((path) => modelName(path));
  /** A job's worker is alive; files added meanwhile join it. */
  const busy = () => queue.snap.running;
  const [status, setStatus] = createSignal("Add audio files, pick a model, press Separate.");
  const [error, setError] = createSignal<string | null>(() => props.saved.error);
  /** Idle: the poll; during a job: the engine's `vram` events (`limit` is the job's). */
  const [vram, setVram] = createSignal<{ usage: number; budget: number; limit?: number } | null>(null);
  const [peak, setPeak] = createSignal<number | null>(null);
  /** The loaded model's plan; `bound`: the usage it may reach (absolute). */
  const [plan, setPlan] = createSignal<{ bound: number; budget: number; runsPerChunk: number } | null>(null);
  /** Why the memory guard refused the last job (`failed` with `memory`). */
  const [jobTrip, setJobTrip] = createSignal<string | null>(null);
  /** GPU safety: the ledger's lockout (or this session's lost device), and why the last job stopped for it. */
  const [gpuLock, setGpuLock] = createSignal<string | null>(null);
  const [gpuStop, setGpuStop] = createSignal<string | null>(null);
  const [gpuSafetyOpen, setGpuSafetyOpen] = createSignal(false);
  const onGpuSafety = (i: GpuSafetyInfo) => {
    const f = i.restart ?? i.ledger.lockout;
    setGpuLock(f ? `${i.restart ? "Restart needed: " : ""}${faultText(f)}` : null);
    if (!f) setGpuStop(null);
  };
  api.gpuSafety().then(onGpuSafety, () => {});
  const [selectedItem, setSelectedItem] = createSignal<number | null>(null);
  const [dragging, setDragging] = createSignal(false);
  const [importOpen, setImportOpen] = createSignal(false);
  const [manageOpen, setManageOpen] = createSignal(false);
  const [updateOpen, setUpdateOpen] = createSignal(false);
  /** A newer release the startup check found. */
  const [updateAvailable, setUpdateAvailable] = createSignal<string | null>(null);
  // Only with Help › Check for updates at startup on: one look-up per start (or when it is switched on). A failed
  // check (offline, a build from source) stays silent; Help › Check for updates… shows why.
  let updateChecked = false;
  createEffect(
    () => settings.checkUpdates,
    (on) => {
      if (!on || updateChecked) return;
      updateChecked = true;
      downloadApi
        .updateCheck()
        .then((p) => setUpdateAvailable(p.newer ? p.latest : null))
        .catch(() => {});
    },
  );
  /** A hub model picked in the model list whose manifest is being installed. */
  const [installing, setInstalling] = createSignal<string | null>(null);
  /** Pane sizes while a splitter drags; saved to the settings when it lets go. */
  const [queueWidth, setQueueWidth] = createSignal(settings.queueWidth);
  const [playerHeight, setPlayerHeight] = createSignal(settings.playerHeight);
  /** The OS budget, else the adapter's dedicated VRAM. */
  const vramBudget = () => vram()?.budget ?? adapterInfo()?.dedicated ?? 0;
  /** The default most a job may use: the budget minus the headroom. */
  const maxVram = () => Math.max(0, vramBudget() - vramHeadroom(vramBudget()));

  const save = createSettingsSaver(setError);
  const update = (patch: Partial<Settings>) => {
    setSettings((s) => {
      const draft = s as unknown as Record<string, unknown>;
      for (const [key, value] of Object.entries(patch)) {
        // Arrays and objects (ensemble models, VR options) merge in place: a fresh container would re-run every reader of it.
        if (typeof value === "object" && value !== null) reconcile(value, null)(draft[key]);
        else draft[key] = value;
      }
    });
    // The save serializes the store: apply the write first.
    flush();
    save(settings);
  };
  /** A manual edit of a knob: the current values with the change, as Custom. */
  const updateResource = (patch: Partial<Resources>) => update({ ...resources(), ...patch, resourcePreset: "custom" });
  /** The VRAM a job may use now: the cap, never above the OS budget minus 1 GB; else the default. */
  const jobLimit = () => vram()?.limit ?? (resources().vramCapGb > 0 ? Math.min(resources().vramCapGb * GIB, vramCeiling(vramBudget())) : maxVram());
  /** The memory-guard stop of the last job, or of the newest item it stopped. */
  const trip = createMemo(() => {
    const stopped = queue.snap.items.filter((it) => it.state.kind === "failed" && it.state.memory);
    const last = stopped[stopped.length - 1]?.state;
    return jobTrip() ?? (last?.kind === "failed" ? last.message : null);
  });
  /** The UVR folder Models › Import models reads; running models never needs it. */
  const uvrDir = () => settings.uvrDir || info()?.uvrDir || "";
  // The models dir's exports; rescanned after imports and on Models › Rescan models.
  const catalogResult = createMemo<Settled<CatalogModel[]> | null>(() => settle(api.scanModels()), { loadingValue: null });
  const catalog = () => settledValue(catalogResult());
  const locationResult = createMemo<Settled<ModelsLocation> | null>(() => settle(api.modelsLocation()), { loadingValue: null });
  const modelsLocation = () => settledValue(locationResult());
  // The hub's models, for the model list's not-yet-downloaded entries; offline, the list shows the models folder only.
  const hubResult = createMemo<Settled<HubIndex> | null>(() => settle(downloadApi.hubIndex()), { loadingValue: null });
  const hub = () => settledValue(hubResult());
  /** `affects`: the rescan reads as pending (`isPending`) until it lands. After the pending flush: the caller's own
   * writes (a dialog's end of import) land at once instead of waiting with the scan. */
  const rescan = () =>
    onFlush(() => {
      affects(catalogResult);
      void refresh(catalogResult);
      void refresh(locationResult);
      void refresh(hubResult);
    });
  const readyModels = createMemo(() => (catalog() ?? []).filter((m) => m.runPath !== null));
  const selected = () => readyModels().find((m) => m.runPath === settings.model) ?? readyModels()[0];
  const ensembleMode = () => settings.recipeKind === "ensemble";
  /** The recipe's main models. */
  const recipeModels = createMemo(() => (ensembleMode() ? ensembleMembers(readyModels(), settings) : selected() ? [selected()!] : []));
  const families = createMemo(() => new Set(recipeModels().map((m) => m.family)));
  /** The selected multi-stem model's chosen stem (UVR's stem selector); null = every stem, or no such model. */
  const mdxcStem = () => {
    const m = selected();
    return !ensembleMode() && isMultiStem(m) && m!.outputs.includes(settings.mdxcStem) ? settings.mdxcStem : null;
  };
  /** Two-stem output: stem choice applies (multi-stem models writing every stem and 4-stem ensembles write them all). */
  const twoStem = () =>
    ensembleMode() ? !isAllStems(settings) : selected()?.family !== "apollo" && (!isMultiStem(selected()) || mdxcStem() !== null);
  /** Spectral inversion applies to some main model writing a secondary stem. */
  const invertible = () =>
    recipeModels().some((m) => m.family !== "apollo" && (!isMultiStem(m) || (!ensembleMode() && mdxcStem() !== null)));
  /** The stems the single model's run writes, after the stem selector and the stem choice. */
  const writes = () => {
    const m = selected();
    if (!m || ensembleMode()) return [];
    const stem = mdxcStem();
    const pair = stem !== null ? [stem, m.complements[m.outputs.indexOf(stem)]!] : m.outputs;
    if (pair.length !== 2 || !twoStem() || settings.stems === "both") return pair;
    return [settings.stems === "primary" ? pair[0]! : pair[1]!];
  };
  /** Catalog name of an engine path (run path or one of its exports). */
  const modelName = (path: string) =>
    (catalog() ?? []).find((m) => m.runPath === path || m.converted.some((c) => c.dir === path))?.name ?? fileName(path);
  /** The job's recipe; null while it cannot run (no model, an ensemble of fewer than two). Apollo runs the export of the chosen chunk size. */
  const jobRecipe = createMemo(() => {
    const m = selected();
    const path = m?.family === "apollo" ? apolloExport(m, settings.apolloChunk)?.dir : m?.runPath;
    return buildRecipe(settings, path, readyModels());
  });
  const gpu = () => settings.backend !== "cpu";
  const adapterInfo = () => info()?.adapters?.find((a) => a.index === settings.adapter);
  /** Windows with one GPU: the engine refuses Vulkan when the adapter orders could differ. */
  const vulkanAllowed = () => info()?.adapters?.filter((a) => !a.software).length === 1;
  /** The knobs a job runs with: the preset's on this machine, or the user's (Custom). */
  const resources = createMemo<Resources>(() =>
    settings.resourcePreset === "custom"
      ? { vramCapGb: settings.vramCapGb, cpuThreads: settings.cpuThreads, batch: settings.batch, keepLoaded: settings.keepLoaded, priority: settings.priority }
      : presetResources(settings.resourcePreset, machine(maxVram(), info()?.cpuThreads ?? 1)),
  );
  const vramLimitOptions = createMemo<SelectOption[]>((prev) =>
    keepOptions(prev, [
      { value: "0", label: `Default (${formatGb(maxVram())})` },
      // Half-GB steps up to the ceiling; past the default the job leaves less than the headroom free.
      ...Array.from({ length: Math.max(0, Math.floor((vramCeiling(vramBudget()) / GIB) * 2) - 1) }, (_, i) => {
        const gb = (i + 2) / 2;
        return { value: String(gb), label: gb * GIB > maxVram() ? `${gb} GB · ${formatGb(vramBudget() - gb * GIB)} left free` : `${gb} GB` };
      }),
    ]),
  );
  /** The hub's default export of each model with no export in the models folder; picking one installs it. */
  const hubOnly = createMemo(() => {
    const local = new Set((catalog() ?? []).flatMap((m) => [m.file, ...m.converted.map((c) => fileName(c.dir))]));
    return (hub()?.models ?? []).flatMap((m) => {
      const e = m.exports.find((x) => x.default);
      return e && !e.installed && !local.has(e.dir) && !local.has(m.source.file) ? [{ model: m, export: e }] : [];
    });
  });
  /** The hub listing of the export at `path` (a catalog run path), when the hub carries it. */
  const hubExportOf = (path: string) => {
    const dir = fileName(path);
    for (const m of hub()?.models ?? []) for (const e of m.exports) if (e.dir === dir) return e;
    return undefined;
  };
  /** Per output type (`outputGroup`, in list order; the catalog is sorted by family, then name): the models folder's
   * models and the hub's models not downloaded yet; each entry names what it writes and its family. */
  const typeModels = createMemo(() => {
    const byType = new Map<string, { ready: GroupedOption[]; hub: GroupedOption[] }>();
    const at = (type: string) => byType.get(type) ?? byType.set(type, { ready: [], hub: [] }).get(type)!;
    for (const m of readyModels()) {
      const stems = m.family === "apollo" ? "restores audio" : stemSummary(m.outputs);
      const kind = m.converted[0]?.modelType || FAMILY_LABELS[m.family];
      at(outputGroup(m.family, m.outputs)).ready.push({ value: m.runPath!, label: m.name, detail: `${stems} · ${kind}`, title: `${m.name}\n${m.file} (${kind})\nWrites: ${stems}` });
    }
    for (const { model: m, export: e } of hubOnly()) {
      const stems = m.family === "apollo" ? "restores audio" : stemSummary(m.stems);
      const kind = m.modelType || FAMILY_LABELS[m.family];
      const size = formatBytes(e.sizes[settings.backend]);
      at(outputGroup(m.family, m.stems)).hub.push({
        value: `${HUB_PREFIX}${e.dir}`,
        label: m.name,
        detail: `${stems} · ${kind} · ${size}`,
        title: `${m.name}\n${m.source.file} (${kind}) by ${m.author} (license: ${m.license})\nWrites: ${stems}\nNot downloaded: picking it fetches its manifest; its first job downloads up to ${size} for ${settings.backend}.`,
      });
    }
    return [...byType].sort(([a], [b]) => compareOutputGroups(a, b)).map(([label, f]) => ({ label, ...f }));
  });
  /** Every output type's models, downloaded first (the tiered picker's types). */
  const modelGroups = createMemo<OptionGroup[]>(() => typeModels().map((f) => ({ label: f.label, options: [...f.ready, ...f.hub] })));
  /** The model picker's sections: downloaded and not downloaded, each by output type; `type` keeps one type, unlabelled. */
  function modelSections(type?: string): PickerSection[] {
    const types = type === undefined ? typeModels() : typeModels().filter((f) => f.label === type);
    const label = (l: string) => (type === undefined ? l : "");
    return [
      { label: "Downloaded", groups: types.map((f) => ({ label: label(f.label), options: f.ready })).filter((g) => g.options.length > 0) },
      { label: "Not downloaded", groups: types.map((f) => ({ label: label(f.label), options: f.hub })).filter((g) => g.options.length > 0) },
    ];
  }
  /** Tiered picker: the selected model's output-type group (its models), and the types to pick from. */
  const typeGroup = () => modelGroups().find((g) => g.label === (selected() ? outputGroup(selected()!.family, selected()!.outputs) : undefined)) ?? modelGroups()[0];
  const resourceSummary = () => {
    const r = resources();
    return [
      gpu() ? (r.vramCapGb > 0 ? `VRAM ≤ ${r.vramCapGb} GB` : `VRAM max ${formatGb(maxVram())}`) : null,
      `${r.cpuThreads || (info()?.cpuThreads ?? "all")} threads`,
      `batch ${r.batch}`,
      r.keepLoaded ? "keeps model" : "unloads model",
      r.priority === "normal" ? "normal priority" : "below normal",
    ]
      .filter(Boolean)
      .join(" · ");
  };
  /** The meter's reading; null on CPU or without a VRAM reading. */
  const meter = createMemo(() => {
    const v = vram();
    if (!v || !gpu()) return null;
    const limit = jobLimit();
    return { usage: v.usage, budget: v.budget, limit, capped: limit < v.budget - vramHeadroom(v.budget), planBound: plan()?.bound ?? null, peak: peak(), trip: trip() };
  });
  const selectedQueueItem = createMemo(() => queue.snap.items.find((i) => i.id === selectedItem()));
  const player = createPlayer(selectedQueueItem);
  const queuedCount = () => queue.snap.items.filter((it) => it.state.kind === "queued").length;
  /** Why a job cannot start at all; null = it can. */
  const runBlock = () =>
    !info()
      ? "Reading the devices…"
      : !jobRecipe()
        ? ensembleMode()
          ? "Pick two or more ensemble models."
          : "No model ready: pick one in the model list, or Models › Manage models… / Import models…"
        : busy()
          ? "A job is running"
          : null;
  /** Why Separate is off; null = it can run. */
  const separateBlock = () => (busy() ? null : runBlock()) ?? (queuedCount() === 0 ? "Nothing queued: add files, or requeue a processed one." : null);

  function addFiles(paths: string[]) {
    const audio = paths.filter((p) => AUDIO_EXTENSIONS.includes(p.split(".").pop()?.toLowerCase() ?? ""));
    if (audio.length) queue.add(audio).catch((e) => setError(errorText(e)));
  }

  async function browseFiles() {
    const picked = await open({ multiple: true, filters: [{ name: "Audio", extensions: AUDIO_EXTENSIONS }] });
    if (picked) addFiles(picked);
  }

  /** Picks the models folder (`dir` "" = the default next to the executable), saves it at once (the engine reads the
   * settings file), then rescans. */
  async function setModelsDir(dir: string) {
    if (busy()) return;
    update({ modelsDir: dir });
    try {
      await api.saveSettings(settings);
    } catch (e) {
      setError(`Saving settings: ${errorText(e)}`);
    }
    rescan();
  }

  async function browseModelsDir() {
    const dir = await open({ directory: true, multiple: false, title: "Models folder", defaultPath: modelsLocation()?.dir });
    if (dir) await setModelsDir(dir);
  }

  /** The model select's tooltip: the source file, what it writes and what its first job still downloads. */
  function modelTitle(): string {
    const m = selected();
    if (!m) return "Model";
    const missing = m.runPath ? (hubExportOf(m.runPath)?.missing[settings.backend] ?? 0) : 0;
    const download = missing > 0 ? `\nThe first job downloads up to ${formatBytes(missing)} of graphs for ${settings.backend}.` : "";
    return `${m.file}\nWrites: ${m.family === "apollo" ? "restores audio" : stemSummary(m.outputs)}${download}`;
  }

  /** Picks a model of the list: a hub model not downloaded yet is installed by its manifest first. */
  async function pickModel(value: string) {
    if (!value.startsWith(HUB_PREFIX)) {
      update({ model: value });
      return;
    }
    const dir = value.slice(HUB_PREFIX.length);
    setInstalling(dir);
    try {
      update({ model: await downloadApi.installModel(dir) });
      rescan();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setInstalling(null);
    }
  }

  async function browseUvrDir() {
    if (busy()) return;
    const dir = await open({ directory: true, multiple: false, title: "Ultimate Vocal Remover folder" });
    if (dir) update({ uvrDir: dir });
  }

  /** Picks the custom output folder and switches to it; a cancelled pick changes nothing. */
  async function browseOutDir() {
    if (busy()) return;
    const dir = await open({ directory: true, multiple: false, title: "Output folder", defaultPath: settings.outDir || undefined });
    if (dir) update({ outDir: dir, outMode: "custom" });
  }

  /** Runs the queued files, or only the queue items `only` (processed ones run again). */
  async function separate(only?: number[]) {
    const sys = info();
    const recipe = jobRecipe();
    if (!recipe || !sys || busy() || (!only && !queue.hasQueued())) return;
    setError(null);
    setPeak(null);
    setPlan(null);
    setJobTrip(null);
    setGpuStop(null);
    const res = resources();
    queue.begin(only);
    // Before the call: the job's own events (a start refused on memory, a quick `done`) can arrive before it returns.
    setStatus(recipe.kind === "ensemble" ? `Ensemble of ${recipe.models.length} models…` : `Separating with ${selected()!.name}…`);
    try {
      await api.startJob({
        recipe,
        backend: settings.backend,
        adapter: settings.adapter,
        cpuThreads: res.cpuThreads || sys.cpuThreads,
        dmlGraphFusion: settings.dmlGraphFusion,
        webgpuVulkan: settings.webgpuVulkan && vulkanAllowed(),
        batch: res.batch,
        overlap: settings.overlap ? Number(settings.overlap) : null,
        mdxcOverlap: settings.mdxcOverlap,
        mdxcStem: mdxcStem(),
        apolloOverlap: settings.apolloOverlap,
        vr: settings.vr,
        sam: settings.sam,
        denoise: settings.denoise,
        invertSpec: settings.invertSpec,
        stems: twoStem() ? settings.stems : "both",
        format: (FORMATS.find((f) => f.id === settings.format) ?? FORMATS[0]!).format,
        normalize: settings.normalize,
        outDir: settings.outMode === "custom" && settings.outDir ? settings.outDir : null,
        vramCap: gpu() && res.vramCapGb > 0 ? res.vramCapGb * GIB : null,
        keepLoaded: res.keepLoaded,
        priority: res.priority,
        only,
      });
    } catch (e) {
      setStatus("Failed.");
      setError(errorText(e));
    }
  }

  function onJob(e: JobEvent) {
    queue.onJob(e);
    switch (e.type) {
      case "file": {
        const it = queue.snap.items.find((i) => i.id === e.file);
        setStatus(`Separating ${it ? fileName(it.path) : "…"}`);
        break;
      }
      case "engine": {
        const ev = e.event;
        if (ev.type === "vram") {
          setVram({ usage: ev.usage, budget: ev.budget, limit: ev.limit });
          setPeak((p) => Math.max(p ?? 0, ev.usage));
        } else if (ev.type === "planned") {
          // `budget` is the limit minus the usage when the model loaded: the bound in absolute usage is limit − budget + estimate.
          setPlan({ bound: jobLimit() - ev.budget + ev.estimate, budget: ev.budget, runsPerChunk: ev.runsPerChunk });
        }
        break;
      }
      case "done": {
        const { failed, total } = queue.jobFailures();
        setStatus(failed ? `Done · ${failed} of ${total} ${total === 1 ? "file" : "files"} failed.` : "Done.");
        break;
      }
      case "cancelled":
        setStatus("Cancelled; the remaining files stay queued.");
        break;
      case "failed":
        setStatus(
          e.gpu === "fault"
            ? "Stopped: GPU work is locked (Models › GPU safety…)."
            : e.gpu === "unproven"
              ? "Stopped: the model never ran on this backend; use another backend or CPU."
              : e.memory
                ? "Stopped on memory."
                : "Failed.",
        );
        setError(e.message);
        if (e.memory) setJobTrip(e.message);
        if (e.gpu) setGpuStop(e.message);
        if (e.gpu === "fault") api.gpuSafety().then(onGpuSafety, () => {});
        break;
    }
  }

  function onKey(ev: KeyboardEvent) {
    const ctrl = ev.ctrlKey || ev.metaKey;
    if (ctrl && ev.key.toLowerCase() === "o") {
      ev.preventDefault();
      void browseFiles();
    } else if (ctrl && ev.key === "Enter") {
      ev.preventDefault();
      void separate();
    } else if (ev.key === "Escape" && busy()) {
      void api.cancelJob();
    } else if (ev.key === " " && !ctrl && !ev.defaultPrevented && !typing(ev.target)) {
      ev.preventDefault();
      player.toggle();
    }
  }

  onSettled(() => {
    window.addEventListener("keydown", onKey);
    // VRAM of the selected adapter while idle (jobs report their own readings).
    const timer = window.setInterval(() => {
      if (!info()?.adapters || busy()) return;
      api.vram(settings.adapter).then(setVram, () => setVram(null));
    }, 1000);
    const unlisten = [
      api.onJob(onJob),
      // Files dropped anywhere on the window join the queue.
      getCurrentWebview().onDragDropEvent((ev) => {
        const p = ev.payload;
        if (p.type === "enter" || p.type === "over") {
          setDragging(true);
        } else {
          setDragging(false);
          if (p.type === "drop") addFiles(p.paths);
        }
      }),
    ];
    return () => {
      window.removeEventListener("keydown", onKey);
      window.clearInterval(timer);
      unlisten.forEach((u) => void u.then((f) => f()));
    };
  });

  return (
    <div class={["daw-app", { "ds-drop-active": dragging() }]}>
      <MenuBar
        brand={
          <>
            <span class="daw-brand-icon st-logo" aria-hidden="true" />
            Sabitori
          </>
        }
        menus={[
          {
            label: "File",
            items: [
              { label: "Add audio files…", shortcut: "Ctrl+O", action: () => void browseFiles() },
              { label: "Clear finished", action: () => void queue.clearFinished() },
              { label: "Clear all", action: () => void queue.clearAll() },
              "separator",
              { label: "Separate", shortcut: "Ctrl+Enter", action: () => void separate(), disabled: busy() || separateBlock() !== null },
              { label: queue.snap.paused ? "Resume" : "Pause", action: () => void queue.setPaused(!queue.snap.paused), disabled: !busy() && !queue.snap.paused },
              { label: "Cancel", shortcut: "Esc", action: () => void api.cancelJob(), disabled: !busy() },
            ],
          },
          {
            label: "Models",
            items: [
              { label: "Manage models…", action: () => setManageOpen(true) },
              { label: "Import models…", action: () => setImportOpen(true) },
              { label: uvrDir() ? `UVR folder… (${shortPath(uvrDir())})` : "UVR folder…", action: () => void browseUvrDir(), disabled: busy() },
              {
                label: modelsLocation()?.fromEnv
                  ? `Models folder: ${shortPath(modelsLocation()!.dir)} (SABITORI_MODELS_DIR)`
                  : `Models folder… (${shortPath(modelsLocation()?.dir ?? "…")})`,
                action: () => void browseModelsDir(),
                disabled: busy() || modelsLocation()?.fromEnv !== false,
              },
              ...(settings.modelsDir && !modelsLocation()?.fromEnv
                ? [{ label: "Default models folder (next to Sabitori)", action: () => void setModelsDir(""), disabled: busy() }]
                : []),
              { label: "Rescan models", action: rescan, disabled: busy() },
              { label: "Unload model", action: () => void api.unloadModel().catch((e) => setError(errorText(e))), disabled: busy() },
              "separator",
              { label: gpuLock() ? "GPU safety… (locked)" : "GPU safety…", action: () => setGpuSafetyOpen(true) },
            ],
          },
          {
            label: "View",
            items: [
              { label: "Refresh devices", action: () => void refresh(infoResult) },
              "separator",
              { label: "Model list: one list", checked: settings.modelPicker === "flat", action: () => update({ modelPicker: "flat" }) },
              { label: "Model list: output type, then model", checked: settings.modelPicker === "tiered", action: () => update({ modelPicker: "tiered" }) },
              "separator",
              ...Object.entries(sw.themes).map(([id, def]) => ({
                label: `${def.label} theme`,
                checked: swSignals.theme() === id,
                action: () => sw.setTheme(id),
              })),
            ],
          },
          {
            label: "Help",
            items: [
              { label: updateAvailable() ? `Update to ${updateAvailable()}…` : "Check for updates…", action: () => setUpdateOpen(true) },
              { label: "Check for updates at startup", checked: settings.checkUpdates, action: () => update({ checkUpdates: !settings.checkUpdates }) },
            ],
          },
        ]}
      />

      <div class="daw-transport st-transport">
        <div class="daw-transport-group">
          <button
            type="button"
            class={["daw-tbtn daw-tbtn-play", { "daw-on": player.playing() }]}
            title={player.playing() ? "Pause (Space)" : "Play (Space)"}
            aria-label={player.playing() ? "Pause playback" : "Play"}
            disabled={!player.active()}
            onClick={() => player.toggle()}
          >
            <Icon name={player.playing() ? "pause-fill" : "play-fill"} />
          </button>
          <button type="button" class="daw-tbtn" title="Stop" aria-label="Stop playback" disabled={!player.active()} onClick={() => player.stop()}>
            <Icon name="stop-fill" />
          </button>
        </div>
        <div class="daw-lcd" title={player.active()?.path}>
          <div class="daw-lcd-glass">
            <LcdDigits class="daw-lcd-main" text={formatTime(player.position())} />
            <div class="daw-lcd-sub">
              <span class="daw-lcd-label">LEN</span>
              <LcdDigits text={formatTime(player.duration())} />
              <span class="daw-lcd-label">SRC</span>
              <span class="st-lcd-text">
                {player.active() ? `${player.active()!.label}${player.sampleRate() ? ` · ${(player.sampleRate()! / 1000).toFixed(1)} kHz` : ""}` : "—"}
              </span>
            </div>
          </div>
        </div>
        <Show
          when={!ensembleMode()}
          fallback={
            <span class="daw-chip st-model" title="Inspector › Separation › Method">
              Ensemble · {recipeModels().length} {recipeModels().length === 1 ? "model" : "models"}
            </span>
          }
        >
          <Show
            when={modelGroups().length > 0}
            fallback={
              <span class="st-model ds-muted" title={settledError(catalogResult()) ?? settledError(hubResult()) ?? undefined}>
                <Show
                  when={catalogResult() === null || isPending(catalogResult) || hubResult() === null}
                  fallback={settledError(catalogResult()) ? "Models folder unreadable" : "No models: Models › Manage models… (needs internet) or Import models…"}
                >
                  <Spinner inline message="Scanning models" />
                </Show>
              </span>
            }
          >
            <Show
              when={settings.modelPicker === "tiered"}
              fallback={
                <ModelPicker
                  class="st-model"
                  aria-label="Model"
                  title={modelTitle()}
                  value={selected()?.runPath ?? ""}
                  sections={modelSections()}
                  placeholder="Pick a model"
                  disabled={busy() || installing() !== null}
                  onChange={(model) => void pickModel(model)}
                />
              }
            >
              <Select
                class="st-family"
                aria-label="Output type"
                title="What the models write"
                value={typeGroup()?.label ?? ""}
                options={modelGroups().map((g) => ({ value: g.label, label: `${g.label} (${g.options.length})` }))}
                disabled={busy() || installing() !== null}
                // A type's first model (a downloaded one when there is one); the model select then lists that type.
                onChange={(type) => {
                  const options = modelGroups().find((g) => g.label === type)?.options ?? [];
                  void pickModel((options.find((o) => !o.value.startsWith(HUB_PREFIX)) ?? options[0])?.value ?? "");
                }}
              />
              <ModelPicker
                class="st-model"
                aria-label="Model"
                title={modelTitle()}
                value={selected()?.runPath ?? ""}
                sections={modelSections(typeGroup()?.label)}
                placeholder="Pick a model"
                disabled={busy() || installing() !== null}
                onChange={(model) => void pickModel(model)}
              />
            </Show>
          </Show>
        </Show>
        <div class="daw-transport-group">
          <Button size="sm" icon={<Icon name="plus-lg" />} text="Add files" title="Ctrl+O; files can also be dropped anywhere on the window" onClick={() => void browseFiles()} />
        </div>
        <div class="daw-transport-group">
          <Button
            size="sm"
            variant="primary"
            icon={<Icon name="scissors" />}
            text={queuedCount() > 0 && !busy() ? `Separate ${queuedCount()}` : "Separate"}
            title={separateBlock() ?? "Separate the queued files (Ctrl+Enter); processed files stay done"}
            loading={busy()}
            disabled={separateBlock() !== null}
            onClick={() => void separate()}
          />
          <Button
            size="sm"
            icon={<Icon name={queue.snap.paused ? "play-circle" : "pause-fill"} />}
            text={queue.snap.paused ? "Resume" : "Pause"}
            title="Pause the job after the current model run. The model stays loaded, so its VRAM stays in use while paused."
            disabled={!busy() && !queue.snap.paused}
            onClick={() => void queue.setPaused(!queue.snap.paused)}
          />
          <Button size="sm" icon={<Icon name="x-octagon" />} text="Cancel" title="Esc: stops the current file at once; the rest stay queued" disabled={!busy()} onClick={() => void api.cancelJob()} />
        </div>
        <div class="daw-transport-spacer" />
        <span class="daw-chip daw-chip--accent" title={gpu() ? adapterInfo()?.name : "CPU"}>
          {info()?.backends.find((b) => b.id === settings.backend)?.label}
        </span>
      </div>

      <Show when={error() ?? settledError(infoResult())}>
        {(msg) => (
          <Banner tone="error" icon="exclamation-triangle" actions={<Button size="xs" text="Dismiss" onClick={() => setError(null)} />}>
            {msg()}
          </Banner>
        )}
      </Show>

      <div class="daw-upper">
        <aside class="daw-dock st-queue-dock" style={{ width: `${queueWidth()}px` }}>
          <div class="daw-panel">
            <div class="daw-panel-title">
              Queue
              <span class="ds-muted sw-tabular">{queue.snap.items.length || ""}</span>
            </div>
            <div class="daw-panel-body st-queue">
              <Show when={queue.snap.items.length > 0} fallback={<div class="st-hint ds-muted">Drop audio files or Ctrl+O</div>}>
                <QueueList
                  queue={queue}
                  onError={setError}
                  selected={selectedItem()}
                  onSelect={setSelectedItem}
                  runBlock={runBlock()}
                  onRun={(id) => void separate([id])}
                />
              </Show>
            </div>
          </div>
        </aside>
        <Splitter
          vertical
          aria-label="Queue width"
          size={queueWidth()}
          min={200}
          max={() => window.innerWidth / 2}
          onInput={setQueueWidth}
          onCommit={(queueWidth) => update({ queueWidth })}
        />

        <main class="daw-center">
          <Inspector>
            <GroupBox title={<IconText icon={<Icon name="sliders" />}>Separation</IconText>}>
              <RecipePanel settings={settings} update={update} busy={busy()} ready={readyModels()} />
              <Show when={!ensembleMode() && isMultiStem(selected()) && selected()}>
                {(m) => (
                  <Row label="Stem" tip="UVR's stem selector: every stem, or one stem and the mix without it.">
                    <Select
                      aria-label="Stem"
                      value={mdxcStem() ?? ""}
                      options={[{ value: "", label: `All stems (${m().outputs.length})` }, ...m().outputs.map((s) => ({ value: s, label: s }))]}
                      disabled={busy()}
                      onChange={(mdxcStem) => update({ mdxcStem })}
                    />
                  </Row>
                )}
              </Show>
              <Show when={twoStem()}>
                <Row label="Stems" tip="Stems to write: both, or only the primary or secondary stem.">
                  <SegmentedSwitch
                    aria-label="Stems to write"
                    fill
                    value={settings.stems}
                    options={[
                      { value: "both", text: "Both", disabled: busy() },
                      { value: "primary", text: "Primary", disabled: busy() },
                      { value: "secondary", text: "Secondary", disabled: busy() },
                    ]}
                    onChange={(stems) => !busy() && update({ stems })}
                  />
                </Row>
              </Show>
              <Show when={invertible()}>
                <Row label="Spectral inversion" tip="Secondary stem from the spectrogram instead of mix − primary.">
                  <Switch aria-label="Spectral inversion" checked={settings.invertSpec} disabled={busy()} onChange={(invertSpec) => update({ invertSpec })} />
                </Row>
              </Show>
              <Show when={writes().length > 0}>
                <Row label="Writes" tip="The files each input gets: <input>_(<stem>). Existing files are kept; a new set then gets a short tag after the input name.">
                  <span class="st-writes" title={writes().join("\n")}>
                    {writes().join(" · ")}
                  </span>
                </Row>
              </Show>
            </GroupBox>

            <Show when={families().has("mdxNet")}>
              <GroupBox title={<IconText icon={<Icon name="soundwave" />}>MDX-Net</IconText>}>
                <Row label="Overlap" tip={OVERLAP_TIP}>
                  <Select
                    aria-label="MDX-Net overlap"
                    value={settings.overlap}
                    options={OVERLAPS.map((o) => ({ value: o, label: o || "Default" }))}
                    disabled={busy()}
                    onChange={(overlap) => update({ overlap })}
                  />
                </Row>
                <Row label="Denoise" tip="Averages the model on the mix and its inverse; twice the runs.">
                  <Switch aria-label="Denoise" checked={settings.denoise} disabled={busy()} onChange={(denoise) => update({ denoise })} />
                </Row>
              </GroupBox>
            </Show>
            <Show when={families().has("mdxC")}>
              <GroupBox title={<IconText icon={<Icon name="soundwave" />}>Roformer / MDX-C</IconText>}>
                <Row label="Overlap" tip={OVERLAP_TIP}>
                  <Select
                    aria-label="MDX-C overlap"
                    value={String(settings.mdxcOverlap)}
                    options={Array.from({ length: 49 }, (_, i) => ({ value: String(i + 2), label: i === 0 ? "2 (Default)" : String(i + 2) }))}
                    disabled={busy()}
                    onChange={(v) => update({ mdxcOverlap: Number(v) })}
                  />
                </Row>
              </GroupBox>
            </Show>
            <Show when={families().has("vr")}>
              <GroupBox title={<IconText icon={<Icon name="soundwave" />}>VR Architecture</IconText>}>
                <VrOptionsPanel
                  vr={settings.vr}
                  windows={[...new Set(recipeModels().flatMap((m) => m.converted.filter((c) => c.dir === m.runPath).map((c) => c.dimT)))]}
                  busy={busy()}
                  update={(vr) => update({ vr })}
                />
              </GroupBox>
            </Show>
            <Show when={!ensembleMode() && selected()?.family === "apollo" && selected()}>
              {(m) => (
                <GroupBox title={<IconText icon={<Icon name="magic" />}>Apollo</IconText>}>
                  <ApolloOptionsPanel model={m()} chunk={settings.apolloChunk} overlap={settings.apolloOverlap} busy={busy()} update={update} />
                </GroupBox>
              )}
            </Show>
            <Show when={!ensembleMode() && selected()?.family === "samAudio"}>
              <GroupBox title={<IconText icon={<Icon name="magic" />}>SAM-Audio</IconText>}>
                <SamOptionsPanel sam={settings.sam} busy={busy()} update={(sam) => update({ sam })} />
              </GroupBox>
            </Show>

            <GroupBox title={<IconText icon={<Icon name="file-earmark-music" />}>Output</IconText>}>
              <Row label="Folder" tip="Where the stems go: next to each input file, or one folder of your choice (remembered).">
                <SegmentedSwitch
                  aria-label="Output folder"
                  fill
                  value={settings.outMode}
                  options={[
                    { value: "next", text: "Next to input", disabled: busy() },
                    { value: "custom", text: "Custom", disabled: busy() },
                  ]}
                  onChange={(outMode) => {
                    if (busy()) return;
                    if (outMode === "custom" && !settings.outDir) void browseOutDir();
                    else update({ outMode });
                  }}
                />
              </Row>
              <Show when={settings.outMode === "custom"}>
                <PathField path={settings.outDir} disabled={busy()} onBrowse={() => void browseOutDir()} />
              </Show>
              <Row label="Format">
                <Select
                  aria-label="Output format"
                  value={settings.format}
                  options={FORMATS.map((f) => ({ value: f.id, label: f.label }))}
                  disabled={busy()}
                  onChange={(format) => update({ format })}
                />
              </Row>
              <Row label="Normalize" tip="Scale a stem down when it peaks above full scale.">
                <Switch aria-label="Normalize" checked={settings.normalize} disabled={busy()} onChange={(normalize) => update({ normalize })} />
              </Row>
            </GroupBox>

            <GroupBox title={<IconText icon={<Icon name="gpu-card" />}>Compute</IconText>}>
              <Row label="Backend" tip="DirectML is the fastest on Windows; WebGPU runs everywhere; CPU uses no GPU.">
                <SegmentedSwitch
                  aria-label="Backend"
                  fill
                  value={settings.backend}
                  options={(info()?.backends ?? []).map((b) => ({ value: b.id, text: b.label, disabled: busy() }))}
                  onChange={(backend) => !busy() && update({ backend })}
                />
              </Row>
              <Show when={gpu() && info()?.adapters}>
                <Row label="GPU" tip="DXGI order; WebGPU numbers adapters itself.">
                  <Select
                    aria-label="GPU adapter"
                    value={String(settings.adapter)}
                    options={(info()?.adapters ?? [])
                      .filter((a) => !a.software)
                      .map((a) => ({ value: String(a.index), label: `${a.name} · ${formatGb(a.dedicated)}` }))}
                    disabled={busy()}
                    onChange={(v) => update({ adapter: Number(v) })}
                  />
                </Row>
              </Show>
              <Show when={settings.backend === "directml"}>
                <Row label="Graph fusion" tip="DirectML graph fusion: faster; holds more intermediate buffers in VRAM.">
                  <Switch aria-label="DirectML graph fusion" checked={settings.dmlGraphFusion} disabled={busy()} onChange={(dmlGraphFusion) => update({ dmlGraphFusion })} />
                </Row>
              </Show>
              <Show when={settings.backend === "webgpu" && vulkanAllowed()}>
                <Row label="Vulkan" tip="WebGPU on Vulkan: often faster than Direct3D 12; loads the system's Vulkan overlays.">
                  <Switch aria-label="WebGPU on Vulkan" checked={settings.webgpuVulkan} disabled={busy()} onChange={(webgpuVulkan) => update({ webgpuVulkan })} />
                </Row>
              </Show>
              <Row
                label="Performance"
                tip="How much of the machine a job may take: VRAM (always leaving a quarter of it, at least 1 GB, free; a job stops instead of spilling into shared memory, also when other programs take VRAM), CPU threads, batch, keeping the model loaded and process priority. Eco, Balanced and Max derive them from this machine."
              >
                <SegmentedSwitch
                  aria-label="Performance"
                  fill
                  value={settings.resourcePreset}
                  options={(["eco", "balanced", "max", "custom"] as const).map((p) => ({ value: p, text: PRESET_LABELS[p], disabled: busy() }))}
                  onChange={(p) => !busy() && (p === "custom" ? updateResource({}) : update({ resourcePreset: p }))}
                />
              </Row>
              <div class="st-summary ds-muted sw-tabular" title={resourceSummary()}>
                {resourceSummary()}
              </div>
              <Show when={settings.resourcePreset === "custom"}>
                <Show when={gpu() && info()?.adapters}>
                  <Row
                    label="VRAM limit"
                    tip="Default leaves a quarter of the OS budget free; a limit set here may go up to the budget minus 1 GB. Less free VRAM leaves less for other programs and the desktop. A job stops instead of spilling into shared memory, also when other programs take VRAM while it runs."
                  >
                    <Select
                      aria-label="VRAM limit"
                      value={String(resources().vramCapGb)}
                      options={vramLimitOptions()}
                      disabled={busy()}
                      onChange={(v) => updateResource({ vramCapGb: Number(v) })}
                    />
                  </Row>
                </Show>
                <Row label="Batch" tip="MDX-Net and VR chunks per model run: more VRAM, same result.">
                  <Select
                    aria-label="Batch size"
                    value={String(resources().batch)}
                    options={[1, 2, 4, 8].map((b) => ({ value: String(b), label: String(b) }))}
                    disabled={busy()}
                    onChange={(v) => updateResource({ batch: Number(v) })}
                  />
                </Row>
                <Row label="CPU threads" tip={`Of ${info()?.cpuThreads ?? "?"} logical cores.`}>
                  <Select
                    aria-label="CPU threads"
                    value={String(resources().cpuThreads)}
                    options={[
                      { value: "0", label: `All (${info()?.cpuThreads ?? "?"})` },
                      ...Array.from({ length: Math.max(0, (info()?.cpuThreads ?? 1) - 1) }, (_, i) => ({ value: String(i + 1), label: String(i + 1) })),
                    ]}
                    disabled={busy()}
                    onChange={(v) => updateResource({ cpuThreads: Number(v) })}
                  />
                </Row>
                <Row label="Keep loaded" tip="Keep the model loaded: skips the load on the next job; holds its memory meanwhile.">
                  <Switch aria-label="Keep model loaded" checked={resources().keepLoaded} disabled={busy()} onChange={(keepLoaded) => updateResource({ keepLoaded })} />
                </Row>
                <Row label="Priority" tip="Below normal keeps the desktop responsive during a job; Normal competes with other apps.">
                  <SegmentedSwitch
                    aria-label="Process priority"
                    fill
                    value={resources().priority}
                    options={[
                      { value: "normal", text: "Normal", disabled: busy() },
                      { value: "belowNormal", text: "Below", title: "Below normal", disabled: busy() },
                    ]}
                    onChange={(priority) => !busy() && updateResource({ priority })}
                  />
                </Row>
              </Show>
            </GroupBox>
          </Inspector>
        </main>
      </div>

      <Show when={player.sources().length > 0} fallback={<div class="st-player-hint ds-muted">Select a queue item to listen to it and its stems.</div>}>
        <Splitter
          aria-label="Player height"
          before
          size={playerHeight()}
          min={72}
          max={() => window.innerHeight * 0.6}
          onInput={setPlayerHeight}
          onCommit={(playerHeight) => update({ playerHeight })}
        />
        <Lanes player={player} height={playerHeight()} />
      </Show>

      <footer class="daw-statusbar">
        <span class="daw-status-cell daw-status-cell--grow">
          <span class={["daw-status-dot", { "daw-status-dot--busy": busy() }]} />
          <span class="daw-status-msg">{status()}</span>
        </span>
        <Show when={queue.snap.paused}>
          <span class="daw-status-cell" title="The job waits after its current model run. The model stays loaded, so its VRAM stays in use until you resume or cancel.">
            Paused · model kept loaded
          </span>
        </Show>
        <Show when={busy()}>
          <span class="daw-status-cell">
            <ProgressBar class="st-status-progress" value={queue.overall()} aria-label="Job progress" />
          </span>
        </Show>
        <Show when={gpuLock() ?? gpuStop()}>
          {(why) => (
            <button
              type="button"
              class="daw-status-cell st-status-link st-error"
              title={`${why()}\nModels › GPU safety…`}
              onClick={() => setGpuSafetyOpen(true)}
            >
              {gpuLock() ? "GPU locked" : "GPU: not proven"}
            </button>
          )}
        </Show>
        <Show when={meter()}>
          {(r) => (
            <span class="daw-status-cell">
              <VramMeter reading={r()} />
            </span>
          )}
        </Show>
        <Show when={plan()}>
          {(p) => (
            <span class="daw-status-cell sw-tabular" title={`Model runs per audio chunk, and the VRAM use the model's plan may reach (it was chosen to fit the ${formatGb(p().budget)} left under the job limit). Less memory means more, smaller runs; the output is the same.`}>
              Plan {p().runsPerChunk} {p().runsPerChunk === 1 ? "run" : "runs"}/chunk · ≤ {formatGb(p().bound)}
            </span>
          )}
        </Show>
        <Show when={info()}>
          {(i) => (
            <Show when={updateAvailable()} fallback={<span class="daw-status-cell">v{i().version}</span>}>
              {(v) => (
                <button type="button" class="daw-status-cell st-status-link" title="Help › Update" onClick={() => setUpdateOpen(true)}>
                  v{i().version} · {v()} available
                </button>
              )}
            </Show>
          )}
        </Show>
      </footer>
      <Models open={importOpen()} uvrDir={uvrDir()} jobBusy={busy()} onClose={() => setImportOpen(false)} onCatalogChanged={rescan} />
      <Update open={updateOpen()} jobBusy={busy()} onClose={() => setUpdateOpen(false)} />
      <GpuSafety open={gpuSafetyOpen()} jobBusy={busy()} onClose={() => setGpuSafetyOpen(false)} onChanged={onGpuSafety} />
      <ManageModels
        open={manageOpen()}
        jobBusy={busy()}
        backend={settings.backend}
        catalog={catalog() ?? []}
        onClose={() => setManageOpen(false)}
        onCatalogChanged={rescan}
      />
    </div>
  );
}
