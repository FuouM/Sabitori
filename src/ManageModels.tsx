/**
 * Models › Manage models: the hub's models by output type with author, license, the size of what a backend runs and what
 * is on disk, plus the exports in the models folder the hub does not carry (imports). Downloads fetch the graphs one
 * backend runs (or every file); a model picked in the model list arrives by its manifest alone and its job fetches
 * the graphs its plan runs. Delete removes export folders.
 */
import { createEffect, createMemo, createSignal, For, onSettled, Show, untrack } from "solid-js";
import { Banner, Button, ConfirmDeleteButton, EmptyState, GroupBox, Icon, IconText, InputField, ListItem, Loading as Spinner, Modal, ProgressBar, Select } from "soulwindow/solid";
import { compareOutputGroups, errorText, FAMILY_LABELS, fileName, formatBytes, outputGroup, stemSummary, type Backend, type CatalogModel, type Family } from "./api";
import { downloadApi, type DownloadEvent, type HubExport, type HubIndex, type HubModel } from "./downloadApi";
import { searchText, searchWords } from "./ModelPicker";

/** VR's deverb/denoise chain window (`vr::DENOISER_WINDOW`): UVR-DeEcho-DeReverb and UVR-DeNoise-Lite carry a second export for it. */
const CHAIN_WINDOW = 256;

/** Which files a download takes: one backend's graphs, or every file. */
type Scope = Backend | "all";

const SCOPE_OPTIONS: { value: Scope; label: string }[] = [
  { value: "directml", label: "DirectML graphs" },
  { value: "webgpu", label: "WebGPU graphs" },
  { value: "cpu", label: "CPU graphs" },
  { value: "all", label: "Every backend's graphs" },
];

interface HubRow {
  model: HubModel;
  export: HubExport;
  /** The chain's window-256 export (its own row). */
  chain: boolean;
}

/** An export in the models folder the hub does not list. */
interface LocalRow {
  dir: string;
  name: string;
  family: Family;
  modelType: string;
  stems: string[];
  bytes: number;
}

type RowState =
  | { kind: "queued" }
  | { kind: "running"; done: number; total: number }
  | { kind: "done"; bytes: number }
  | { kind: "error"; message: string }
  | { kind: "cancelled" };

type Outcome = Extract<DownloadEvent, { type: "end" }>;

/** The rows of one model: its default export, plus the chain's window-256 export when the hub has one. */
function modelRows(m: HubModel): HubRow[] {
  const rows: HubRow[] = [];
  const def = m.exports.find((e) => e.default);
  if (def) rows.push({ model: m, export: def, chain: false });
  const chain = m.family === "vr" ? m.exports.find((e) => e.variant === CHAIN_WINDOW && !e.default) : undefined;
  if (chain) rows.push({ model: m, export: chain, chain: true });
  return rows;
}

/** Bytes of `e` a download for `scope` takes, and of those the ones not on disk. */
function scopeBytes(e: HubExport, scope: Scope): { size: number; missing: number } {
  return scope === "all" ? { size: e.size, missing: e.missingTotal } : { size: e.sizes[scope], missing: e.missing[scope] };
}

/** Every word appears in one of `fields` (`searchText`). */
function matches(ws: readonly string[], ...fields: (string | null | undefined)[]): boolean {
  if (ws.length === 0) return true;
  const text = searchText(fields.filter((f) => f != null).join(" "));
  return ws.every((w) => text.includes(w));
}

/** `m:ss` / `h:mm:ss`. */
function formatEta(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

/** Seconds of download history the speed averages over. */
const SPEED_WINDOW_S = 4;

/** Group key of the exports the hub does not list. */
const LOCAL_GROUP = "local";

function outcomeBanner(o: Outcome): { tone: "ok" | "warn" | "error"; text: string } {
  const n = `${o.downloaded} model${o.downloaded === 1 ? "" : "s"}`;
  if (o.cancelled) return { tone: "warn", text: `Cancelled after ${n}; a new download resumes where it stopped.` };
  if (o.failed > 0) return { tone: "error", text: `Downloaded ${n}, failed ${o.failed}: see the rows.` };
  return { tone: "ok", text: `Downloaded ${n}.` };
}

export interface ManageModelsProps {
  open: boolean;
  /** A separation job is running: downloads and deletes wait for it. */
  jobBusy: boolean;
  /** The backend jobs run on: the default download scope. */
  backend: Backend;
  /** The models folder's exports (the app's catalog). */
  catalog: readonly CatalogModel[];
  onClose: () => void;
  /** Exports were added or removed: the app's model list should rescan. */
  onCatalogChanged: () => void;
}

export function ManageModels(props: ManageModelsProps) {
  const [index, setIndex] = createSignal<HubIndex | null>(null);
  const [loading, setLoading] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [scope, setScope] = createSignal<Scope>(untrack(() => props.backend));
  const [picked, setPicked] = createSignal<ReadonlySet<string>>(new Set());
  const [running, setRunning] = createSignal(false);
  const [states, setStates] = createSignal<ReadonlyMap<string, RowState>>(new Map());
  const [current, setCurrent] = createSignal<{ index: number; count: number; name: string } | null>(null);
  const [result, setResult] = createSignal<Outcome | null>(null);
  const [query, setQuery] = createSignal("");
  /** Collapsed groups (output types, or LOCAL_GROUP); a search shows every group with a match open. */
  const [collapsed, setCollapsed] = createSignal<ReadonlySet<string>>(new Set());
  /** Bytes the running download takes in all (its picked exports' missing bytes when it started). */
  const [plannedBytes, setPlannedBytes] = createSignal(0);
  /** Bytes per second over the last SPEED_WINDOW_S, or null until there is a reading. */
  const [speed, setSpeed] = createSignal<number | null>(null);
  /** (time ms, bytes done) readings of the running download. */
  let samples: [number, number][] = [];

  /** The hub's rows by output type (`outputGroup`), in list order. */
  const groups = createMemo(() => {
    const by = new Map<string, HubRow[]>();
    for (const m of index()?.models ?? []) {
      const g = outputGroup(m.family, m.stems);
      by.set(g, [...(by.get(g) ?? []), ...modelRows(m)]);
    }
    return [...by].sort(([a], [b]) => compareOutputGroups(a, b));
  });
  const hubRows = createMemo(() => groups().flatMap(([, r]) => r));
  /** The groups and rows the search leaves. */
  const shownGroups = createMemo(() => {
    const ws = searchWords(query());
    return groups()
      .map(([label, rows]) => {
        const shown = rows.filter((r) =>
          matches(ws, r.model.name, r.model.modelType, r.model.author, r.model.license, FAMILY_LABELS[r.model.family], r.model.stems.join(" "), label, r.chain ? "chain deverb denoise" : undefined),
        );
        return { label, rows, shown };
      })
      .filter((g) => g.shown.length > 0);
  });
  const isOpen = (key: string) => query().trim() !== "" || !collapsed().has(key);
  function toggleGroup(key: string) {
    setCollapsed((prev) => {
      const next = new Set(prev);
      if (!next.delete(key)) next.add(key);
      return next;
    });
  }
  /** Bytes the running download has fetched: finished exports plus the current one. */
  const doneBytes = createMemo(() => {
    let n = 0;
    for (const s of states().values()) n += s.kind === "running" ? s.done : s.kind === "done" ? s.bytes : 0;
    return n;
  });
  /** Every export folder the hub lists, installed or not (a local export of the same name is the hub's). */
  const hubDirs = createMemo(() => new Set((index()?.models ?? []).flatMap((m) => m.exports.map((e) => e.dir))));
  const localRows = createMemo<LocalRow[]>(() =>
    index() === null
      ? []
      : props.catalog.flatMap((m) =>
          m.converted
            .filter((c) => !hubDirs().has(fileName(c.dir)))
            .map((c) => ({ dir: fileName(c.dir), name: m.name, family: m.family, modelType: c.modelType, stems: c.stems, bytes: c.bytes })),
        ),
  );
  const shownLocal = createMemo(() => {
    const ws = searchWords(query());
    return localRows().filter((r) => matches(ws, r.name, r.modelType, r.dir, FAMILY_LABELS[r.family], r.stems.join(" "), outputGroup(r.family, r.stems)));
  });
  const onDisk = createMemo(() => props.catalog.reduce((n, m) => n + m.converted.reduce((k, c) => k + c.bytes, 0), 0));
  const toDownload = createMemo(() => hubRows().filter((r) => picked().has(r.export.dir) && scopeBytes(r.export, scope()).missing > 0));
  const downloadSize = createMemo(() => toDownload().reduce((n, r) => n + scopeBytes(r.export, scope()).missing, 0));
  /** Picked folders that exist in the models folder. */
  const toDelete = createMemo(() => [
    ...hubRows()
      .filter((r) => picked().has(r.export.dir) && r.export.installed)
      .map((r) => r.export.dir),
    ...localRows()
      .filter((r) => picked().has(r.dir))
      .map((r) => r.dir),
  ]);

  async function load() {
    setLoading(true);
    setError(null);
    try {
      setIndex(await downloadApi.hubIndex());
    } catch (e) {
      setError(errorText(e));
    } finally {
      setLoading(false);
    }
  }

  // Opening loads and takes the current backend as the scope; a download's end reloads in its `end` handler.
  createEffect(
    () => props.open,
    (open) => {
      if (!open || untrack(running)) return;
      setScope(untrack(() => props.backend));
      void load();
    },
  );

  function setState(dir: string, s: RowState) {
    setStates((m) => new Map(m).set(dir, s));
  }

  /** Records `bytes` done by now and updates the speed from the last SPEED_WINDOW_S of readings. */
  function sample(bytes: number) {
    const now = performance.now();
    samples.push([now, bytes]);
    while (samples.length > 2 && now - samples[0]![0] > SPEED_WINDOW_S * 1000) samples.shift();
    const [t0, b0] = samples[0]!;
    if (now - t0 >= 500) setSpeed(((bytes - b0) * 1000) / (now - t0));
  }

  function onDownload(e: DownloadEvent) {
    switch (e.type) {
      case "export":
        setCurrent({ index: e.index, count: e.count, name: e.name });
        setState(e.dir, { kind: "running", done: 0, total: 0 });
        break;
      case "progress":
        setState(e.dir, { kind: "running", done: e.done, total: e.total });
        // The memo lags the write until the flush: count from the event and the finished exports.
        sample([...states()].reduce((n, [dir, s]) => n + (dir !== e.dir && s.kind === "done" ? s.bytes : 0), e.done));
        break;
      case "done": {
        const s = states().get(e.dir);
        setState(e.dir, { kind: "done", bytes: s?.kind === "running" ? s.total : 0 });
        break;
      }
      case "error":
        setState(e.dir, { kind: "error", message: e.message });
        break;
      case "cancelled":
        setState(e.dir, { kind: "cancelled" });
        break;
      case "end":
        setRunning(false);
        setCurrent(null);
        setSpeed(null);
        samples = [];
        setResult(e);
        setPicked(new Set<string>());
        // Exports that never started are no longer queued.
        setStates((m) => new Map([...m].filter(([, s]) => s.kind !== "queued")));
        if (e.downloaded > 0) props.onCatalogChanged();
        void load();
        break;
    }
  }

  onSettled(() => {
    const off = downloadApi.onDownload(onDownload);
    return () => void off.then((f) => f());
  });

  function toggle(dir: string) {
    if (running()) return;
    // Updater: two toggles in one frame both see the previous one (a read of `picked()` lags until the flush).
    setPicked((prev) => {
      const next = new Set(prev);
      if (!next.delete(dir)) next.add(dir);
      return next;
    });
  }

  async function start() {
    const dirs = toDownload().map((r) => r.export.dir);
    if (dirs.length === 0 || running()) return;
    setError(null);
    setResult(null);
    setStates(new Map(dirs.map((d) => [d, { kind: "queued" } as RowState])));
    setPlannedBytes(downloadSize());
    setSpeed(null);
    samples = [];
    try {
      const s = scope();
      await downloadApi.startDownload(dirs, s === "all" ? null : s);
      setRunning(true);
    } catch (e) {
      setStates(new Map());
      setError(errorText(e));
    }
  }

  async function remove() {
    const dirs = toDelete();
    if (dirs.length === 0) return;
    setError(null);
    setResult(null);
    try {
      await downloadApi.deleteExports(dirs);
    } catch (e) {
      setError(errorText(e));
    }
    setPicked(new Set<string>());
    setStates(new Map());
    props.onCatalogChanged();
    void load();
  }

  const check = (dir: string) => <Icon name={picked().has(dir) ? "check-square" : "square"} />;

  /** What is on disk for the scope, or the row's download progress. */
  function hubStatus(r: HubRow) {
    const s = states().get(r.export.dir);
    switch (s?.kind) {
      case "running":
        return (
          <div class="st-manage-row-progress">
            <ProgressBar thin value={s.total > 0 ? s.done / s.total : undefined} aria-label={`Downloading ${r.model.name}`} />
            <span class="ds-muted">{s.total > 0 ? `${formatBytes(s.done)} / ${formatBytes(s.total)} · ${Math.floor((s.done / s.total) * 100)}%` : "Starting"}</span>
          </div>
        );
      case "queued":
        return <span class="ds-muted">Queued</span>;
      case "done":
        return <IconText icon={<Icon name="check-circle" />}>Downloaded</IconText>;
      case "error":
        return <span class="st-convert-err">{s.message}</span>;
      case "cancelled":
        return <span class="ds-muted">Cancelled; resumes next time</span>;
    }
    if (!r.export.installed) return <span class="ds-muted">Not downloaded</span>;
    const { missing } = scopeBytes(r.export, scope());
    if (missing === 0) return <IconText icon={<Icon name="check-circle" />}>Ready</IconText>;
    return (
      <span class="ds-muted" title="A job downloads the graphs its plan runs when it starts">
        {formatBytes(missing)} not downloaded
      </span>
    );
  }

  const scopeLabel = () => SCOPE_OPTIONS.find((o) => o.value === scope())?.label ?? "";

  /** The whole download's line: bytes, speed, time left. */
  const overall = () => {
    const total = Math.max(plannedBytes(), doneBytes());
    const v = speed();
    return [
      `${formatBytes(doneBytes())} / ${formatBytes(total)}`,
      v !== null && v > 0 ? `${formatBytes(v)}/s` : null,
      v !== null && v > 0 && total > doneBytes() ? `${formatEta((total - doneBytes()) / v)} left` : null,
    ]
      .filter(Boolean)
      .join(" · ");
  };

  const hubItem = (r: HubRow) => (
    <ListItem
      leading={check(r.export.dir)}
      title={
        <div class="sw-truncate" title={r.model.name}>
          {r.chain ? `${r.model.name} · window ${r.export.variant} (deverb/denoise chain)` : r.model.name}
        </div>
      }
      body={
        <div class="ds-muted sw-truncate">
          {[
            r.model.family === "apollo" ? "restores audio" : stemSummary(r.model.stems),
            r.model.modelType ?? FAMILY_LABELS[r.model.family],
            `by ${r.model.author}`,
            `license: ${r.model.license}`,
            formatBytes(scopeBytes(r.export, scope()).size),
          ].join(" · ")}
        </div>
      }
      actions={hubStatus(r)}
      selected={picked().has(r.export.dir)}
      onClick={!running() ? () => toggle(r.export.dir) : undefined}
    />
  );

  return (
    <Modal
      open={props.open}
      width={800}
      title="Manage models"
      onClose={props.onClose}
      footer={
        <>
          <span class="ds-muted st-manage-disk">On disk: {formatBytes(onDisk())}</span>
          <Button text="Clear" disabled={running() || picked().size === 0} onClick={() => setPicked(new Set<string>())} />
          <Button text="Refresh" title="Fetch the model list again" disabled={running() || loading()} onClick={() => void load()} />
          <ConfirmDeleteButton
            text={`Delete${toDelete().length ? ` (${toDelete().length})` : ""}`}
            confirmText={`Delete ${toDelete().length}?`}
            title="Delete the picked models' folders from the models folder"
            disabled={running() || props.jobBusy || toDelete().length === 0}
            onConfirm={remove}
          />
          <Show
            when={running()}
            fallback={
              <Button
                variant="primary"
                icon={<Icon name="cloud-arrow-down" />}
                text={`Download${toDownload().length ? ` (${toDownload().length}, ${formatBytes(downloadSize())})` : ""}`}
                title={`Downloads the picked models' ${scopeLabel()}`}
                disabled={toDownload().length === 0 || props.jobBusy}
                onClick={() => void start()}
              />
            }
          >
            <Button variant="danger" icon={<Icon name="x-circle" />} text="Cancel" onClick={() => void downloadApi.cancelDownload()} />
          </Show>
          <Button text="Close" onClick={props.onClose} />
        </>
      }
    >
      <div class="st-import">
        <div class="st-manage-scope">
          <InputField
            wrapperClass="st-manage-search"
            placeholder="Search models"
            aria-label="Search models"
            value={query()}
            onInput={setQuery}
            onEscape={() => setQuery("")}
          />
          <span>Download</span>
          <Select
            aria-label="Files to download"
            value={scope()}
            options={SCOPE_OPTIONS}
            disabled={running()}
            onChange={(v) => setScope(v)}
          />
          <span class="ds-muted st-manage-hint">
            Models picked in the model list download their graphs for the job's backend when they first run.
          </span>
        </div>
        <Show when={props.jobBusy && !running()}>
          <Banner tone="info" icon="hourglass-split">
            A separation job is running; download or delete models when it ends.
          </Banner>
        </Show>
        <Show when={error()}>
          {(msg) => (
            <Banner tone="error" icon="exclamation-triangle">
              <span class="st-error">{msg()}</span>
            </Banner>
          )}
        </Show>
        <Show when={result() && outcomeBanner(result()!)}>
          {(b) => (
            <Banner tone={b().tone} icon={b().tone === "ok" ? "check-circle" : "exclamation-triangle"}>
              {b().text}
            </Banner>
          )}
        </Show>

        <div class="st-import-list">
          <Show when={loading()}>
            <Spinner inline message="Fetching the model list" />
          </Show>
          <Show when={index() && groups().length === 0}>
            <EmptyState icon="collection">The hub lists no models.</EmptyState>
          </Show>
          <Show when={index() && groups().length > 0 && shownGroups().length === 0 && shownLocal().length === 0}>
            <EmptyState icon="search">No model matches “{query()}”.</EmptyState>
          </Show>
          <For each={shownGroups()}>
            {(g) => (
              <GroupBox
                class="st-manage-group"
                title={
                  <span>
                    {g.label} · {g.rows.filter((r) => r.export.installed).length}/{g.rows.length} installed
                    {g.shown.length < g.rows.length ? ` · ${g.shown.length} shown` : ""}
                  </span>
                }
                collapsible
                collapsed={!isOpen(g.label)}
                onToggle={() => toggleGroup(g.label)}
              >
                <Show when={isOpen(g.label)}>
                  <For each={g.shown}>{(r) => hubItem(r)}</For>
                </Show>
              </GroupBox>
            )}
          </For>
          <Show when={shownLocal().length > 0}>
            <GroupBox
              class="st-manage-group"
              title={<span>In the models folder, not on the hub · {localRows().length}</span>}
              collapsible
              collapsed={!isOpen(LOCAL_GROUP)}
              onToggle={() => toggleGroup(LOCAL_GROUP)}
            >
              <Show when={isOpen(LOCAL_GROUP)}>
                <For each={shownLocal()}>
                  {(r) => (
                    <ListItem
                      leading={check(r.dir)}
                      title={
                        <div class="sw-truncate" title={r.name}>
                          {r.name}
                        </div>
                      }
                      body={<div class="ds-muted sw-truncate">{[outputGroup(r.family, r.stems), FAMILY_LABELS[r.family], r.modelType, r.dir].join(" · ")}</div>}
                      actions={<span class="ds-muted">{formatBytes(r.bytes)}</span>}
                      selected={picked().has(r.dir)}
                      onClick={!running() ? () => toggle(r.dir) : undefined}
                    />
                  )}
                </For>
              </Show>
            </GroupBox>
          </Show>
        </div>

        <Show when={current()}>
          {(c) => (
            <div class="st-manage-progress">
              <div class="st-manage-progress-line">
                <span class="st-manage-progress-name">
                  Downloading {c().name} ({c().index + 1}/{c().count})
                </span>
                <span class="ds-muted">{overall()}</span>
              </div>
              <ProgressBar value={plannedBytes() > 0 ? Math.min(1, doneBytes() / plannedBytes()) : undefined} aria-label="Download progress" />
            </div>
          )}
        </Show>
      </div>
    </Modal>
  );
}
