/**
 * Models › Manage models: the hub's models by family with author, license, the size of what a backend runs and what
 * is on disk, plus the exports in the models folder the hub does not carry (imports). Downloads fetch the graphs one
 * backend runs (or every file); a model picked in the model list arrives by its manifest alone and its job fetches
 * the graphs its plan runs. Delete removes export folders.
 */
import { createEffect, createMemo, createSignal, For, onSettled, Show, untrack } from "solid-js";
import { Banner, Button, ConfirmDeleteButton, EmptyState, Icon, IconText, ListItem, Loading as Spinner, Modal, ProgressBar, Select } from "soulwindow/solid";
import { errorText, FAMILY_LABELS, fileName, formatBytes, type Backend, type CatalogModel, type Family } from "./api";
import { downloadApi, type DownloadEvent, type HubExport, type HubIndex, type HubModel } from "./downloadApi";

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
  bytes: number;
}

type RowState =
  | { kind: "queued" }
  | { kind: "running"; done: number; total: number }
  | { kind: "done" }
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

  const groups = createMemo(() => {
    const by = new Map<Family, HubRow[]>();
    for (const m of index()?.models ?? []) by.set(m.family, [...(by.get(m.family) ?? []), ...modelRows(m)]);
    return [...by];
  });
  const hubRows = createMemo(() => groups().flatMap(([, r]) => r));
  /** Every export folder the hub lists, installed or not (a local export of the same name is the hub's). */
  const hubDirs = createMemo(() => new Set((index()?.models ?? []).flatMap((m) => m.exports.map((e) => e.dir))));
  const localRows = createMemo<LocalRow[]>(() =>
    index() === null
      ? []
      : props.catalog.flatMap((m) =>
          m.converted
            .filter((c) => !hubDirs().has(fileName(c.dir)))
            .map((c) => ({ dir: fileName(c.dir), name: m.name, family: m.family, modelType: c.modelType, bytes: c.bytes })),
        ),
  );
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

  function onDownload(e: DownloadEvent) {
    switch (e.type) {
      case "export":
        setCurrent({ index: e.index, count: e.count, name: e.name });
        setState(e.dir, { kind: "running", done: 0, total: 0 });
        break;
      case "progress":
        setState(e.dir, { kind: "running", done: e.done, total: e.total });
        break;
      case "done":
        setState(e.dir, { kind: "done" });
        break;
      case "error":
        setState(e.dir, { kind: "error", message: e.message });
        break;
      case "cancelled":
        setState(e.dir, { kind: "cancelled" });
        break;
      case "end":
        setRunning(false);
        setCurrent(null);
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
        return <ProgressBar thin value={s.total > 0 ? s.done / s.total : undefined} aria-label={`Downloading ${r.model.name}`} />;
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
          <span>Download</span>
          <Select
            aria-label="Files to download"
            value={scope()}
            options={SCOPE_OPTIONS}
            disabled={running()}
            onChange={(v) => setScope(v)}
          />
          <span class="ds-muted">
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
          <For each={groups()}>
            {([family, familyRows]) => (
              <>
                <div class="ds-label-sm st-import-family">
                  {FAMILY_LABELS[family]} · {familyRows.filter((r) => r.export.installed).length}/{familyRows.length} installed
                </div>
                <For each={familyRows}>
                  {(r) => (
                    <ListItem
                      leading={check(r.export.dir)}
                      title={<div>{r.chain ? `${r.model.name} · window ${r.export.variant} (deverb/denoise chain)` : r.model.name}</div>}
                      body={
                        <div class="ds-muted">
                          {[r.model.modelType, `by ${r.model.author}`, `license: ${r.model.license}`, formatBytes(scopeBytes(r.export, scope()).size)]
                            .filter(Boolean)
                            .join(" · ")}
                        </div>
                      }
                      actions={hubStatus(r)}
                      selected={picked().has(r.export.dir)}
                      onClick={!running() ? () => toggle(r.export.dir) : undefined}
                    />
                  )}
                </For>
              </>
            )}
          </For>
          <Show when={localRows().length > 0}>
            <div class="ds-label-sm st-import-family">In the models folder, not on the hub · {localRows().length}</div>
            <For each={localRows()}>
              {(r) => (
                <ListItem
                  leading={check(r.dir)}
                  title={<div>{r.name}</div>}
                  body={<div class="ds-muted">{[FAMILY_LABELS[r.family], r.modelType, r.dir].join(" · ")}</div>}
                  actions={<span class="ds-muted">{formatBytes(r.bytes)}</span>}
                  selected={picked().has(r.dir)}
                  onClick={!running() ? () => toggle(r.dir) : undefined}
                />
              )}
            </For>
          </Show>
        </div>

        <Show when={current()}>
          {(c) => (
            <div class="st-import-progress">
              <span>
                Downloading {c().name} ({c().index + 1}/{c().count})
              </span>
            </div>
          )}
        </Show>
      </div>
    </Modal>
  );
}
