/** "Download models" dialog: the hub's models by family with author, license, size and installed state, and the download run. */
import { createEffect, createMemo, createSignal, For, onSettled, Show, untrack } from "solid-js";
import { Banner, Button, EmptyState, Icon, IconText, ListItem, Loading as Spinner, Modal, ProgressBar } from "soulwindow/solid";
import { FAMILY_LABELS, type Family } from "./api";
import { downloadApi, type DownloadEvent, type HubExport, type HubIndex, type HubModel } from "./downloadApi";

/** VR's deverb/denoise chain window (`vr::DENOISER_WINDOW`): UVR-DeEcho-DeReverb and UVR-DeNoise-Lite carry a second export for it. */
const CHAIN_WINDOW = 256;

interface Row {
  model: HubModel;
  export: HubExport;
  /** The chain's window-256 export (its own row). */
  chain: boolean;
}

type RowState =
  | { kind: "queued" }
  | { kind: "running"; done: number; total: number }
  | { kind: "done" }
  | { kind: "error"; message: string }
  | { kind: "cancelled" };

type Outcome = Extract<DownloadEvent, { type: "end" }>;

function errorText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}

function bytes(n: number): string {
  const gib = 1024 ** 3;
  return n >= gib ? `${(n / gib).toFixed(2)} GB` : `${Math.max(1, Math.round(n / 1024 ** 2))} MB`;
}

/** The rows of one model: its default export, plus the chain's window-256 export when the hub has one. */
function modelRows(m: HubModel): Row[] {
  const rows: Row[] = [];
  const def = m.exports.find((e) => e.default);
  if (def) rows.push({ model: m, export: def, chain: false });
  const chain = m.family === "vr" ? m.exports.find((e) => e.variant === CHAIN_WINDOW && !e.default) : undefined;
  if (chain) rows.push({ model: m, export: chain, chain: true });
  return rows;
}

function outcomeBanner(o: Outcome): { tone: "ok" | "warn" | "error"; text: string } {
  const n = `${o.downloaded} model${o.downloaded === 1 ? "" : "s"}`;
  if (o.cancelled) return { tone: "warn", text: `Cancelled after ${n}; a new download resumes where it stopped.` };
  if (o.failed > 0) return { tone: "error", text: `Downloaded ${n}, failed ${o.failed}: see the rows.` };
  return { tone: "ok", text: `Downloaded ${n}.` };
}

export interface DownloadProps {
  open: boolean;
  /** A separation job is running: downloads wait for it. */
  jobBusy: boolean;
  onClose: () => void;
  /** Exports were added: the app's model list should rescan. */
  onCatalogChanged: () => void;
}

export function Download(props: DownloadProps) {
  const [index, setIndex] = createSignal<HubIndex | null>(null);
  const [loading, setLoading] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [picked, setPicked] = createSignal<ReadonlySet<string>>(new Set());
  const [running, setRunning] = createSignal(false);
  const [states, setStates] = createSignal<ReadonlyMap<string, RowState>>(new Map());
  const [current, setCurrent] = createSignal<{ index: number; count: number; name: string } | null>(null);
  const [result, setResult] = createSignal<Outcome | null>(null);

  const groups = createMemo(() => {
    const by = new Map<Family, Row[]>();
    for (const m of index()?.models ?? []) by.set(m.family, [...(by.get(m.family) ?? []), ...modelRows(m)]);
    return [...by];
  });
  const rows = createMemo(() => groups().flatMap(([, r]) => r));
  const missing = createMemo(() => rows().filter((r) => !r.export.installed));
  const pickedSize = createMemo(() => rows().reduce((n, r) => (picked().has(r.export.dir) ? n + r.export.size : n), 0));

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

  // Opening loads; a download's end reloads in its `end` handler.
  createEffect(
    () => props.open,
    (open) => {
      if (open && !untrack(running)) void load();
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

  function toggle(r: Row) {
    if (r.export.installed || running()) return;
    // Updater: two toggles in one frame both see the previous one (a read of `picked()` lags until the flush).
    setPicked((prev) => {
      const next = new Set(prev);
      if (!next.delete(r.export.dir)) next.add(r.export.dir);
      return next;
    });
  }

  async function start() {
    const dirs = missing()
      .filter((r) => picked().has(r.export.dir))
      .map((r) => r.export.dir);
    if (dirs.length === 0 || running()) return;
    setError(null);
    setResult(null);
    setStates(new Map(dirs.map((d) => [d, { kind: "queued" } as RowState])));
    try {
      await downloadApi.startDownload(dirs);
      setRunning(true);
    } catch (e) {
      setStates(new Map());
      setError(errorText(e));
    }
  }

  function leading(r: Row) {
    if (r.export.installed) return <Icon name="check-circle" />;
    return <Icon name={picked().has(r.export.dir) ? "check-square" : "square"} />;
  }

  function status(r: Row) {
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
      default:
        return null;
    }
  }

  return (
    <Modal
      open={props.open}
      width={760}
      title="Download models"
      onClose={props.onClose}
      footer={
        <>
          <Button
            text="Select all"
            disabled={running() || missing().length === 0}
            onClick={() => setPicked(new Set(missing().map((r) => r.export.dir)))}
          />
          <Button text="Clear" disabled={running() || picked().size === 0} onClick={() => setPicked(new Set<string>())} />
          <Button text="Refresh" title="Fetch the model list again" disabled={running() || loading()} onClick={() => void load()} />
          <Show
            when={running()}
            fallback={
              <Button
                variant="primary"
                icon={<Icon name="cloud-arrow-down" />}
                text={`Download${picked().size ? ` (${picked().size}, ${bytes(pickedSize())})` : ""}`}
                disabled={picked().size === 0 || props.jobBusy}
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
        <Show when={props.jobBusy && !running()}>
          <Banner tone="info" icon="hourglass-split">
            A separation job is running; download models when it ends.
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
                      leading={leading(r)}
                      title={<div>{r.chain ? `${r.model.name} · window ${r.export.variant} (deverb/denoise chain)` : r.model.name}</div>}
                      body={
                        <div class="ds-muted">
                          {[r.model.modelType, `by ${r.model.author}`, `license: ${r.model.license}`, bytes(r.export.size)]
                            .filter(Boolean)
                            .join(" · ")}
                        </div>
                      }
                      actions={
                        <Show when={states().has(r.export.dir)} fallback={r.export.installed ? <IconText icon={<Icon name="check-circle" />}>Installed</IconText> : null}>
                          {status(r)}
                        </Show>
                      }
                      selected={picked().has(r.export.dir)}
                      onClick={!r.export.installed && !running() ? () => toggle(r) : undefined}
                    />
                  )}
                </For>
              </>
            )}
          </For>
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
