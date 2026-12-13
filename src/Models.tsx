/** "Import models" dialog: the UVR folder's models by family with their import state; imports package MDX-Net models and run the converter for the rest. */
import { createEffect, createMemo, createSignal, For, onFlush, onSettled, Show, untrack } from "solid-js";
import { Banner, Button, EmptyState, Icon, ListItem, Loading as Spinner, Modal, ProgressBar } from "soulwindow/solid";
import { FAMILY_LABELS, type Family } from "./api";
import { convertApi, type ConvertEvent, type ConvertOutcome, type ImportList, type ImportModel } from "./convertApi";

/** Log lines kept in the dialog (the converters print a few hundred per model). */
const MAX_LOG = 2000;

interface LogLine {
  error: boolean;
  text: string;
}

function errorText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : JSON.stringify(e);
}

function stateText(m: ImportModel): string {
  switch (m.state) {
    case "ready":
      return "Ready";
    case "packageable":
      return "Importable (instant copy)";
    case "convertible":
      return "Convertible";
    case "unsupported":
      return `Unsupported: ${m.reason}`;
    case "unconverted":
      return "Not converted";
  }
}

function stateIcon(m: ImportModel, picked: boolean): string {
  switch (m.state) {
    case "ready":
      return "check-circle";
    case "packageable":
    case "convertible":
      return picked ? "check-square" : "square";
    case "unsupported":
      return "slash-circle";
    case "unconverted":
      return "question-circle";
  }
}

/** Rows the user can pick: MDX-Net models to package and models to convert. */
function importable(m: ImportModel): boolean {
  return m.state === "convertible" || m.state === "packageable";
}

/** A row's identity: a chain model has a second row for its window-256 export. */
function rowKey(m: ImportModel): string {
  return `${m.path}|${m.window ?? ""}`;
}

function outcomeBanner(o: ConvertOutcome): { tone: "ok" | "warn" | "error"; text: string } {
  switch (o.kind) {
    case "done":
      return o.failed === 0
        ? { tone: "ok", text: `Imported ${o.converted} model${o.converted === 1 ? "" : "s"}.` }
        : { tone: "error", text: `Imported ${o.converted}, failed ${o.failed}: see the log.` };
    case "cancelled":
      return { tone: "warn", text: "Cancelled." };
    case "lowMemory":
      return { tone: "error", text: "Stopped: low memory (free RAM or commit fell under the 4 GB floor)." };
    case "failed":
      return { tone: "error", text: o.message };
  }
}

export interface ModelsProps {
  open: boolean;
  uvrDir: string;
  /** A separation job is running: conversions wait for it. */
  jobBusy: boolean;
  onClose: () => void;
  /** Exports were added: the app's model list should rescan. */
  onCatalogChanged: () => void;
}

export function Models(props: ModelsProps) {
  const [list, setList] = createSignal<ImportList | null>(null);
  const [loading, setLoading] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [picked, setPicked] = createSignal<ReadonlySet<string>>(new Set());
  const [running, setRunning] = createSignal(false);
  const [current, setCurrent] = createSignal<{ index: number; count: number; file: string } | null>(null);
  const [log, setLog] = createSignal<LogLine[]>([]);
  const [result, setResult] = createSignal<ConvertOutcome | null>(null);
  let logEl: HTMLPreElement | undefined;

  const groups = createMemo(() => {
    const by = new Map<Family, ImportModel[]>();
    for (const m of list()?.models ?? []) by.set(m.family, [...(by.get(m.family) ?? []), m]);
    return [...by];
  });
  const pickable = createMemo(() => (list()?.models ?? []).filter(importable));

  async function load(uvrDir: string, refresh: boolean) {
    if (!uvrDir) return;
    setLoading(true);
    setError(null);
    try {
      setList(await convertApi.importModels(uvrDir, refresh));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setLoading(false);
    }
  }

  // Opening or another folder loads (the converters' answers are cached per folder, so reopening is cheap); a
  // conversion's end does not: its `end` event carries the new list. `running` is a snapshot, not a trigger.
  createEffect(
    () => [props.open, props.uvrDir] as const,
    ([open, uvrDir]) => {
      if (open && !untrack(running)) void load(uvrDir, false);
    },
  );

  function append(lines: LogLine[]) {
    setLog((l) => [...l, ...lines].slice(-MAX_LOG));
    // After the flush that renders the lines.
    onFlush(() => logEl?.scrollTo({ top: logEl.scrollHeight }));
  }

  function onConvert(e: ConvertEvent) {
    switch (e.type) {
      case "model":
        setCurrent({ index: e.index, count: e.count, file: e.file });
        append([{ error: false, text: `── ${e.file}${e.window === null ? "" : ` --window ${e.window}`} (${e.index + 1}/${e.count})` }]);
        break;
      case "line":
        append([{ error: e.stream === "stderr", text: e.text }]);
        break;
      case "modelDone":
        append([{ error: !e.ok, text: e.ok ? "── imported" : `── failed${e.code === null ? "" : ` (exit status ${e.code})`}` }]);
        break;
      case "end":
        setRunning(false);
        setCurrent(null);
        setResult(e.outcome);
        setPicked(new Set<string>());
        if (e.list) setList(e.list);
        if (e.rescanError) setError(e.rescanError);
        props.onCatalogChanged();
        break;
    }
  }

  onSettled(() => {
    const off = convertApi.onConvert(onConvert);
    return () => void off.then((f) => f());
  });

  function toggle(m: ImportModel) {
    if (!importable(m) || running()) return;
    // Updater: two toggles in one frame both see the previous one (a read of `picked()` lags until the flush).
    setPicked((prev) => {
      const next = new Set(prev);
      if (!next.delete(rowKey(m))) next.add(rowKey(m));
      return next;
    });
  }

  async function start() {
    const models = pickable()
      .filter((m) => picked().has(rowKey(m)))
      .map((m) => ({ path: m.path, window: m.window }));
    if (models.length === 0 || running()) return;
    setError(null);
    setResult(null);
    setLog([]);
    try {
      await convertApi.startConversion(props.uvrDir, models);
      setRunning(true);
    } catch (e) {
      setError(errorText(e));
    }
  }

  return (
    <Modal
      open={props.open}
      width={760}
      title="Import models"
      onClose={props.onClose}
      footer={
        <>
          <Button
            text="Select all"
            disabled={running() || pickable().length === 0}
            onClick={() => setPicked(new Set(pickable().map(rowKey)))}
          />
          <Button text="Clear" disabled={running() || picked().size === 0} onClick={() => setPicked(new Set<string>())} />
          <Button
            text="Check again"
            title="Ask the converters again which models they support"
            disabled={running() || loading() || !props.uvrDir}
            onClick={() => void load(props.uvrDir, true)}
          />
          <Show
            when={running()}
            fallback={
              <Button
                variant="primary"
                icon={<Icon name="box-arrow-in-down" />}
                text={`Import${picked().size ? ` (${picked().size})` : ""}`}
                disabled={picked().size === 0 || props.jobBusy}
                onClick={() => void start()}
              />
            }
          >
            <Button variant="danger" icon={<Icon name="x-circle" />} text="Cancel" onClick={() => void convertApi.cancelConversion()} />
          </Show>
          <Button text="Close" onClick={props.onClose} />
        </>
      }
    >
      <div class="st-import">
        <Show when={!props.uvrDir}>
          <Banner tone="info" icon="folder">
            Pick the Ultimate Vocal Remover folder first (Models › UVR folder…).
          </Banner>
        </Show>
        <Show when={list()?.unavailable}>{(why) => <Banner tone="warn" icon="exclamation-triangle">{why()}</Banner>}</Show>
        <Show when={props.jobBusy && !running()}>
          <Banner tone="info" icon="hourglass-split">
            A separation job is running; import models when it ends.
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
            <Spinner inline message="Asking the converters which models they support" />
          </Show>
          <Show when={list() && groups().length === 0}>
            <EmptyState icon="collection">No models in this UVR folder.</EmptyState>
          </Show>
          <For each={groups()}>
            {([family, models]) => (
              <>
                <div class="ds-label-sm st-import-family">
                  {FAMILY_LABELS[family]} · {models.filter((m) => m.state === "ready").length}/{models.length} ready
                </div>
                <For each={models}>
                  {(m) => (
                    <ListItem
                      leading={<Icon name={stateIcon(m, picked().has(rowKey(m)))} />}
                      title={<div>{m.window === null ? m.name : `${m.name} · window ${m.window} (deverb/denoise chain)`}</div>}
                      body={<div class={m.state === "unsupported" ? "ds-muted" : undefined}>{stateText(m)}</div>}
                      selected={picked().has(rowKey(m))}
                      onClick={importable(m) && !running() ? () => toggle(m) : undefined}
                    />
                  )}
                </For>
              </>
            )}
          </For>
        </div>

        <Show when={running() || log().length > 0}>
          <div class="st-import-progress">
            <Show when={current()} fallback={<span class="ds-muted">{running() ? "Starting the import" : "Import log"}</span>}>
              {(c) => (
                <span>
                  Importing {c().file} ({c().index + 1}/{c().count})
                </span>
              )}
            </Show>
            <Show when={running()}>
              <ProgressBar aria-label="Import progress" class="st-import-bar" />
            </Show>
          </div>
          <pre ref={logEl} class="st-convert-log ds-mono">
            <For each={log()}>{(l) => <div class={l.error ? "st-convert-err" : undefined}>{l.text}</div>}</For>
          </pre>
        </Show>
      </div>
    </Modal>
  );
}
