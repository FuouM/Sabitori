/**
 * The separation queue (backend-owned, `src-tauri/src/job.rs`): the list mirrors the `queue` snapshots; the running
 * row's progress comes from `job` events. Rows can be reordered, cancelled, removed and retried while a job runs.
 */
import { createStore, For, onSettled, reconcile, Show } from "solid-js";
import { Button, Icon, ListItem, ProgressBar } from "soulwindow/solid";
import { revealItemInDir } from "@tauri-apps/plugin-opener";
import { api, errorText, fileName, formatBytes, type EngineEvent, type JobEvent, type QueueItem, type QueueSnapshot } from "./api";

/** Queue-row labels of the engine's `step` roles. */
const STEP_LABELS: Record<Extract<EngineEvent, { type: "step" }>["role"], string> = {
  main: "Main model",
  secondary: "Secondary model",
  vocalSplit: "Vocal splitter",
  denoise: "Denoise model",
  deverb: "Deverb",
};

/** The running row's progress. */
interface Progress {
  stage: string;
  done: number;
  total: number;
  /** Model and role of the current step ("Main model: <name>"), shown on its own line; carries over until the next
   * `step` event. */
  step?: string;
  /** `done`/`total` are bytes (a model download). */
  bytes?: boolean;
}

export interface Queue {
  /** The backend queue (`queue` snapshots). */
  snap: QueueSnapshot;
  /** Progress of running rows by item id. */
  progress: Record<number, Progress>;
  /** Feeds the row progress; call it with every `job` event. */
  onJob(e: JobEvent): void;
  hasQueued(): boolean;
  /** Call when a job starts: its items are `only`, else the queued ones (files added later join on their `file` event). */
  begin(only?: number[]): void;
  /** Share of the job's items finished, the running ones by their progress; undefined while idle. */
  overall(): number | undefined;
  /** Items of the current or last job that failed, and the job's item count. */
  jobFailures(): { failed: number; total: number };
  add(paths: string[]): Promise<void>;
  clearFinished(): Promise<void>;
  /** Every item but the running ones. */
  clearAll(): Promise<void>;
  setPaused(paused: boolean): Promise<void>;
}

/** Queue state for one component tree; `modelName` labels the engine's model paths. */
export function createQueue(modelName: (path: string) => string): Queue {
  const [snap, setSnap] = createStore<QueueSnapshot>({ items: [], paused: false, running: false });
  const [progress, setProgress] = createStore<Record<number, Progress>>({});
  /** Items of the current or last job: the progress bar's denominator. */
  let jobIds = new Set<number>();
  const apply = (s: QueueSnapshot) => setSnap(reconcile(s, "id"));

  onSettled(() => {
    void api.queueSnapshot().then(apply);
    const unlisten = api.onQueue(apply);
    return () => void unlisten.then((f) => f());
  });

  // Leaves on the draft (a store read lags its writes until the flush; a fresh row re-runs every reader of it).
  // `model`: the step line when no `step` event named one yet.
  const update = (id: number, stage: string, done: number, total: number, step?: string, bytes = false, model?: string) =>
    setProgress((p) => {
      const row = (p[id] ??= { stage, done, total });
      row.stage = stage;
      row.done = done;
      row.total = total;
      row.bytes = bytes;
      if (step !== undefined) row.step = step;
      else if (model !== undefined) row.step ??= model;
    });

  /** Feeds the row progress; call it with every `job` event. */
  function onJob(e: JobEvent) {
    switch (e.type) {
      case "file":
        jobIds.add(e.file);
        setProgress((p) => {
          p[e.file] = { stage: "Starting", done: 0, total: 0 };
        });
        break;
      case "engine": {
        const ev = e.event;
        if (ev.type === "step") update(e.file, "Running", 0, 0, `${STEP_LABELS[ev.role]}: ${modelName(ev.model)}`);
        // Stage words stay short; the model's name is the step line, which wraps instead of clipping.
        else if (ev.type === "loadingModel") update(e.file, "Loading model", 0, 0, undefined, false, modelName(ev.model));
        else if (ev.type === "decoding") update(e.file, "Decoding", 0, 0);
        else if (ev.type === "separating") update(e.file, "Separating", ev.done, ev.total);
        else if (ev.type === "writing") update(e.file, "Writing", 1, 1);
        else if (ev.type === "downloading") update(e.file, "Downloading model", ev.done, ev.total, undefined, true, modelName(ev.model));
        break;
      }
      case "fileDone":
        setProgress((p) => {
          delete p[e.file];
        });
        break;
    }
  }

  const idsWhere = (pred: (it: QueueItem) => boolean) => snap.items.filter(pred).map((it) => it.id);
  const isFinished = (it: QueueItem) => it.state.kind !== "queued" && it.state.kind !== "running";

  return {
    snap,
    progress,
    onJob,
    hasQueued: () => snap.items.some((it) => it.state.kind === "queued"),
    begin(only?: number[]) {
      jobIds = new Set(only ?? idsWhere((it) => it.state.kind === "queued"));
      setProgress((p) => {
        for (const id of Object.keys(p)) delete p[Number(id)];
      });
    },
    overall(): number | undefined {
      if (!snap.running || jobIds.size === 0) return undefined;
      let sum = 0;
      for (const it of snap.items) {
        if (!jobIds.has(it.id)) continue;
        if (isFinished(it)) sum += 1;
        else if (it.state.kind === "running") {
          const p = progress[it.id];
          sum += p && p.total > 0 ? p.done / p.total : 0;
        }
      }
      return sum / jobIds.size;
    },
    jobFailures() {
      const failed = snap.items.filter((it) => jobIds.has(it.id) && it.state.kind === "failed").length;
      return { failed, total: jobIds.size };
    },
    add: (paths: string[]) => api.queueAdd(paths),
    clearFinished: () => api.queueRemove(idsWhere(isFinished)),
    /** Every item but the running ones. */
    clearAll: () => api.queueRemove(idsWhere((it) => it.state.kind !== "running")),
    setPaused: (paused: boolean) => api.queuePause(paused),
  };
}

const STATE_ICONS: Record<QueueItem["state"]["kind"], string> = {
  queued: "hourglass",
  running: "arrow-repeat",
  done: "check-circle",
  failed: "x-circle",
  cancelled: "slash-circle",
};

/** `selected`/`onSelect`: the row the player shows. Done rows requeue; failed and cancelled rows retry. `onRun` separates one
 * row now; `runBlock` says why it cannot (null = it can). */
export function QueueList(props: {
  queue: Queue;
  onError: (message: string) => void;
  selected: number | null;
  onSelect: (id: number) => void;
  onRun: (id: number) => void;
  runBlock: string | null;
}) {
  const q = props.queue;
  const run = (p: Promise<void>) => void p.catch((e) => props.onError(errorText(e)));
  return (
    <For each={q.snap.items}>
      {(it, i) => (
        <ListItem
          class="st-track"
          leading={<Icon name={it.state.kind === "queued" && q.snap.paused ? "pause-circle" : STATE_ICONS[it.state.kind]} />}
          title={
            <div class="st-track-name" title={it.path}>
              {fileName(it.path)}
            </div>
          }
          selected={props.selected === it.id}
          onClick={() => props.onSelect(it.id)}
          body={<ItemBody item={it} progress={q.progress[it.id]} paused={q.snap.paused} />}
          actions={
            <>
              <Show when={it.state.kind !== "running" && !q.snap.running}>
                <Button
                  size="xs"
                  icon={<Icon name="scissors" />}
                  title={props.runBlock ?? (it.state.kind === "queued" ? "Separate this file now" : "Separate this file again now")}
                  aria-label={`Separate ${fileName(it.path)}`}
                  disabled={props.runBlock !== null}
                  onClick={() => props.onRun(it.id)}
                />
              </Show>
              <Show when={it.state.kind === "queued"}>
                <Button size="xs" icon={<Icon name="arrow-up" />} title="Move up" disabled={i() === 0} onClick={() => run(api.queueReorder(it.id, i() - 1))} />
                <Button
                  size="xs"
                  icon={<Icon name="arrow-down" />}
                  title="Move down"
                  disabled={i() === q.snap.items.length - 1}
                  onClick={() => run(api.queueReorder(it.id, i() + 1))}
                />
              </Show>
              <Show when={it.state.kind === "done" && it.state.result.stems[0]}>
                {(first) => <Button size="xs" icon={<Icon name="folder2-open" />} title="Show the output in its folder" onClick={() => run(revealItemInDir(first().path))} />}
              </Show>
              <Show when={it.state.kind === "failed" || it.state.kind === "cancelled" || it.state.kind === "done"}>
                <Button
                  size="xs"
                  icon={<Icon name="arrow-clockwise" />}
                  text={it.state.kind === "done" ? "Requeue" : "Retry"}
                  title={it.state.kind === "done" ? "Process this file again on the next Separate" : "Queue this file again"}
                  onClick={() => run(api.queueRetry(it.id))}
                />
              </Show>
              <Show
                when={it.state.kind === "running" || it.state.kind === "queued"}
                fallback={<Button size="xs" icon={<Icon name="x-lg" />} title="Remove" onClick={() => run(api.queueRemove([it.id]))} />}
              >
                <Button
                  size="xs"
                  icon={<Icon name="x-octagon" />}
                  title={it.state.kind === "running" ? "Cancel: stops within a model run; writes nothing for this file" : "Skip this file"}
                  onClick={() => run(api.queueCancel(it.id))}
                />
              </Show>
            </>
          }
        />
      )}
    </For>
  );
}

function ItemBody(props: { item: QueueItem; progress: Progress | undefined; paused: boolean }) {
  return (
    <>
      {(() => {
        const s = props.item.state;
        switch (s.kind) {
          case "queued":
            return <div class="ds-muted">{props.paused ? "Queued · paused" : "Queued"}</div>;
          case "running": {
            const p = props.progress;
            const stage = p ? `${p.stage}${props.paused ? " · paused" : ""}` : "Starting";
            return (
              <>
                <div class="st-item-progress">
                  <ProgressBar thin value={p && p.total > 0 ? p.done / p.total : undefined} aria-label={stage} />
                  <span class="ds-muted sw-tabular">
                    {stage}
                    {p && p.total > 0 ? (p.bytes ? ` ${formatBytes(p.done)} / ${formatBytes(p.total)}` : ` ${p.done}/${p.total}`) : ""}
                  </span>
                </div>
                <Show when={p?.step}>
                  <div class="ds-muted st-wrap" title={p!.step}>
                    {p!.step}
                  </div>
                </Show>
              </>
            );
          }
          case "done":
            return (
              <div
                class="ds-muted sw-tabular st-clip"
                title={[
                  `${(s.result.audioSeconds / s.result.seconds).toFixed(0)}× realtime · decode ${s.result.timings.decode.toFixed(1)} s · separate ${s.result.timings.separate.toFixed(1)} s · write ${s.result.timings.write.toFixed(1)} s`,
                  ...s.result.stems.map((st) => `${st.stem}: ${st.path}`),
                ].join("\n")}
              >
                Done · {s.result.audioSeconds.toFixed(1)} s in {s.result.seconds.toFixed(1)} s
              </div>
            );
          case "failed":
            return (
              <div class="st-error st-wrap" title={s.message}>
                {s.gpu === "fault" ? "GPU locked · " : s.gpu === "unproven" ? "Not proven on this backend · " : ""}
                {s.message}
              </div>
            );
          case "cancelled":
            return <div class="ds-muted">Cancelled</div>;
        }
      })()}
    </>
  );
}
