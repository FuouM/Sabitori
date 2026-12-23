/**
 * Models › GPU safety: the models folder's GPU safety ledger. A GPU backend runs only graphs that already ran on it
 * without a fault; the first GPU fault (a lost device, or a process that ended during a graph's first GPU run) locks
 * all GPU work until it is cleared here.
 */
import { createEffect, createSignal, For, Show } from "solid-js";
import { Banner, Button, Icon, Modal } from "soulwindow/solid";
import { api, errorText, type GpuFault, type GpuSafetyInfo } from "./api";

export interface GpuSafetyProps {
  open: boolean;
  /** A separation job is running: clearing waits for it. */
  jobBusy: boolean;
  onClose: () => void;
  /** The ledger was read or changed (the status bar shows the lockout). */
  onChanged: (info: GpuSafetyInfo) => void;
}

/** A fault on one line: what, when, which graph on which backend. */
export function faultText(f: GpuFault): string {
  const what = f.kind === "deviceLost" ? "GPU device lost" : "Process ended during a first GPU run";
  return `${what} · ${new Date(f.time * 1000).toLocaleString()} · ${f.file} on ${f.backend} (${f.adapter})`;
}

export function GpuSafety(props: GpuSafetyProps) {
  const [info, setInfo] = createSignal<GpuSafetyInfo | null>(null);
  const [error, setError] = createSignal<string | null>(null);
  const [working, setWorking] = createSignal(false);

  async function run(call: () => Promise<GpuSafetyInfo>) {
    setWorking(true);
    setError(null);
    try {
      const i = await call();
      setInfo(i);
      props.onChanged(i);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setWorking(false);
    }
  }

  createEffect(
    () => props.open,
    (open) => {
      if (open) void run(api.gpuSafety);
    },
  );

  return (
    <Modal
      open={props.open}
      width={640}
      title="GPU safety"
      onClose={props.onClose}
      footer={
        <>
          <Button text="Refresh" disabled={working()} onClick={() => void run(api.gpuSafety)} />
          <Button
            variant="primary"
            icon={<Icon name="unlock" />}
            text="Clear lockout"
            disabled={working() || props.jobBusy || !info()?.ledger.lockout}
            onClick={() => void run(() => api.clearGpuLockout(false))}
          />
          <Button
            text="Clear lockout and faults"
            disabled={working() || props.jobBusy || (!info()?.ledger.lockout && !info()?.ledger.faults.length)}
            onClick={() => void run(() => api.clearGpuLockout(true))}
          />
          <Button text="Close" onClick={props.onClose} />
        </>
      }
    >
      <div class="st-import">
        <div class="ds-muted">
          A GPU backend runs only model graphs that already ran on it without a fault. A graph's first GPU run can hang the
          driver (on some machines until a reboot), so the first fault stops all GPU work until you clear it here. CPU runs
          are not affected.
        </div>
        <Show when={error()}>
          {(msg) => (
            <Banner tone="error" icon="exclamation-triangle">
              <span class="st-error">{msg()}</span>
            </Banner>
          )}
        </Show>
        <Show when={info()}>
          {(i) => (
            <>
              <Show when={i().restart}>
                {(f) => (
                  <Banner tone="error" icon="exclamation-octagon">
                    <span class="st-error">
                      This session lost its GPU device ({faultText(f())}). Restart Sabitori before using the GPU again.
                    </span>
                  </Banner>
                )}
              </Show>
              <Show
                when={i().ledger.lockout}
                fallback={
                  <Banner tone="ok" icon="check-circle">
                    GPU work is allowed.
                  </Banner>
                }
              >
                {(f) => (
                  <Banner tone="error" icon="lock">
                    <span class="st-error">
                      GPU work is locked: {faultText(f())}.{"\n"}
                      {f().message}
                      {"\n"}Check the GPU and its driver (a reboot may be needed after a driver reset), then clear the lockout.
                    </span>
                  </Banner>
                )}
              </Show>
              <Show when={props.jobBusy}>
                <Banner tone="info" icon="hourglass-split">
                  A separation job is running; clear the lockout when it ends.
                </Banner>
              </Show>
              <Show when={i().ledger.faults.length > 0}>
                <div class="st-gpu-faults">
                  <For each={i().ledger.faults}>{(f) => <div class="sw-truncate" title={f.message}>{faultText(f)}</div>}</For>
                </div>
              </Show>
              <Show when={i().ledger.pending.length > 0}>
                <div class="ds-muted">
                  First GPU runs in progress: {i().ledger.pending.map((p) => `${p.file} on ${p.backend} (process ${p.pid})`).join(", ")}
                </div>
              </Show>
              <div class="ds-muted sw-tabular" title={i().ledger.path}>
                {i().ledger.proofs.length} graph {i().ledger.proofs.length === 1 ? "run" : "runs"} proven on this machine.
              </div>
            </>
          )}
        </Show>
      </div>
    </Modal>
  );
}
