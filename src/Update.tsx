/**
 * Help › Check for updates: the latest GitHub release against this portable folder. An update downloads only the files
 * that changed (usually the two executables), puts them in place and restarts the app; models and settings stay.
 */
import { createEffect, createSignal, onSettled, Show, untrack } from "solid-js";
import { Banner, Button, Icon, Loading as Spinner, Modal, ProgressBar } from "soulwindow/solid";
import { errorText, formatBytes } from "./api";
import { downloadApi, type UpdateEvent, type UpdatePlan } from "./downloadApi";

export interface UpdateProps {
  open: boolean;
  /** A separation job is running: the update waits for it. */
  jobBusy: boolean;
  onClose: () => void;
}

export function Update(props: UpdateProps) {
  const [plan, setPlan] = createSignal<UpdatePlan | null>(null);
  const [checking, setChecking] = createSignal(false);
  const [error, setError] = createSignal<string | null>(null);
  const [running, setRunning] = createSignal(false);
  const [progress, setProgress] = createSignal<{ done: number; total: number } | null>(null);

  async function check() {
    setChecking(true);
    setError(null);
    setPlan(null);
    try {
      setPlan(await downloadApi.updateCheck());
    } catch (e) {
      setError(errorText(e));
    } finally {
      setChecking(false);
    }
  }

  createEffect(
    () => props.open,
    (open) => {
      if (open && !untrack(running)) void check();
    },
  );

  function onUpdate(e: UpdateEvent) {
    switch (e.type) {
      case "progress":
        setProgress({ done: e.done, total: e.total });
        break;
      case "error":
        setRunning(false);
        setError(e.message);
        break;
      case "cancelled":
        setRunning(false);
        setProgress(null);
        break;
    }
  }

  onSettled(() => {
    const off = downloadApi.onUpdate(onUpdate);
    return () => void off.then((f) => f());
  });

  async function start() {
    setError(null);
    setProgress(null);
    try {
      await downloadApi.startUpdate();
      setRunning(true);
    } catch (e) {
      setError(errorText(e));
    }
  }

  return (
    <Modal
      open={props.open}
      width={560}
      title="Check for updates"
      onClose={props.onClose}
      footer={
        <>
          <Button text="Check again" disabled={running() || checking()} onClick={() => void check()} />
          <Show
            when={running()}
            fallback={
              <Button
                variant="primary"
                icon={<Icon name="cloud-arrow-down" />}
                text={plan()?.newer ? `Update to ${plan()!.latest} and restart` : "Update"}
                disabled={!plan()?.newer || props.jobBusy}
                onClick={() => void start()}
              />
            }
          >
            <Button variant="danger" icon={<Icon name="x-circle" />} text="Cancel" onClick={() => void downloadApi.cancelDownload()} />
          </Show>
          <Button text="Close" disabled={running()} onClick={props.onClose} />
        </>
      }
    >
      <div class="st-import">
        <Show when={checking()}>
          <Spinner inline message="Checking the latest release" />
        </Show>
        <Show when={error()}>
          {(msg) => (
            <Banner tone="error" icon="exclamation-triangle">
              <span class="st-error">{msg()}</span>
            </Banner>
          )}
        </Show>
        <Show when={plan()}>
          {(p) => (
            <Show
              when={p().newer}
              fallback={
                <Banner tone="ok" icon="check-circle">
                  Sabitori {p().current} is up to date (latest release {p().latest}).
                </Banner>
              }
            >
              <div>
                Sabitori {p().latest} is available (this is {p().current}). The update downloads {p().files.length} changed{" "}
                {p().files.length === 1 ? "file" : "files"}, {formatBytes(p().bytes)}, then restarts the app. Models and settings
                stay.
              </div>
              <div class="ds-muted">{p().files.map((f) => f.path).join(", ")}</div>
              <Show when={props.jobBusy}>
                <Banner tone="info" icon="hourglass-split">
                  A separation job is running; update when it ends.
                </Banner>
              </Show>
            </Show>
          )}
        </Show>
        <Show when={running()}>
          <div class="st-import-progress">
            <ProgressBar
              class="st-import-bar"
              value={progress() && progress()!.total > 0 ? progress()!.done / progress()!.total : undefined}
              aria-label="Downloading the update"
            />
            <span class="ds-muted sw-tabular">
              {progress() ? `${formatBytes(progress()!.done)} / ${formatBytes(progress()!.total)}` : "Starting"}
            </span>
          </div>
        </Show>
      </div>
    </Modal>
  );
}
