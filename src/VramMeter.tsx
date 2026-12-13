/**
 * VRAM meter: the process's usage against the job limit (OS budget minus the 4 GB headroom, or the user's cap) on a
 * scale of the OS budget, with the loaded model's planned bound and the job's peak as marks.
 */
import { Show } from "solid-js";
import { formatGb } from "./api";

export interface VramReading {
  usage: number;
  budget: number;
  /** What a job may use. */
  limit: number;
  /** The limit is the user's cap (else the OS budget minus the headroom). */
  capped: boolean;
  /** Usage the loaded model may reach: usage at its load plus its planned estimate; null = no staged plan. */
  planBound: number | null;
  /** Highest usage of the current or last job. */
  peak: number | null;
  /** Why the memory guard stopped the last job; null = it did not. */
  trip: string | null;
}

/** The status bar meter; the tooltip carries the numbers. */
export function VramMeter(props: { reading: VramReading }) {
  const r = () => props.reading;
  const pct = (bytes: number) => `${Math.min(100, (bytes / Math.max(1, r().budget)) * 100).toFixed(2)}%`;
  const limitText = () => `${formatGb(r().limit)} (${r().capped ? "your cap" : "OS budget − 4 GB"})`;
  const summary = () =>
    [
      `Using ${formatGb(r().usage)}`,
      `job limit ${limitText()}`,
      `OS budget ${formatGb(r().budget)}`,
      r().peak !== null ? `peak ${formatGb(r().peak!)}` : null,
      r().planBound !== null ? `plan bound ≤ ${formatGb(r().planBound!)}` : null,
    ]
      .filter(Boolean)
      .join(" · ");
  const bar = (
    <div
      class={["st-vram-bar", { "st-vram-bar--tripped": r().trip !== null }]}
      role="meter"
      aria-label="VRAM use"
      aria-valuemin={0}
      aria-valuemax={r().budget}
      aria-valuenow={r().usage}
      aria-valuetext={summary()}
    >
      <div class="st-vram-headroom" style={{ left: pct(r().limit) }} />
      <div class={["st-vram-fill", { "st-vram-fill--over": r().usage > r().limit }]} style={{ width: pct(r().usage) }} />
      <Show when={r().peak !== null}>
        <div class="st-vram-mark st-vram-peak" style={{ left: pct(r().peak!) }} />
      </Show>
      <Show when={r().planBound !== null}>
        <div class="st-vram-mark st-vram-plan" style={{ left: pct(r().planBound!) }} />
      </Show>
      <div class="st-vram-mark st-vram-limit" style={{ left: pct(r().limit) }} />
    </div>
  );
  return (
    <span class="st-vram-compact sw-tabular" title={`${summary()}${r().trip ? `\nStopped on memory: ${r().trip}` : ""}`}>
      VRAM {bar} {formatGb(r().usage)} / {formatGb(r().limit)}
      <Show when={r().trip}>
        <span class="st-error">· stopped on memory</span>
      </Show>
    </span>
  );
}
