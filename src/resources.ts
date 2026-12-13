/**
 * Resource presets (PLAN.md "Resource control"): Eco, Balanced and Max set the job knobs from the machine; Custom keeps
 * the user's own values. Overlaps are not part of a preset.
 */
import { GIB, type Priority } from "./api";

export type ResourcePreset = "eco" | "balanced" | "max" | "custom";

/** The knobs a preset sets (`StartJob` fields; 0 = the most: OS budget minus the headroom, every logical core). */
export interface Resources {
  vramCapGb: number;
  cpuThreads: number;
  batch: number;
  keepLoaded: boolean;
  priority: Priority;
}

export interface Machine {
  /** Whole GB a job may use: (OS budget, else dedicated VRAM, minus the headroom) / 1 GiB, rounded down. */
  maxVramGb: number;
  /** Logical cores. */
  cores: number;
}

export const PRESET_LABELS: Record<ResourcePreset, string> = { eco: "Eco", balanced: "Balanced", max: "Max", custom: "Custom" };

/** A preset's knobs on `m`. */
export function presetResources(p: Exclude<ResourcePreset, "custom">, m: Machine): Resources {
  const g = m.maxVramGb;
  /** A whole-GB share of the job maximum; 0 (the maximum) when there is less than 2 GB to share. */
  const share = (f: number) => (g >= 2 ? Math.max(1, Math.floor(g * f)) : 0);
  switch (p) {
    case "eco":
      return { vramCapGb: share(1 / 2), cpuThreads: Math.max(1, Math.floor(m.cores / 4)), batch: 1, keepLoaded: false, priority: "belowNormal" };
    case "balanced":
      return { vramCapGb: share(3 / 4), cpuThreads: Math.max(1, Math.floor(m.cores / 2)), batch: g >= 6 ? 2 : 1, keepLoaded: true, priority: "belowNormal" };
    case "max":
      return { vramCapGb: 0, cpuThreads: 0, batch: g >= 6 ? 4 : g >= 3 ? 2 : 1, keepLoaded: true, priority: "normal" };
  }
}

export function machine(maxVramBytes: number, cores: number): Machine {
  return { maxVramGb: Math.floor(maxVramBytes / GIB), cores: Math.max(1, cores) };
}
