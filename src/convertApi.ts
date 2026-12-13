/** Typed bridge to the model-import commands in src-tauri/src/convert.rs. */
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type { Family } from "./api";

export type ModelState =
  | { state: "ready" }
  /** An MDX-Net .onnx not imported yet: Sabitori packages it itself (a copy plus a manifest), instantly. */
  | { state: "packageable" }
  | { state: "convertible" }
  | { state: "unsupported"; reason: string }
  /** Not converted; no converter here to tell whether it would convert. */
  | { state: "unconverted" };

export type ImportModel = {
  family: Family;
  name: string;
  /** The UVR model file. */
  path: string;
  /** 256: the deverb/denoise chain's export of UVR-DeEcho-DeReverb / UVR-DeNoise-Lite (its own row); null: the model's default export. */
  window: number | null;
} & ModelState;

/** One model to import (`start_conversion`: MDX-Net models are packaged, the rest converted). */
export interface ConvertTarget {
  path: string;
  window: number | null;
}

export interface ImportList {
  /** Why MDX-C, VR and Apollo models cannot be converted here; null = the converter is available. MDX-Net models import regardless. */
  unavailable: string | null;
  models: ImportModel[];
}

export type ConvertOutcome =
  | { kind: "done"; converted: number; failed: number }
  | { kind: "cancelled" }
  /** The converter's RAM watchdog stopped it (free RAM or commit under the floor). */
  | { kind: "lowMemory" }
  | { kind: "failed"; message: string };

export type ConvertEvent =
  /** `window`: a chain export's window size. */
  | { type: "model"; index: number; count: number; family: Family; file: string; window: number | null }
  | { type: "line"; stream: "stdout" | "stderr"; text: string }
  | { type: "modelDone"; index: number; ok: boolean; code: number | null }
  | { type: "end"; outcome: ConvertOutcome; list: ImportList | null; rescanError: string | null };

export const convertApi = {
  /** `refresh` asks the converters again (a few seconds each); otherwise their last answer is reused. */
  importModels: (uvrDir: string, refresh: boolean) => invoke<ImportList>("import_models", { uvrDir, refresh }),
  startConversion: (uvrDir: string, models: ConvertTarget[]) => invoke<void>("start_conversion", { uvrDir, models }),
  cancelConversion: () => invoke<void>("cancel_conversion"),
  onConvert: (fn: (e: ConvertEvent) => void): Promise<UnlistenFn> => listen<ConvertEvent>("convert", (e) => fn(e.payload)),
};
