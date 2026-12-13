/** Typed bridge to the model-download commands in src-tauri/src/download.rs. */
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type { Family } from "./api";

export interface HubExport {
  /** The export folder, `<hash>-<variant>`; what `start_download` takes. */
  dir: string;
  /** MDX-C segment frames, VR window, Apollo chunk seconds; 0 for MDX-Net. */
  variant: number;
  /** Bytes of all its files. */
  size: number;
  /** The export the catalog runs. */
  default: boolean;
  /** Its manifest in the models dir matches the hub's. */
  installed: boolean;
}

export interface HubModel {
  name: string;
  family: Family;
  modelType: string | null;
  stems: string[];
  source: { file: string; hash: string };
  author: string;
  sourceUrl: string | null;
  license: string;
  licenseUrl: string | null;
  /** Sorted by variant. */
  exports: HubExport[];
}

export interface HubIndex {
  /** The hub base URL. */
  hub: string;
  /** Sorted by family, then name. */
  models: HubModel[];
}

export type DownloadEvent =
  | { type: "export"; index: number; count: number; dir: string; name: string; variant: number }
  | { type: "progress"; dir: string; done: number; total: number }
  | { type: "done"; dir: string }
  | { type: "error"; dir: string; message: string }
  /** The export's `.partial` folder stays; a later download resumes it. */
  | { type: "cancelled"; dir: string }
  | { type: "end"; downloaded: number; failed: number; cancelled: boolean };

export const downloadApi = {
  hubIndex: () => invoke<HubIndex>("hub_index"),
  /** `exports`: export dirs from the last `hubIndex`. */
  startDownload: (exports: string[]) => invoke<void>("start_download", { exports }),
  cancelDownload: () => invoke<void>("cancel_download"),
  onDownload: (fn: (e: DownloadEvent) => void): Promise<UnlistenFn> => listen<DownloadEvent>("download", (e) => fn(e.payload)),
};
