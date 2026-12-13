/** Typed bridge to the model-download commands in src-tauri/src/download.rs. */
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type { Backend, Family } from "./api";

/** Bytes per backend. */
export type BackendBytes = Record<Backend, number>;

export interface HubExport {
  /** The export folder, `<name>-<variant>`; what `start_download` takes. */
  dir: string;
  /** MDX-C segment frames, VR window, Apollo chunk seconds; 0 for MDX-Net. */
  variant: number;
  /** Bytes of all its files. */
  size: number;
  /** The export the catalog runs. */
  default: boolean;
  /** Its manifest in the models dir matches the hub's. */
  installed: boolean;
  /** Bytes of the files each backend may run (manifest included). */
  sizes: BackendBytes;
  /** Of `sizes`, the bytes not in the models dir; a job fetches the part its plan runs. */
  missing: BackendBytes;
  /** Of `size`, the bytes not in the models dir. */
  missingTotal: number;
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
  /** `exports`: export dirs from the last `hubIndex`; `backend`: only the graphs it may run, null = every file. */
  startDownload: (exports: string[], backend: Backend | null) => invoke<void>("start_download", { exports, backend }),
  cancelDownload: () => invoke<void>("cancel_download"),
  /** Installs a hub export by its manifest alone; resolves to its folder (the catalog's run path). */
  installModel: (dir: string) => invoke<string>("install_model", { dir }),
  /** Deletes export folders (names in the models dir). */
  deleteExports: (dirs: string[]) => invoke<void>("delete_exports", { dirs }),
  onDownload: (fn: (e: DownloadEvent) => void): Promise<UnlistenFn> => listen<DownloadEvent>("download", (e) => fn(e.payload)),
};
