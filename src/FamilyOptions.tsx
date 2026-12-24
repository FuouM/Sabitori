/** Per-family model options: VR Architecture and Apollo (as UVR exposes them), SAM-Audio. (MDX-Net and MDX-C options live in App's inspector.) */
import { Show } from "solid-js";
import { Select, Switch } from "soulwindow/solid";
import type { CatalogModel, SamOptions, VrOptions } from "./api";
import { Row } from "./Row";

export interface FamilySettings {
  vr: VrOptions;
  /** Apollo "Chunk Size", seconds: picks the Apollo export converted with it. */
  apolloChunk: number;
  /** Apollo "Overlap", 0–50. */
  apolloOverlap: number;
  sam: SamOptions;
}

/** UVR's defaults. */
export const FAMILY_DEFAULTS: FamilySettings = {
  vr: { aggression: 5, tta: false, postProcess: false, postProcessThreshold: 0.2, highEnd: false },
  apolloChunk: 5,
  apolloOverlap: 2,
  sam: { steps: 16, chunkSeconds: 10, overlapSeconds: 2, seed: 0, mono: false },
};

/** UVR `POST_PROCESSES_THREASHOLD_VALUES`. */
const THRESHOLDS = ["0.1", "0.2", "0.3"];

/** The Apollo export the job runs: the one with the chosen chunk size, else the catalog's default export. */
export function apolloExport(m: CatalogModel, chunk: number): { dir: string; dimT: number } | undefined {
  return m.converted.find((c) => c.dimT === chunk) ?? m.converted.find((c) => c.dir === m.runPath);
}

export function VrOptionsPanel(props: { vr: VrOptions; windows: number[]; busy: boolean; update: (vr: VrOptions) => void }) {
  const set = (patch: Partial<VrOptions>) => props.update({ ...props.vr, ...patch });
  return (
    <>
      <Row label="Aggression" tip={`Strength of the primary-stem extraction. Window size ${props.windows.join(", ")}: set by the converted export.`}>
        <Select
          aria-label="Aggression Setting"
          value={String(props.vr.aggression)}
          options={Array.from({ length: 51 }, (_, i) => ({ value: String(i), label: i === 5 ? "5 (Default)" : String(i) }))}
          disabled={props.busy}
          onChange={(v) => set({ aggression: Number(v) })}
        />
      </Row>
      <Row label="TTA" tip="Test-time augmentation: a second pass on shifted windows; twice the runs.">
        <Switch aria-label="TTA" checked={props.vr.tta} disabled={props.busy} onChange={(tta) => set({ tta })} />
      </Row>
      <Row label="Post-process" tip="Cleans leftover artifacts out of the mask (below the threshold).">
        <Switch aria-label="Post-Process" checked={props.vr.postProcess} disabled={props.busy} onChange={(postProcess) => set({ postProcess })} />
      </Row>
      <Show when={props.vr.postProcess}>
        <Row label="Threshold" tip="Post-process threshold.">
          <Select
            aria-label="Post-process threshold"
            value={props.vr.postProcessThreshold.toFixed(1)}
            options={THRESHOLDS.map((t) => ({ value: t, label: t === "0.2" ? "0.2 (Default)" : t }))}
            disabled={props.busy}
            onChange={(v) => set({ postProcessThreshold: Number(v) })}
          />
        </Row>
      </Show>
      <Row label="High-end process" tip="Mirrors the high end the model's bands cut off.">
        <Switch aria-label="High-End Process" checked={props.vr.highEnd} disabled={props.busy} onChange={(highEnd) => set({ highEnd })} />
      </Row>
    </>
  );
}

export function ApolloOptionsPanel(props: { model: CatalogModel; chunk: number; overlap: number; busy: boolean; update: (patch: Partial<FamilySettings>) => void }) {
  return (
    <>
      <Row label="Chunk size" tip="Seconds per model run; one converted export per size (tools\convert_apollo.py --chunk-size N).">
        <Select
          aria-label="Apollo chunk size"
          value={String(apolloExport(props.model, props.chunk)?.dimT ?? "")}
          options={props.model.converted.map((c) => ({ value: String(c.dimT), label: `${c.dimT} s` }))}
          disabled={props.busy}
          onChange={(v) => props.update({ apolloChunk: Number(v) })}
        />
      </Row>
      <Row label="Overlap" tip="Chunks every chunk/N; 0 = no overlap.">
        <Select
          aria-label="Apollo overlap"
          value={String(props.overlap)}
          options={Array.from({ length: 51 }, (_, i) => ({ value: String(i), label: i === 2 ? "2 (Default)" : String(i) }))}
          disabled={props.busy}
          onChange={(v) => props.update({ apolloOverlap: Number(v) })}
        />
      </Row>
    </>
  );
}

const SAM_STEPS = [4, 8, 12, 16, 24, 32];
const SAM_CHUNKS = [5, 10, 15, 20, 30];
const SAM_OVERLAPS = [0, 1, 2, 3, 4];

export function SamOptionsPanel(props: { sam: SamOptions; busy: boolean; update: (sam: SamOptions) => void }) {
  const set = (patch: Partial<SamOptions>) => props.update({ ...props.sam, ...patch });
  const withValue = (list: number[], v: number) => (list.includes(v) ? list : [...list, v].sort((a, b) => a - b));
  return (
    <>
      <Row label="Steps" tip="Steps of the sampler, two model runs each; 16 is SAM-Audio's own. Fewer is faster and rougher.">
        <Select
          aria-label="SAM-Audio steps"
          value={String(props.sam.steps)}
          options={withValue(SAM_STEPS, props.sam.steps).map((n) => ({ value: String(n), label: n === 16 ? "16 (Default)" : String(n) }))}
          disabled={props.busy}
          onChange={(v) => set({ steps: Number(v) })}
        />
      </Row>
      <Row label="Chunk size" tip="Seconds per model run. SAM-Audio was trained on about 10 s clips; longer chunks need much more memory.">
        <Select
          aria-label="SAM-Audio chunk size"
          value={String(props.sam.chunkSeconds)}
          options={withValue(SAM_CHUNKS, props.sam.chunkSeconds).map((n) => ({ value: String(n), label: n === 10 ? "10 s (Default)" : `${n} s` }))}
          disabled={props.busy}
          onChange={(v) => {
            const chunkSeconds = Number(v);
            set({ chunkSeconds, overlapSeconds: Math.min(props.sam.overlapSeconds, chunkSeconds - 1) });
          }}
        />
      </Row>
      <Row label="Overlap" tip="Seconds consecutive chunks share and cross-fade over.">
        <Select
          aria-label="SAM-Audio overlap"
          value={String(props.sam.overlapSeconds)}
          options={withValue(SAM_OVERLAPS, props.sam.overlapSeconds)
            .filter((n) => n < props.sam.chunkSeconds)
            .map((n) => ({ value: String(n), label: n === 2 ? "2 s (Default)" : `${n} s` }))}
          disabled={props.busy}
          onChange={(v) => set({ overlapSeconds: Number(v) })}
        />
      </Row>
      <Row label="Mono" tip="Separate the mono downmix, as SAM-Audio itself does: half the work, mono stems.">
        <Switch aria-label="SAM-Audio mono" checked={props.sam.mono} disabled={props.busy} onChange={(mono) => set({ mono })} />
      </Row>
    </>
  );
}
