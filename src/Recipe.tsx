/** Recipe: single model or UVR "Ensemble Mode". Labels follow UVR's GUI. (UVR's chain around the main model — secondary
 * models, vocal splitter, deverb, denoise model — stays in the engine and the CLI; the app runs without it.) */
import { createMemo, For, Show } from "solid-js";
import { Icon, ListItem, SegmentedSwitch, Select, Switch } from "soulwindow/solid";
import { FAMILY_LABELS, type CatalogModel, type EnsembleAlgorithm, type Recipe } from "./api";
import { Row } from "./Row";

export interface RecipeSettings {
  recipeKind: "single" | "ensemble";
  /** Engine paths of the ensemble's models. */
  ensembleModels: string[];
  /** "Main Stem Pair": a pair such as "Vocals/Instrumental", or one of `ALL_STEMS`. */
  ensembleStems: string;
  ensemblePairAlgorithm: string;
  ensembleAllAlgorithm: EnsembleAlgorithm;
  ensembleWave: boolean;
  ensembleSaveAll: boolean;
}

export const RECIPE_DEFAULTS: RecipeSettings = {
  recipeKind: "single",
  ensembleModels: [],
  ensembleStems: "Vocals/Instrumental",
  ensemblePairAlgorithm: "Max Spec/Min Spec",
  ensembleAllAlgorithm: "Average",
  ensembleWave: false,
  ensembleSaveAll: true,
};

/** Fields of earlier settings files the app no longer sets (the chain); dropped on load. */
export const DROPPED_SETTINGS = ["secondaryMdx", "secondaryVr", "vocalSplitOn", "vocalSplitModel", "saveSplitInst", "deverbOn", "deverbStems", "denoiseModel"];

/** UVR `ENSEMBLE_MAIN_STEM` without "Choose Stem Pair" (gui_data/constants.py:299-307; the installed build's bytecode, lines 339-347, matches). */
const STEM_PAIRS = ["Vocals/Instrumental", "Other/No Other", "Drums/No Drums", "Bass/No Bass"];
const FOUR_STEM = "4 Stem Ensemble";
const MULTI_STEM = "Multi-stem Ensemble";
/** UVR's 4-stem and multi-stem ensembles: every stem two or more models write, one algorithm. */
const ALL_STEMS = [FOUR_STEM, MULTI_STEM];
/** UVR `ENSEMBLE_TYPE`: primary-stem / secondary-stem algorithm. */
const PAIR_ALGORITHMS = [
  "Max Spec/Min Spec",
  "Max Spec/Max Spec",
  "Max Spec/Average",
  "Min Spec/Max Spec",
  "Min Spec/Min Spec",
  "Min Spec/Average",
  "Average/Max Spec",
  "Average/Min Spec",
  "Average/Average",
];
/** UVR `ENSEMBLE_TYPE_4_STEM`. */
const ALL_ALGORITHMS: EnsembleAlgorithm[] = ["Max Spec", "Min Spec", "Average"];

export const isAllStems = (s: RecipeSettings) => ALL_STEMS.includes(s.ensembleStems);

/** UVR.py `model_list` as the ensemble calls it (`selection_action_ensemble_stems`): the models a main
 * stem pair admits. Multi-stem: every model; 4-stem: four-instrument MDX-C models (and, as UVR falls
 * through, a primary stem "Primary Stem"/"Secondary Stem"); a pair: the primary stem is either side,
 * or an MDX-C model has the pair's primary stem among its instruments. */
function admits(m: CatalogModel, stemPair: string): boolean {
  if (stemPair === MULTI_STEM) return true;
  if (stemPair === FOUR_STEM && m.mdxStems.length === 4) return true;
  const [primary = "", secondary = ""] = ALL_STEMS.includes(stemPair) ? ["Primary Stem", "Secondary Stem"] : stemPair.split("/");
  return m.primaryStem === primary || m.primaryStem === secondary || m.mdxStems.includes(primary);
}

/** The models the ensemble list offers for the chosen main stem pair: ready, and not Apollo (it restores, it has no stems) or
 * SAM-Audio (it runs on its own). */
function ensembleCandidates(ready: CatalogModel[], s: RecipeSettings): CatalogModel[] {
  return ready.filter((m) => m.family !== "apollo" && m.family !== "samAudio" && admits(m, s.ensembleStems));
}

/** The chosen ensemble models the main stem pair admits, in catalog order. */
export function ensembleMembers(ready: CatalogModel[], s: RecipeSettings): CatalogModel[] {
  return ensembleCandidates(ready, s).filter((m) => s.ensembleModels.includes(m.runPath!));
}

/** `singlePath`: the engine path of the single model (null/undefined: none ready). */
export function buildRecipe(s: RecipeSettings, singlePath: string | null | undefined, ready: CatalogModel[]): Recipe | null {
  if (s.recipeKind === "single") return singlePath ? { kind: "single", model: singlePath } : null;
  const models = ensembleMembers(ready, s).map((m) => m.runPath!);
  if (models.length < 2) return null;
  if (isAllStems(s)) return { kind: "ensemble", models, stems: { kind: "all" }, algorithm: s.ensembleAllAlgorithm, wave: s.ensembleWave, saveAll: s.ensembleSaveAll };
  const [primary = "", secondary = ""] = s.ensembleStems.split("/");
  return {
    kind: "ensemble",
    models,
    stems: { kind: "pair", primary, secondary },
    algorithm: s.ensemblePairAlgorithm as `${EnsembleAlgorithm}/${EnsembleAlgorithm}`,
    wave: s.ensembleWave,
    saveAll: s.ensembleSaveAll,
  };
}

/** "Single model" or "Ensemble Mode"; the single model is the transport's model select. */
export function RecipePanel(props: { settings: RecipeSettings; update: (patch: Partial<RecipeSettings>) => void; busy: boolean; ready: CatalogModel[] }) {
  const s = () => props.settings;
  const candidates = createMemo(() => ensembleCandidates(props.ready, s()));
  const picked = (m: CatalogModel) => s().ensembleModels.includes(m.runPath!);
  const count = () => ensembleMembers(props.ready, s()).length;
  function toggle(m: CatalogModel) {
    if (props.busy) return;
    const path = m.runPath!;
    const live = new Set(candidates().map((c) => c.runPath));
    const kept = s().ensembleModels.filter((p) => live.has(p) && p !== path);
    props.update({ ensembleModels: picked(m) ? kept : [...kept, path] });
  }
  return (
    <>
      <Row label="Method" tip="UVR's process method: one model, or Ensemble Mode (several models combined).">
        <SegmentedSwitch
          aria-label="Process method"
          fill
          value={s().recipeKind}
          options={[
            { value: "single", text: "Single", disabled: props.busy },
            { value: "ensemble", text: "Ensemble", disabled: props.busy },
          ]}
          onChange={(recipeKind) => !props.busy && props.update({ recipeKind })}
        />
      </Row>
      <Show when={s().recipeKind === "ensemble"}>
        <Row label="Stem pair" tip="Main stem pair. 4-stem and multi-stem ensembles combine every stem two or more models write.">
          <Select
            aria-label="Main stem pair"
            value={s().ensembleStems}
            options={[...STEM_PAIRS, ...ALL_STEMS].map((p) => ({ value: p, label: p }))}
            disabled={props.busy}
            onChange={(ensembleStems) => props.update({ ensembleStems })}
          />
        </Row>
        <Row label="Algorithm" tip={isAllStems(s()) ? "Ensemble algorithm, one for every stem." : "Ensemble algorithm: primary stem / secondary stem."}>
          <Show
            when={isAllStems(s())}
            fallback={
              <Select
                aria-label="Ensemble algorithm"
                value={s().ensemblePairAlgorithm}
                options={PAIR_ALGORITHMS.map((a) => ({ value: a, label: a }))}
                disabled={props.busy}
                onChange={(ensemblePairAlgorithm) => props.update({ ensemblePairAlgorithm })}
              />
            }
          >
            <Select
              aria-label="Ensemble algorithm"
              value={s().ensembleAllAlgorithm}
              options={ALL_ALGORITHMS.map((a) => ({ value: a, label: a }))}
              disabled={props.busy}
              onChange={(ensembleAllAlgorithm) => props.update({ ensembleAllAlgorithm })}
            />
          </Show>
        </Row>
        <div class="st-pick-list" role="group" aria-label="Ensemble models" title={`${count()} selected${count() < 2 ? " · pick two or more" : ""}`}>
          <For each={candidates()} fallback={<span class="ds-muted">No ready model writes this stem pair.</span>}>
            {(m) => (
              <ListItem
                leading={<Icon name={picked(m) ? "check-square" : "square"} />}
                title={<div title={FAMILY_LABELS[m.family]}>{m.name}</div>}
                selected={picked(m)}
                onClick={props.busy ? undefined : () => toggle(m)}
              />
            )}
          </For>
        </div>
        <Row label="Wavforms" tip="Ensemble Wavforms: Min/Max Spec pick samples instead of spectrogram bins.">
          <Switch aria-label="Ensemble Wavforms" checked={s().ensembleWave} disabled={props.busy} onChange={(ensembleWave) => props.update({ ensembleWave })} />
        </Row>
        <Row label="Save all outputs" tip="Also keep each model's stems in Ensembled_Outputs_<time>.">
          <Switch aria-label="Save All Outputs" checked={s().ensembleSaveAll} disabled={props.busy} onChange={(ensembleSaveAll) => props.update({ ensembleSaveAll })} />
        </Row>
      </Show>
    </>
  );
}
