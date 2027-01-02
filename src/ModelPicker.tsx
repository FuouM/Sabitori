/**
 * The model dropdown: a select-styled button opening a pop-up with a search field and the models in sections
 * (downloaded, not downloaded), each section by output type. The search matches every word against the name, the
 * detail, the tooltip, the group and the section. Arrow keys move, Enter picks, Escape closes.
 * TODO(soulwindow): move upstream as a searchable `Select` with sections and import it.
 */
import { createMemo, createSignal, For, onSettled, Show } from "solid-js";
import { ariaBool, Icon, InputField } from "soulwindow/solid";

export interface GroupedOption<T extends string = string> {
  value: T;
  label: string;
  /** Second, muted part of the row (stems, family, size); shortened first when the row is narrow. */
  detail?: string;
  /** Tooltip of the option; the search reads it too. */
  title?: string;
}

export interface OptionGroup<T extends string = string> {
  label: string;
  options: readonly GroupedOption<T>[];
}

export interface PickerSection<T extends string = string> {
  label: string;
  /** Groups with an empty label list their options without a heading. */
  groups: readonly OptionGroup<T>[];
}

interface Row<T extends string> {
  option: GroupedOption<T>;
  /** Index among the visible options (keyboard focus). */
  index: number;
}

/** The pop-up's least width (px): model names and their stems are long. */
const POP_MIN_WIDTH = 560;

/** Every word of `query` appears in the option's label, detail, tooltip or group. */
function matches(o: GroupedOption, group: string, words: readonly string[]): boolean {
  if (words.length === 0) return true;
  const text = searchText(`${o.label} ${o.detail ?? ""} ${o.title ?? ""} ${group}`);
  return words.every((w) => text.includes(w));
}

/** Lowercase, with `_` and `-` as spaces: "bs-roformer" finds "model_bs_roformer_ep_317". */
export function searchText(s: string): string {
  return s.toLowerCase().replace(/[_-]+/g, " ");
}

/** The words of a search query (`searchText`). */
export function searchWords(query: string): string[] {
  return searchText(query).split(/\s+/).filter(Boolean);
}

export function ModelPicker<T extends string = string>(props: {
  class?: string;
  value: T;
  sections: readonly PickerSection<T>[];
  onChange?: (value: T) => void;
  disabled?: boolean;
  title?: string;
  "aria-label"?: string;
  placeholder?: string;
}) {
  const [open, setOpen] = createSignal(false);
  const [query, setQuery] = createSignal("");
  const [active, setActive] = createSignal(0);
  /** The pop-up's place in the window: fixed, so the transport bar's overflow does not clip it. */
  const [place, setPlace] = createSignal({ top: 0, left: 0, width: 0 });
  let root: HTMLDivElement | undefined;
  let list: HTMLDivElement | undefined;
  let trigger: HTMLButtonElement | undefined;

  const current = createMemo(() => {
    for (const s of props.sections) for (const g of s.groups) for (const o of g.options) if (o.value === props.value) return o;
    return undefined;
  });

  /** The sections and groups left after the search, with each option's keyboard index. */
  const view = createMemo(() => {
    const words = searchWords(query());
    let index = 0;
    const flat: GroupedOption<T>[] = [];
    const sections = props.sections
      .map((s) => {
        const groups = s.groups
          .map((g) => ({
            label: g.label,
            rows: g.options.filter((o) => matches(o, `${g.label} ${s.label}`, words)).map((option): Row<T> => (flat.push(option), { option, index: index++ })),
          }))
          .filter((g) => g.rows.length > 0);
        return { label: s.label, count: groups.reduce((n, g) => n + g.rows.length, 0), groups };
      })
      .filter((s) => s.count > 0);
    return { sections, flat };
  });

  function scrollToActive() {
    queueMicrotask(() => list?.querySelector<HTMLElement>(`[data-index="${active()}"]`)?.scrollIntoView({ block: "nearest" }));
  }

  function show() {
    if (props.disabled) return;
    setQuery("");
    setActive(Math.max(0, view().flat.findIndex((o) => o.value === props.value)));
    const r = trigger!.getBoundingClientRect();
    const width = Math.min(Math.max(r.width, POP_MIN_WIDTH), window.innerWidth - 8);
    setPlace({ top: r.bottom + 2, left: Math.max(4, Math.min(r.left, window.innerWidth - width - 4)), width });
    setOpen(true);
    scrollToActive();
  }

  function close(refocus: boolean) {
    setOpen(false);
    if (refocus) trigger?.focus();
  }

  function pick(value: T) {
    close(true);
    if (value !== props.value) props.onChange?.(value);
  }

  function onKey(ev: KeyboardEvent) {
    const n = view().flat.length;
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      ev.preventDefault();
      if (n === 0) return;
      setActive((i) => (ev.key === "ArrowDown" ? (i + 1) % n : (i - 1 + n) % n));
      scrollToActive();
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      close(true);
    }
  }

  // A press outside closes the pop-up.
  const onDocDown = (ev: PointerEvent) => {
    if (open() && root && !root.contains(ev.target as Node)) close(false);
  };
  // The pop-up is placed once; a resize would leave it behind.
  const onResize = () => open() && close(false);
  onSettled(() => {
    document.addEventListener("pointerdown", onDocDown, true);
    window.addEventListener("resize", onResize);
    return () => {
      document.removeEventListener("pointerdown", onDocDown, true);
      window.removeEventListener("resize", onResize);
    };
  });

  return (
    <div ref={root} class={`st-picker${props.class ? ` ${props.class}` : ""}`}>
      <button
        ref={trigger}
        type="button"
        class="input-field ds-select st-picker-trigger"
        disabled={props.disabled}
        title={props.title}
        aria-label={props["aria-label"]}
        aria-haspopup="listbox"
        aria-expanded={ariaBool(open())}
        onClick={() => (open() ? close(false) : show())}
        onKeyDown={(ev) => {
          if (ev.key === "ArrowDown" || ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            show();
          }
        }}
      >
        <span class="st-picker-value">{current()?.label ?? props.placeholder ?? ""}</span>
        <Icon name="chevron-down" />
      </button>
      <Show when={open()}>
        <div class="st-picker-pop" style={{ top: `${place().top}px`, left: `${place().left}px`, width: `${place().width}px` }}>
          <InputField
            autofocus
            ref={(el) => queueMicrotask(() => el.focus())}
            placeholder="Search models"
            aria-label="Search models"
            role="combobox"
            aria-autocomplete="list"
            aria-expanded
            aria-controls="st-picker-list"
            value={query()}
            onInput={(v) => {
              setQuery(v);
              setActive(0);
              list?.scrollTo({ top: 0 });
            }}
            onKeyDown={onKey}
            onEnter={() => {
              const o = view().flat[active()];
              if (o) pick(o.value);
            }}
          />
          <div ref={list} id="st-picker-list" class="st-picker-list" role="listbox" aria-label={props["aria-label"]}>
            <Show when={view().sections.length > 0} fallback={<div class="ds-muted st-picker-empty">No model matches “{query()}”.</div>}>
              <For each={view().sections}>
                {(s) => (
                  <div role="group" aria-label={s.label}>
                    <div class="st-picker-section">
                      {s.label} · {s.count}
                    </div>
                    <For each={s.groups}>
                      {(g) => (
                        <>
                          <Show when={g.label}>
                            <div class="ds-label-sm st-picker-group">{g.label}</div>
                          </Show>
                          <For each={g.rows}>
                            {(r) => (
                              <div
                                role="option"
                                class={["st-picker-item", { "st-picker-item--active": active() === r.index }]}
                                data-index={r.index}
                                aria-selected={ariaBool(r.option.value === props.value)}
                                title={r.option.title}
                                onPointerMove={() => setActive(r.index)}
                                onClick={() => pick(r.option.value)}
                              >
                                <span class="st-picker-check">
                                  <Show when={r.option.value === props.value}>
                                    <Icon name="check-lg" />
                                  </Show>
                                </span>
                                <span class="st-picker-label">{r.option.label}</span>
                                <Show when={r.option.detail}>
                                  <span class="st-picker-detail">{r.option.detail}</span>
                                </Show>
                              </div>
                            )}
                          </For>
                        </>
                      )}
                    </For>
                  </div>
                )}
              </For>
            </Show>
          </div>
        </div>
      </Show>
    </div>
  );
}
