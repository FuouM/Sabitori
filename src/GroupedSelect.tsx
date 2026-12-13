/**
 * Native `<select>` with `<optgroup>` sections, styled as soulwindow's `Select`.
 * TODO(soulwindow): move upstream as `SelectOption.group` and import `Select` again.
 */
import { For } from "solid-js";

export interface GroupedOption<T extends string = string> {
  value: T;
  label: string;
  /** Tooltip of the option. */
  title?: string;
}

export interface OptionGroup<T extends string = string> {
  label: string;
  options: readonly GroupedOption<T>[];
}

export function GroupedSelect<T extends string = string>(props: {
  class?: string;
  value: T;
  groups: readonly OptionGroup<T>[];
  onChange?: (value: T) => void;
  disabled?: boolean;
  title?: string;
  "aria-label"?: string;
}) {
  return (
    <select
      class={`input-field ds-select${props.class ? ` ${props.class}` : ""}`}
      value={props.value}
      disabled={props.disabled}
      title={props.title}
      aria-label={props["aria-label"]}
      onChange={(ev) => props.onChange?.(ev.currentTarget.value as T)}
    >
      <For each={props.groups}>
        {(g) => (
          <optgroup label={g.label}>
            <For each={g.options}>
              {(o) => (
                // `selected` too: the value sticks when the options arrive after `value` (see soulwindow's Select).
                <option value={o.value} title={o.title} selected={o.value === props.value}>
                  {o.label}
                </option>
              )}
            </For>
          </optgroup>
        )}
      </For>
    </select>
  );
}
