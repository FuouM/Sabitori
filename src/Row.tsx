/** One inspector row: label and control on one line; the description is the label's tooltip.
 * SoulWindow's `SettingsRow`, laid out inline by its `Inspector`. */
import type { JSX } from "@solidjs/web";
import { SettingsRow } from "soulwindow/solid";

export function Row(props: { label: string; tip?: string; children: JSX.Element }) {
  return <SettingsRow label={props.label} title={props.tip}>{props.children}</SettingsRow>;
}
