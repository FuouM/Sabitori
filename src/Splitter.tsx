/**
 * Drag handle on soulwindow's `.daw-splitter` (horizontal bar) / `.daw-splitter--v` (vertical bar) classes, which have
 * no behaviour of their own. TODO(soulwindow): move the behaviour upstream as a Splitter component.
 * The pane size follows the pointer (`onInput`, clamped to `min`..`max()`); `onCommit` gets the final size once.
 */
import { createSignal } from "solid-js";

export function Splitter(props: {
  /** A vertical bar between side-by-side panes (resizes a width); else a horizontal bar (resizes a height). */
  vertical?: boolean;
  /** The pane's size now, px. */
  size: number;
  min: number;
  /** Largest size, px; read when a drag starts (it may depend on the window). */
  max: () => number;
  /** The pane grows when the pointer moves left/up (a pane after the bar): the drag delta is negated. */
  before?: boolean;
  onInput: (size: number) => void;
  onCommit: (size: number) => void;
  "aria-label": string;
}) {
  // The signal only styles the bar; the handlers read `active` (a Solid 2 signal read lags its write until the flush,
  // so the first moves of a fast drag would see the old value).
  const [dragging, setDragging] = createSignal(false);
  let active = false;
  let start = 0;
  let from = 0;
  let max = 0;
  let last = 0;
  const pos = (ev: PointerEvent) => (props.vertical ? ev.clientX : ev.clientY);
  const clamp = (v: number) => Math.round(Math.min(Math.max(v, props.min), Math.max(props.min, max)));

  return (
    <div
      class={["daw-splitter", { "daw-splitter--v": props.vertical, "is-dragging": dragging() }]}
      role="separator"
      aria-orientation={props.vertical ? "vertical" : "horizontal"}
      aria-label={props["aria-label"]}
      aria-valuenow={props.size}
      onPointerDown={(ev) => {
        if (ev.button !== 0) return;
        ev.preventDefault();
        (ev.currentTarget as HTMLElement).setPointerCapture(ev.pointerId);
        start = pos(ev);
        from = props.size;
        max = props.max();
        last = from;
        active = true;
        setDragging(true);
      }}
      onPointerMove={(ev) => {
        if (!active) return;
        const delta = pos(ev) - start;
        last = clamp(from + (props.before ? -delta : delta));
        props.onInput(last);
      }}
      onPointerUp={() => {
        if (!active) return;
        active = false;
        setDragging(false);
        props.onCommit(last);
      }}
      onLostPointerCapture={() => {
        if (!active) return;
        active = false;
        setDragging(false);
        props.onCommit(last);
      }}
    />
  );
}
