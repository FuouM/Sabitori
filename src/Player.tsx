/**
 * Player of the selected queue item: one `<audio>` element plays one source at a time (the input or an output stem),
 * served by the asset protocol after `allow_media` admits the item's files. `Lanes` draws one waveform lane per source
 * (peaks from the `waveform` command: decoded and reduced in Rust, cached per path and mtime) under a shared playhead.
 */
import { createEffect, createMemo, createSignal, createStore, For, onSettled, Show } from "solid-js";
import { convertFileSrc } from "@tauri-apps/api/core";
import { Loading as Spinner } from "soulwindow/solid";
import {
  AudioWaveform,
  Blend,
  Cylinder,
  Diff,
  Disc,
  Disc3,
  Drum,
  Ellipsis,
  FileMusic,
  Guitar,
  KeyboardMusic,
  MessageSquareQuote,
  MicVocal,
  Music,
  Piano,
  Radio,
  Sparkles,
  Speaker,
  Users,
  WandSparkles,
  Waves,
  Wind,
  type IconNode,
} from "lucide";
import { api, errorText, settle, settledError, settledValue, type Peaks, type QueueItem, type Settled } from "./api";

export interface Source {
  label: string;
  path: string;
  /** An output stem (drawn in the stem colour), else the input. */
  stem: boolean;
  /** Its peaks; null while they load. */
  peaks: () => Settled<Peaks> | null;
}

/** Lucide icons by stem name (lower case; UVR's stem names and the splitter/restorer labels). Drum-kit parts get
 * distinct shapes (Lucide has one drum): kick a drum head, toms a shell, cymbals a ringed disc. */
const STEM_ICONS: Record<string, IconNode> = {
  input: FileMusic,
  vocals: MicVocal,
  "lead vocals": MicVocal,
  "backing vocals": MicVocal,
  instrumental: Music,
  music: Music,
  drums: Drum,
  kick: Disc,
  snare: Drum,
  toms: Cylinder,
  hh: Disc3,
  "hi-hat": Disc3,
  ride: Disc3,
  crash: Disc3,
  cymbals: Disc3,
  bass: Speaker,
  guitar: Guitar,
  "acoustic guitar": Guitar,
  "electric guitar": Guitar,
  sitar: Guitar,
  piano: Piano,
  synth: KeyboardMusic,
  keys: KeyboardMusic,
  strings: Music,
  woodwinds: Wind,
  brass: Wind,
  "wind inst": Wind,
  wind: Wind,
  "pitched percussion": Drum,
  other: Ellipsis,
  reverb: Waves,
  echo: Waves,
  noise: Radio,
  crowd: Users,
  speech: MessageSquareQuote,
  effects: Sparkles,
  sfx: Sparkles,
  restored: WandSparkles,
  similarity: Blend,
  difference: Diff,
};

/** A lane's icon: its stem's, struck through for a stem without it ("No Drums"); deverb outputs by their part. */
function laneIcon(label: string): { node: IconNode; without: boolean } {
  if (/\(reverb only\)$/i.test(label)) return { node: Waves, without: false };
  // "Vocals (Deverbed)", "Instrumental (With Lead Vocals)", ensemble members "Vocals (model)": the stem before the note.
  let stem = label.replace(/\s*\(.*\)$/, "").toLowerCase();
  const without = stem.startsWith("no ");
  if (without) stem = stem.slice(3);
  return { node: STEM_ICONS[stem] ?? AudioWaveform, without };
}

/** A Lucide icon as inline SVG markup (the library's static shape data; no user input reaches it). */
function svgMarkup(node: IconNode): string {
  return node.map(([tag, attrs]) => `<${tag} ${Object.entries(attrs).map(([k, v]) => `${k}="${v}"`).join(" ")}/>`).join("");
}

function LaneIcon(props: { label: string }) {
  const icon = laneIcon(props.label);
  return (
    <span class={icon.without ? "st-lane-icon st-lane-icon--without" : "st-lane-icon"} aria-hidden="true">
      <svg viewBox="0 0 24 24" innerHTML={svgMarkup(icon.node)} />
    </span>
  );
}

/** `waveform`'s column limit (peaks::MAX_COLUMNS). */
const MAX_COLUMNS = 8192;

export function formatTime(seconds: number): string {
  const m = Math.floor(seconds / 60);
  return `${m}:${(seconds - m * 60).toFixed(1).padStart(4, "0")}`;
}

const MEDIA_ERRORS: Record<number, string> = {
  1: "playback aborted",
  2: "network error while reading the file",
  3: "the file could not be decoded",
  4: "the format is not supported",
};

export interface Player {
  sources(): Source[];
  active(): Source | undefined;
  /** Plays `path` from here on, at the same position. */
  select(path: string): void;
  playing(): boolean;
  position(): number;
  /** Seconds: the loaded file's, else the active source's peaks'. */
  duration(): number;
  sampleRate(): number | null;
  /** Why the WebView cannot play `path`; null = it can, or it was not tried yet. */
  mediaError(path: string): string | null;
  toggle(): void;
  stop(): void;
  seek(seconds: number): void;
  /** Lane width in device pixels: the peaks' column count. */
  setColumns(columns: number): void;
}

/** `item`: the selected queue item. */
export function createPlayer(item: () => QueueItem | undefined): Player {
  const audio = new Audio();
  audio.preload = "auto";
  const [columns, setColumns] = createSignal(0);
  /** The item and its files: playback stops when any of them changes. */
  const key = createMemo(() => {
    const it = item();
    if (!it) return "";
    const stems = it.state.kind === "done" ? it.state.result.stems.map((s) => s.path) : [];
    return [it.id, it.path, ...stems].join("\n");
  });
  const sources = createMemo<Source[]>(() => {
    const it = item();
    if (!it) return [];
    const files = [{ label: "Input", path: it.path, stem: false }, ...(it.state.kind === "done" ? it.state.result.stems.map((s) => ({ label: s.stem, path: s.path, stem: true })) : [])];
    const c = columns();
    return files.map((f) => ({
      ...f,
      // One async memo per lane, born with `null`: nothing suspends while a file decodes.
      peaks: c > 0 ? createMemo<Settled<Peaks> | null>(() => settle(api.waveform(f.path, c)), { loadingValue: null }) : () => null,
    }));
  });
  // Another item or other files: back to the first source, stopped at 0.
  const [activePath, setActivePath] = createSignal<string | null>(() => {
    void key();
    return item()?.path ?? null;
  });
  const [position, setPosition] = createSignal<number>(() => {
    void key();
    return 0;
  });
  const [playing, setPlaying] = createSignal(false);
  const [loadedDuration, setLoadedDuration] = createSignal(0);
  const [errors, setErrors] = createStore<Record<string, string>>({});
  const active = () => sources().find((s) => s.path === activePath());
  const activePeaks = () => settledValue(active()?.peaks() ?? null);

  /** The source the element holds; null while none is loaded. */
  let loaded: string | null = null;
  /** Where the next load starts. */
  let startAt = 0;
  let load = 0;
  let frame = 0;
  /** Play was pressed while the source loads: it starts once it can. */
  let wantPlay = false;

  const tick = () => {
    setPosition(audio.currentTime);
    frame = requestAnimationFrame(tick);
  };

  // Loads the active source; a new item resets to its start, another source of the same item keeps the position and
  // the play state. Apply phase: element work only; its events write the signals.
  let lastKey = "";
  let lastPath: string | null = null;
  createEffect(
    () => ({ key: key(), id: item()?.id, path: activePath() }),
    (v) => {
      if (v.key === lastKey && v.path === lastPath) return;
      const sameItem = v.key === lastKey;
      lastKey = v.key;
      lastPath = v.path;
      wantPlay = sameItem && (!audio.paused || wantPlay);
      startAt = sameItem && loaded ? audio.currentTime : sameItem ? startAt : 0;
      const ticket = ++load;
      loaded = null;
      audio.pause();
      if (!sameItem || !v.path) {
        audio.removeAttribute("src");
        audio.load();
      }
      if (v.id === undefined || !v.path) return;
      const path = v.path;
      api.allowMedia(v.id).then(
        () => {
          if (ticket !== load) return;
          loaded = path;
          audio.src = convertFileSrc(path);
          audio.addEventListener(
            "loadedmetadata",
            () => {
              if (ticket !== load) return;
              audio.currentTime = Math.min(startAt, audio.duration || startAt);
              if (wantPlay) void audio.play().catch(() => {});
              wantPlay = false;
            },
            { once: true },
          );
        },
        (e: unknown) => ticket === load && setErrors((s) => void (s[path] = errorText(e))),
      );
    },
  );

  onSettled(() => {
    const on: [string, () => void][] = [
      ["playing", () => {
        setPlaying(true);
        cancelAnimationFrame(frame);
        frame = requestAnimationFrame(tick);
      }],
      ["pause", () => {
        setPlaying(false);
        cancelAnimationFrame(frame);
        setPosition(audio.currentTime);
      }],
      ["ended", () => setPlaying(false)],
      ["seeked", () => setPosition(audio.currentTime)],
      ["durationchange", () => setLoadedDuration(Number.isFinite(audio.duration) ? audio.duration : 0)],
      ["emptied", () => setLoadedDuration(0)],
      ["loadedmetadata", () => {
        const path = loaded;
        if (path && path in errors) setErrors((s) => void delete s[path]);
      }],
      ["error", () => {
        const path = loaded;
        const err = audio.error;
        if (path && err) setErrors((s) => void (s[path] = err.message || MEDIA_ERRORS[err.code] || `media error ${err.code}`));
      }],
    ];
    for (const [type, fn] of on) audio.addEventListener(type, fn);
    return () => {
      for (const [type, fn] of on) audio.removeEventListener(type, fn);
      cancelAnimationFrame(frame);
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
    };
  });

  const duration = () => loadedDuration() || (activePeaks() ? activePeaks()!.frames / activePeaks()!.sampleRate : 0);
  return {
    sources,
    active,
    select: setActivePath,
    playing,
    position,
    duration,
    sampleRate: () => activePeaks()?.sampleRate ?? null,
    mediaError: (path) => errors[path] ?? null,
    toggle() {
      if (!loaded || audio.readyState === 0) wantPlay = !wantPlay;
      else if (audio.paused) void audio.play().catch(() => {});
      else audio.pause();
    },
    stop() {
      wantPlay = false;
      audio.pause();
      startAt = 0;
      if (loaded && audio.readyState > 0) audio.currentTime = 0;
      setPosition(0);
    },
    seek(seconds) {
      const t = Math.max(0, Math.min(seconds, duration() || seconds));
      startAt = t;
      setPosition(t);
      if (loaded && audio.readyState > 0) audio.currentTime = t;
    },
    setColumns: (c) => setColumns(Math.min(MAX_COLUMNS, c)),
  };
}

/** One lane per source, stacked, with a shared playhead. Label: picks the source that plays; waveform: click or drag to seek. */
export function Lanes(props: { player: Player; height: number }) {
  const p = props.player;
  const [size, setSize] = createSignal({ w: 0, h: 0 });
  let area!: HTMLDivElement;

  onSettled(() => {
    // Resizes settle before new peaks are asked for: one decode per resize, not per frame.
    let timer = 0;
    let first = true;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry!.contentRect;
      setSize({ w: width, h: height });
      window.clearTimeout(timer);
      timer = window.setTimeout(() => p.setColumns(Math.round(width * window.devicePixelRatio)), first ? 0 : 150);
      first = false;
    });
    observer.observe(area);
    return () => {
      observer.disconnect();
      window.clearTimeout(timer);
    };
  });

  const seekAt = (ev: PointerEvent) => {
    const r = area.getBoundingClientRect();
    p.seek((Math.min(Math.max(ev.clientX - r.left, 0), r.width) / Math.max(1, r.width)) * p.duration());
  };
  const laneH = () => size().h / Math.max(1, p.sources().length);

  return (
    <section class="daw-timeline-panel st-lanes" aria-label="Player" style={{ height: `${props.height}px` }}>
      <div class="st-lane-heads">
        <For each={p.sources()}>
          {(s) => (
            <button
              type="button"
              class={["st-lane-head", { "st-lane-head--active": p.active()?.path === s.path }]}
              title={`${s.path}\nClick to play this source`}
              aria-pressed={p.active()?.path === s.path ? "true" : "false"}
              onClick={() => p.select(s.path)}
            >
              <span class="st-lane-title">
                <LaneIcon label={s.stem ? s.label : "input"} />
                {s.label}
              </span>
              <Show when={p.mediaError(s.path)}>
                {(msg) => (
                  <span class="st-error st-lane-note" title={msg()}>
                    can't play this format
                  </span>
                )}
              </Show>
            </button>
          )}
        </For>
      </div>
      <div
        ref={area}
        class="daw-timeline st-lane-area"
        role="slider"
        aria-label="Playback position"
        aria-valuemin={0}
        aria-valuemax={p.duration()}
        aria-valuenow={p.position()}
        onPointerDown={(ev) => {
          if (ev.button !== 0) return;
          area.setPointerCapture(ev.pointerId);
          seekAt(ev);
        }}
        onPointerMove={(ev) => area.hasPointerCapture(ev.pointerId) && seekAt(ev)}
        onPointerUp={(ev) => area.hasPointerCapture(ev.pointerId) && area.releasePointerCapture(ev.pointerId)}
      >
        <For each={p.sources()}>{(s, i) => <Lane source={s} top={i() * laneH()} width={size().w} height={laneH()} active={p.active()?.path === s.path} />}</For>
        <div class="st-playhead" style={{ left: `${p.duration() > 0 ? Math.min(100, (p.position() / p.duration()) * 100) : 0}%` }} />
      </div>
    </section>
  );
}

function Lane(props: { source: Source; top: number; width: number; height: number; active: boolean }) {
  let canvas!: HTMLCanvasElement;
  createEffect(
    () => ({ peaks: settledValue(props.source.peaks()), w: props.width, h: props.height, stem: props.source.stem }),
    (v) => draw(canvas, v.peaks, v.w, v.h, v.stem),
  );
  return (
    <div class={["st-lane", { "st-lane--active": props.active }]} style={{ top: `${props.top}px`, height: `${props.height}px` }}>
      <canvas ref={canvas} class="daw-timeline-canvas" />
      <Show when={props.source.peaks() === null}>
        <div class="st-wave-overlay">
          <Spinner inline message="Reading audio" />
        </div>
      </Show>
      <Show when={settledError(props.source.peaks())}>{(msg) => <div class="st-wave-overlay st-error">{msg()}</div>}</Show>
    </div>
  );
}

/** One band per channel; each column a bar from its min to its max. Colours: SoulWindow timeline tokens. */
function draw(canvas: HTMLCanvasElement, p: Peaks | undefined, w: number, h: number, stem: boolean) {
  const dpr = window.devicePixelRatio;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  canvas.style.width = `${w}px`;
  canvas.style.height = `${h}px`;
  const ctx = canvas.getContext("2d");
  if (!ctx || !p || canvas.width === 0) return;
  const css = getComputedStyle(canvas);
  const bands = p.channels.length;
  const bandH = canvas.height / bands;
  const columns = p.channels[0]?.min.length ?? 0;
  const step = canvas.width / Math.max(1, columns);
  const barW = Math.max(1, Math.ceil(step));
  ctx.fillStyle = css.getPropertyValue("--tl-lane-border").trim();
  ctx.fillRect(0, canvas.height - Math.max(1, Math.round(dpr)), canvas.width, Math.max(1, Math.round(dpr)));
  ctx.fillStyle = css.getPropertyValue(stem ? "--tl-wave-vocal" : "--tl-wave-mix").trim();
  p.channels.forEach((ch, band) => {
    const mid = bandH * (band + 0.5);
    const amp = bandH / 2 - dpr;
    for (let c = 0; c < columns; c++) {
      const top = mid - Math.min(1, ch.max[c]!) * amp;
      const bottom = mid - Math.max(-1, ch.min[c]!) * amp;
      ctx.fillRect(Math.floor(c * step), top, barW, Math.max(1, bottom - top));
    }
  });
}
