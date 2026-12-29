"""Verification of exported graphs: the audio chunk, ORT CPU sessions and stage-chain runs, SDR against torch."""

import json
import os
import shutil
import time

import numpy as np

import resampy022  # tools/golden (on sys.path via the package)

from .stages import live_after

MIN_SDR_DB = 100.0  # every graph must reach this SDR against the torch forward
SLICE_LIVE_MAX = 1 << 30  # live memory of one verification slice of a row-sliced stage
SAMPLE_RATE = 44100  # verification audio rate (UVR runs every converted family at 44.1 kHz)
VERIFY_OFFSET_S = 30  # verify chunk start in --verify-audio (earlier if the file is shorter)


def synthetic_mix(n):
    """Deterministic stereo test mix: plucked harmonic notes, a kick-like thump, and noise."""
    rng = np.random.default_rng(1234)
    t = np.arange(n) / SAMPLE_RATE
    mix = np.zeros((2, n))
    for k, f0 in enumerate((110.0, 164.81, 220.0, 329.63, 440.0, 587.33)):
        start = int(k * 0.4 * SAMPLE_RATE) % max(n // 2, 1)
        env = np.zeros(n)
        env[start:] = np.exp(-3.0 * (t[start:] - t[start]))
        note = sum(np.sin(2 * np.pi * f0 * h * t + h) / h for h in range(1, 9)) * env
        pan = k / 5.0
        mix[0] += note * (1 - pan) * 0.12
        mix[1] += note * pan * 0.12
    beat = (t % 0.5) < 0.08
    mix += (np.sin(2 * np.pi * 55 * t) * np.exp(-30 * (t % 0.5)) * beat * 0.3)[None]
    mix += rng.standard_normal((2, n)) * 0.02
    return mix.astype(np.float32)


def verify_chunk(path, uvr, chunk, sr=SAMPLE_RATE):
    """`chunk` samples of `path` (resampled to `sr` as UVR loads it, from VERIFY_OFFSET_S on or earlier), stereo
    float32; the synthetic mix without a file."""
    if path is None:
        return synthetic_mix(chunk)
    mix = resampy022.load(path, uvr, sr)
    if mix.shape[0] == 1:
        mix = np.concatenate([mix, mix])
    start = max(0, min(VERIFY_OFFSET_S * sr, mix.shape[1] - chunk))
    part = mix[:, start : start + chunk]
    if part.shape[1] < chunk:
        part = np.pad(part, ((0, 0), (0, chunk - part.shape[1])))
    return np.ascontiguousarray(part, dtype=np.float32)


def cpu_session(path, threads, optimize=True, rows=None, arena=False):
    """ORT CPU session for verification. By default no memory arena or memory pattern: each op's buffers go back
    to the OS when freed, instead of the session holding its peak (with them, a staged Roformer verify ran out of
    RAM). `arena`: keep them, for a session run several times on small slices (its peak is one slice's): reused
    buffers skip the page faults of fresh allocations (BS-Roformer time/freq stage slices: 1.6x faster).
    `optimize=False` skips graph optimization: on one large unrolled-LSTM graph (VR v5.1, ~200 MB) its passes ran
    single-threaded for many minutes; the math checked is the same. `rows` pins the free row axis (as the runtime
    does): with it free, creating a session for one unrolled 517-step Bandit GRU took 199 s instead of 2 s."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.enable_cpu_mem_arena = arena
    so.enable_mem_pattern = arena
    if not optimize:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if rows is not None:
        so.add_free_dimension_override_by_name("rows", rows)
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def sdr_db(ref, est):
    ref = ref.astype(np.float64)
    err = np.sum((ref - est.astype(np.float64)) ** 2)
    return float(10 * np.log10(np.sum(ref**2) / max(err, 1e-30)))


def _rows(axis, start, end):
    """The index of rows `start`..`end` along `axis`."""
    return (slice(None),) * axis + (slice(start, end),)


def run_chain(tmp_dir, chain, feeds, threads, keep=None, phases=None):
    """ORT CPU run of a stage chain from `feeds` ({name: array}: the model's inputs). Row-sliced stages run in 7-8
    slices (the last one shorter; more when a slice's live memory would pass SLICE_LIVE_MAX), as the runtime runs them. `keep`: {tensor: [(axis, rows), ...] or None}, copies of
    chain tensors: the first `rows` along each `axis`, under the key (tensor, axis), or whole, under its name. Returns ({output: array} of the last stage, kept tensors,
    seconds)."""
    env, kept = dict(feeds), {}
    keep = keep or {}
    t0 = time.perf_counter()
    for i, st in enumerate(chain):
        sess = cpu_session(os.path.join(tmp_dir, st.file), threads, arena=st.rows is not None)
        feeds = {g: env[n] for g, n in zip(st.graph_inputs, st.inputs)}  # by the graph's own names
        if st.rows is None:
            outs = sess.run(st.graph_outputs, feeds)
        else:
            size, axes = st.rows
            in_axes = {g: axes[n] for g, n in zip(st.graph_inputs, st.inputs)}
            step = max(1, size // 7)  # 7-8 slices, the last one shorter
            if getattr(st, "memory", None):  # more where they would be large (DeFormer's fusion stages)
                step = max(1, min(step, SLICE_LIVE_MAX // max(1, st.memory["perRow"])))
            outs = []
            for r in range(0, size, step):
                end = min(r + step, size)
                part = sess.run(st.graph_outputs, {g: np.ascontiguousarray(v[_rows(in_axes[g], r, end)]) for g, v in feeds.items()})
                if not outs:  # written in place: no second copy of a tensor that may be over 1 GB
                    outs = [np.empty((*p.shape[:axes[o]], size, *p.shape[axes[o] + 1 :]), p.dtype)
                            for o, p in zip(st.outputs, part)]
                for o, out, p in zip(st.outputs, outs, part):
                    out[_rows(axes[o], r, end)] = p
        env.update(zip(st.outputs, outs))
        for n in [*st.inputs, *st.outputs]:
            if n not in keep:
                continue
            if keep[n] is None:
                if n not in kept:
                    kept[n] = env[n].copy()
                continue
            for axis, rows in keep[n]:
                if (n, axis) not in kept:
                    kept[n, axis] = np.ascontiguousarray(env[n].take(range(rows), axis=axis))
        del sess, outs, feeds
        env = {k: v for k, v in env.items() if k in live_after(chain, i)}
    return {n: env[n] for n in chain[-1].outputs}, kept, time.perf_counter() - t0


def check_sdr(checks, result, tmp_dir, what="SDR"):
    """Fails the export (its partial folder removed) unless every check's SDR exceeds MIN_SDR_DB."""
    bad = {k: v for k, v in checks.items() if not v > MIN_SDR_DB}
    if bad:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RuntimeError(f"ORT CPU vs torch {what} <= {MIN_SDR_DB} dB for {bad}: {json.dumps(result)}")
