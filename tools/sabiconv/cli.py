"""What every converter's command line shares: stderr logging, the common options, model selection, the models
dir, the export folders and the per-model job loop."""

import contextlib
import json
import os
import shutil
import sys
import time

from . import TOOLS


def log(msg):
    print(msg, file=sys.stderr, flush=True)


class Phases(dict):
    """Wall seconds per named converter phase (`with phases("export"): ...`), for the job's JSON result."""

    @contextlib.contextmanager
    def __call__(self, name):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self[name] = round(self.get(name, 0.0) + time.perf_counter() - t0, 1)


def add_common_args(p, model_help, list_help, verify_help="audio file for the parity chunk (default: synthetic mix)"):
    p.add_argument("--uvr-dir", help="UVR install (default: $SABITORI_UVR_DIR)")
    p.add_argument("--out", default=None, help="models dir (default: $SABITORI_MODELS_DIR or the repo's models/)")
    p.add_argument("--model", nargs="+", default=[], help=model_help)
    p.add_argument("--list", action="store_true", help=list_help)
    p.add_argument("--verify-audio", default=None, help=verify_help)
    p.add_argument("--force", action="store_true", help="re-export existing outputs")
    p.add_argument("--threads", type=int, default=6, help="CPU threads for torch and ORT (default 6)")


def select_models(models, names, where):
    """The models `names` asks for (file names, with or without extension), in that order; all when it is empty.
    Exits naming the ones not found in `where`."""
    if not names:
        return models
    by_name = {}
    for m in models:
        by_name[m.name] = by_name[os.path.splitext(m.name)[0]] = m
    missing = [n for n in names if n not in by_name]
    if missing:
        sys.exit(f"not in {where}: {missing} (see --list)")
    return [by_name[n] for n in names]


def export_dir(models_dir, source_file, suffix):
    """`<models_dir>/<stem>-<suffix>`: the export folder of UVR model file `source_file`, named after its file stem
    with every character outside `A-Za-z0-9._-` replaced by `_` (same rule as the Rust `catalog::export_dir_name`)."""
    stem = os.path.splitext(os.path.basename(source_file))[0]
    return os.path.join(models_dir, export_dir_name(stem, suffix))


def export_dir_name(stem, suffix):
    safe = "".join(c if c.isascii() and (c.isalnum() or c in "._-") else "_" for c in stem)
    return f"{safe}-{suffix}"


def existing_export(out_dir, force, name, formats):
    """The job result when `out_dir` already holds an export in one of the manifest `formats` and `force` is off,
    else None (an older format is stale and converts again)."""
    path = os.path.join(out_dir, "manifest.json")
    if force or not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        if json.load(f).get("format") not in formats:
            return None
    log(f"{name}: {out_dir} exists, skipped (--force to redo)")
    return {"model": name, "skipped": out_dir}


def partial_dir(out_dir):
    """`out_dir`'s empty work folder: graphs are written there and `manifest.publish` moves it into place."""
    tmp_dir = out_dir + ".partial"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir)
    return tmp_dir


def default_models_dir():
    """SABITORI_MODELS_DIR, else the repo's `models/` (env.ps1 sets the same for dev builds; the portable
    app's default is `models/` next to its executable)."""
    return os.environ.get("SABITORI_MODELS_DIR") or os.path.join(os.path.dirname(TOOLS), "models")


def run_jobs(jobs):
    """Runs (entry, convert) jobs in order: `convert` None means the entry is the result (an unsupported model);
    otherwise its result, or the entry with the error when it raises (the next job still runs). Each result is
    logged; all are printed as JSON on stdout, and the process exits 1 when any job failed."""
    results, failed = [], False
    for entry, convert in jobs:
        if convert is None:
            results.append(entry)
            continue
        try:
            r = convert()
        except Exception as e:  # report and continue with the next model; exit status says it failed
            failed = True
            r = {**entry, "error": f"{type(e).__name__}: {e}"}
        log(json.dumps(r))
        results.append(r)
    print(json.dumps(results, indent=2))
    sys.exit(1 if failed else 0)
