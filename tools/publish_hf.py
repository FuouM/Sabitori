"""Publish the converted models in the models dir to the Hugging Face model repo FuouM/Sabitori_UVR.

    publish_hf.py [--models-dir DIR] [--cli EXE] [--stage DIR] [--dry-run] [--upload] [--only-published]
                  [--remove DIR ...]

Every export folder of the models dir (`<name>-t<dimT>` MDX-C, `<name>-w<window>` VR, `<name>-c<chunk>` Apollo,
`<name>-mdx` MDX-Net; `.partial` folders and `.ortcache` are skipped) becomes `models/<dir>/` of the repo, listed in
`index.json` (sha256 and size of every file, and for each graph the backends that may run it, from
`sabitori-cli export-files`: Sabitori downloads only those) and the model card `README.md`. Author, source and license of each
source checkpoint come from `tools/hf/models.json`. An export is refused (the run fails, nothing is staged) when its
manifest is in an old format, lacks `uvrData`, or its source file has no `models.json` entry with the same hash.

    --stage DIR   builds the repo layout in DIR (files hard-linked from the models dir when on the same volume, else
                  copied); stale exports in DIR are removed
    --dry-run     prints what an upload would change against the remote `index.json` (when reachable)
    --upload      stages, then pushes DIR in one commit (token: `HF_TOKEN` or the `huggingface-cli login` cache)
    --only-published  leaves out local exports the hub does not have yet (update the published ones only)
    --remove DIR  deletes that export from the hub (model removal)

Exports on the hub that are not in the models dir stay published as they are (their index entries are carried
over, their files untouched), so the models dir need not keep a copy of everything published. Only `--remove`
deletes an export from the hub; an export's files that a new version no longer has are deleted with it.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

from sabiconv.cli import default_models_dir, export_dir_name, log
from sabiconv.manifest import MDXC_FORMATS, mdxc_format
from sabiconv.uvr import secondary_stem

REPO = "FuouM/Sabitori_UVR"
HUB_URL = f"https://huggingface.co/{REPO}/resolve/main"  # SABITORI_HUB_URL overrides it, as for downloads
MODELS_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf", "models.json")
INDEX_FORMAT = 1
FAMILIES = ("mdxNet", "mdxC", "vr", "apollo")  # catalog::Family order
FAMILY_TITLES = {"mdxNet": "MDX-Net",
                 "mdxC": "MDX-C (Roformer, SCNet, MDX23C, Bandit; MSST: BS-Conformer, BS-Mamba2, DTTNet, SCNet "
                         "variants, Segmentation Models, Swin UperNet; DeFormer; Stem Fission)",
                 "vr": "VR Architecture",
                 "apollo": "Apollo (restoration)"}
FORMATS = {"mdxNet": (1,), "mdxC": MDXC_FORMATS, "vr": (2,), "apollo": (3,)}  # manifest formats read per family
MDX_PARAMS = ("mdx_n_fft_scale_set", "mdx_dim_f_set", "mdx_dim_t_set", "compensate", "primary_stem")
SKIP = (".ortcache",)
BLOCK = 1 << 24  # sha256 read size (16 MiB)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(BLOCK):
            h.update(block)
    return h.hexdigest()


def family_of(m):
    """Family of a manifest, as `catalog::read_export` tells them apart."""
    if m.get("family") in ("mdxNet", "vr"):
        return m["family"]
    if m.get("modelType") == "Apollo":
        return "apollo"
    if "modelType" in m:
        return "mdxC"
    return None


def describe(family, m):
    """(variant, folder suffix, modelType, stems) of an export, as the catalog lists it."""
    if family == "mdxNet":
        primary = m["uvrData"]["primary_stem"]
        return 0, "mdx", "MDX-Net", [primary, secondary_stem(primary)]
    if family == "vr":
        kind = "VR v5.1" if m["vr51"] else "VR v5"
        return m["window"], f"w{m['window']}", kind, [m["primaryStem"], m["secondaryStem"]]
    if family == "apollo":
        chunk = m["apollo"]["chunkSize"]
        return chunk, f"c{chunk}", m["modelType"], ["restored"]
    return m["dimT"], f"t{m['dimT']}", m["modelType"], list(m["stems"])


def graph_backends(cli, path):
    """{graph file: backends that may run it} of one export folder (`sabitori-cli export-files`)."""
    out = subprocess.run([cli, "--json", "export-files", path], capture_output=True, text=True)
    if out.returncode != 0:
        raise ValueError(f"export-files failed: {out.stderr.strip()}")
    return {f["path"]: f["backends"] for f in json.loads(out.stdout)["files"]}


def read_export(path, credits, cli):
    """(model key, model fields, export entry, manifest) of one export folder; ValueError says why it is refused."""
    name = os.path.basename(path)
    mpath = os.path.join(path, "manifest.json")
    if not os.path.isfile(mpath):
        raise ValueError("no manifest.json")
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    family = family_of(m)
    if family is None:
        raise ValueError("manifest names no family")
    if m.get("format") not in FORMATS[family]:
        raise ValueError(f"{family} manifest format {m.get('format')}, current is {FORMATS[family]}: convert it again")
    if family == "mdxC" and m["format"] < mdxc_format(m):
        raise ValueError(f"manifest format {m['format']} but it uses format-{mdxc_format(m)} fields (older Sabitori "
                         "would ignore them): convert it again")
    if not isinstance(m.get("uvrData"), dict):
        raise ValueError("manifest has no uvrData: convert it again")
    if family == "mdxNet" and (missing := [k for k in MDX_PARAMS if k not in m["uvrData"]]):
        raise ValueError(f"uvrData lacks the MDX parameters {missing}")
    src = m["source"]
    credit = credits.get(src["file"])
    if credit is None:
        raise ValueError(f"{src['file']} has no entry in tools/hf/models.json")
    if credit["hash"] != src["hash"] or credit["family"] != family:
        raise ValueError(f"{src['file']}: models.json has {credit['family']} {credit['hash']}, the export is "
                         f"{family} {src['hash']}")
    variant, suffix, model_type, stems = describe(family, m)
    expected = export_dir_name(os.path.splitext(src["file"])[0], suffix)
    if name != expected:
        raise ValueError(f"folder name should be {expected}")
    backends = graph_backends(cli, path)
    files = []
    for dirpath, dirnames, names in os.walk(path):
        dirnames.sort()
        for n in sorted(names):
            p = os.path.join(dirpath, n)
            rel = os.path.relpath(p, path).replace(os.sep, "/")
            f = {"path": rel, "size": os.path.getsize(p), "sha256": sha256(p)}
            if rel in backends:
                f["backends"] = backends.pop(rel)
            files.append(f)
    if backends:
        raise ValueError(f"the manifest names graphs the folder lacks: {', '.join(sorted(backends))}")
    files.sort(key=lambda f: f["path"])
    model = {
        "name": os.path.splitext(src["file"])[0],
        "family": family,
        "modelType": model_type,
        "stems": stems,
        "source": {"file": src["file"], "hash": src["hash"]},
        "author": credit["author"],
        "sourceUrl": credit["sourceUrl"],
        "license": credit["license"],
        "licenseUrl": credit["licenseUrl"],
    }
    export = {"dir": name, "variant": variant, "size": sum(f["size"] for f in files), "files": files}
    return (family, src["file"]), model, export, m


def build_index(models_dir, credits, cli, only=None):
    """The repo's `index.json` and each export's manifest (by folder), or exits listing every refused export;
    `only`: the export folders to take (None: all)."""
    models, manifests, refused = {}, {}, []
    for name in sorted(os.listdir(models_dir)):
        path = os.path.join(models_dir, name)
        if not os.path.isdir(path) or name.endswith(".partial") or name in SKIP or (only is not None and name not in only):
            continue
        log(f"hashing {name}")
        try:
            key, model, export, manifest = read_export(path, credits, cli)
        except (ValueError, KeyError) as e:
            refused.append(f"{name}: {e if isinstance(e, ValueError) else f'manifest lacks {e}'}")
            continue
        entry = models.setdefault(key, {**model, "exports": []})
        if entry["modelType"] != model["modelType"] or entry["stems"] != model["stems"]:
            refused.append(f"{name}: modelType/stems differ from the other exports of {model['name']}")
            continue
        entry["exports"].append(export)
        manifests[name] = manifest
    if refused:
        raise SystemExit("refused exports:\n  " + "\n  ".join(refused))
    ordered = sorted(models.values(), key=lambda e: (FAMILIES.index(e["family"]), e["name"].lower()))
    for e in ordered:
        e["exports"].sort(key=lambda x: x["variant"])
    return {"format": INDEX_FORMAT, "models": ordered}, manifests


# ---------------------------------------------------------------- model card


def gib(n):
    return f"{n / (1 << 30):.2f} GB" if n >= 1 << 30 else f"{n / (1 << 20):.0f} MB"


def link(text, url):
    return f"[{text}]({url})" if url else text


def verify_text(m):
    """The manifest's converter version and `verify` block (ORT CPU vs the torch model, SDR in dB)."""
    if "converter" not in m:
        return "copy of UVR's .onnx"
    parts = [f"{'main' if k == 'cpuSdrDb' else k.removesuffix('CpuSdrDb')} {val:.1f}"
             for k, val in m.get("verify", {}).items() if k.endswith(("CpuSdrDb", "cpuSdrDb"))]
    return f"converter {m['converter']['version']}" + (f"; CPU SDR dB: {', '.join(parts)}" if parts else "")


def readme(index, manifests, credits):
    variant_label = {"mdxNet": lambda v: "package", "mdxC": lambda v: f"dimT {v}", "vr": lambda v: f"window {v}",
                     "apollo": lambda v: f"chunk {v} s"}
    out = [
        "---",
        "license: other",
        "license_name: per-model",
        "library_name: onnx",
        "pipeline_tag: audio-to-audio",
        "tags:",
        *(f"- {t}" for t in ("audio", "music-source-separation", "source-separation", "vocal-remover",
                             "ultimate-vocal-remover", "uvr", "onnx", "sabitori")),
        "---",
        "",
        "# Sabitori UVR models",
        "",
        "ONNX exports of the [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) (UVR) model "
        "collection for **Sabitori**, a Rust rewrite of UVR that runs them on ONNX Runtime (DirectML, WebGPU, CPU) "
        "with UVR's own numerics. The models here were trained by the people credited below; Sabitori only converts "
        "them.",
        "",
        "## Use",
        "",
        "Sabitori downloads these models itself (the app's model manager and model list, or the CLI's `download` "
        "command): it reads `index.json`, fetches an export's manifest and the graphs its backend runs (`index.json` "
        "lists the backends of each graph) into its models dir and checks every file's sha256. You do not need "
        "UVR installed. Each `models/<folder>` is one export: `manifest.json` (parameters, stems, memory plan, UVR's "
        "model data) plus its ONNX graphs. The graphs expect Sabitori's pre- and post-processing (STFT, chunking); "
        "they are not standalone separators.",
        "",
        "## Weights, licenses and removal",
        "",
        "The weights belong to their authors. Each model is credited to its author with the license its author "
        "stated, or \"none stated\" when the source states none; no license is granted here beyond the author's. "
        "If you are an author and want a model removed, open an issue or discussion on this repository and it will "
        "be removed.",
        "",
        "Verification: every converted export was checked against the original torch model on ONNX Runtime CPU "
        "(SDR in dB over one chunk or 20 s of windows; Sabitori's converters require > 100 dB). MDX-Net packages "
        "are byte-identical copies of UVR's `.onnx` files.",
    ]
    for family in FAMILIES:
        models = [m for m in index["models"] if m["family"] == family]
        if not models:
            continue
        out += ["", f"## {FAMILY_TITLES[family]}", "", "| Model | Author | Source | License | Stems | Exports |",
                "|---|---|---|---|---|---|"]
        notes = []
        for m in models:
            exports = "<br>".join(f"`{variant_label[family](e['variant'])}` {gib(e['size'])}, "
                                  f"{verify_text(manifests[e['dir']])}" for e in m["exports"])
            out.append(f"| {m['name']} | {m['author']} | {link('source', m['sourceUrl'])} | "
                       f"{link(m['license'], m['licenseUrl'])} | {', '.join(m['stems'])} | {exports} |")
            if note := credits[m["source"]["file"]].get("note"):
                notes.append(f"- {m['name']}: {note}")
        if notes:
            out += ["", "Notes:", "", *notes]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- stage, compare, upload


def stage(stage_dir, models_dir, index, card, local):
    """The repo layout in `stage_dir`: the exports of `local` (folders in the models dir) and the index; other
    exports and files are removed from it (exports carried over from the hub are not staged)."""
    root = os.path.join(stage_dir, "models")
    os.makedirs(root, exist_ok=True)
    same_volume = os.stat(models_dir).st_dev == os.stat(stage_dir).st_dev
    keep = {e["dir"]: {f["path"] for f in e["files"]} for m in index["models"] for e in m["exports"] if e["dir"] in local}
    for name in os.listdir(root):
        if name not in keep:
            log(f"stage: removing {name}")
            shutil.rmtree(os.path.join(root, name))
    for name, files in keep.items():
        dst_dir = os.path.join(root, name)
        for dirpath, _, names in os.walk(dst_dir):
            for n in names:
                p = os.path.join(dirpath, n)
                if os.path.relpath(p, dst_dir).replace(os.sep, "/") not in files:
                    os.remove(p)
        for rel in sorted(files):
            src, dst = os.path.join(models_dir, name, rel), os.path.join(dst_dir, rel)
            if os.path.exists(dst):
                if os.path.samefile(src, dst) or (not same_volume and _same_copy(src, dst)):
                    continue
                os.remove(dst)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if same_volume:
                os.link(src, dst)
            else:
                shutil.copy2(src, dst)
    for fname, text in (("index.json", json.dumps(index, indent=2) + "\n"), ("README.md", card)):
        with open(os.path.join(stage_dir, fname), "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    log(f"staged {len(keep)} exports in {stage_dir} ({'hard links' if same_volume else 'copies'})")


def _same_copy(src, dst):
    a, b = os.stat(src), os.stat(dst)
    return a.st_size == b.st_size and a.st_mtime_ns == b.st_mtime_ns


def merge_remote(index, manifests, remote, remove):
    """Adds the hub's exports that are not in `index` (the models dir's) and not named in `remove` to `index`, as
    the hub lists them, and their manifests (fetched) to `manifests`; returns their dirs."""
    local = {e["dir"] for m in index["models"] for e in m["exports"]}
    by_key = {(m["family"], m["source"]["file"]): m for m in index["models"]}
    carried = []
    for rm in remote["models"]:
        for e in rm["exports"]:
            if e["dir"] in local or e["dir"] in remove:
                continue
            entry = by_key.get((rm["family"], rm["source"]["file"]))
            if entry is None:
                entry = by_key[(rm["family"], rm["source"]["file"])] = {**rm, "exports": []}
                index["models"].append(entry)
            entry["exports"].append(e)
            manifests[e["dir"]] = remote_json(f"models/{e['dir']}/manifest.json")
            carried.append(e["dir"])
    index["models"].sort(key=lambda e: (FAMILIES.index(e["family"]), e["name"].lower()))
    for m in index["models"]:
        m["exports"].sort(key=lambda x: x["variant"])
    return carried


def remote_json(path):
    with urllib.request.urlopen(f"{os.environ.get('SABITORI_HUB_URL', HUB_URL)}/{path}", timeout=30) as r:
        return json.load(r)


def delete_patterns(index, remote):
    """Hub paths to delete: exports the index no longer has, and files a published export no longer has."""
    new = {e["dir"]: {f["path"] for f in e["files"]} for m in index["models"] for e in m["exports"]}
    out = []
    for m in remote["models"]:
        for e in m["exports"]:
            if e["dir"] not in new:
                out.append(f"models/{e['dir']}/**")
            else:
                out += [f"models/{e['dir']}/{f['path']}" for f in e["files"] if f["path"] not in new[e["dir"]]]
    return out


def remote_index():
    """The repo's current `index.json`: (index, None), ({"models": []}, None) when it has none, (None, reason) when
    the hub is not reachable."""
    url = f"{os.environ.get('SABITORI_HUB_URL', HUB_URL)}/index.json"
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.load(r), None
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return {"models": []}, None
        return None, f"{url}: HTTP {e.code}"
    except urllib.error.URLError as e:
        return None, f"{url}: {e.reason}"


def dry_run(index, remote, carried):
    old = {e["dir"]: (m["name"], e) for m in remote["models"] for e in m["exports"]}
    new = {e["dir"]: (m["name"], e) for m in index["models"] for e in m["exports"]}
    upload = 0
    for d in sorted(set(old) | set(new)):
        if d not in new:
            print(f"remove  {d}  {old[d][0]}")
            continue
        name, e = new[d]
        if d in carried:
            print(f"keep    {d}  {name}  (hub only)")
            continue
        before = {f["path"]: f["sha256"] for f in old[d][1]["files"]} if d in old else {}
        changed = [f for f in e["files"] if before.get(f["path"]) != f["sha256"]]
        gone = sorted(set(before) - {f["path"] for f in e["files"]})
        if d not in old:
            status = "add    "
        elif changed or gone:
            status = "update "
        else:
            print(f"same    {d}  {name}")
            continue
        size = sum(f["size"] for f in changed)
        upload += size
        print(f"{status} {d}  {name}  ({len(changed)} files, {gib(size)}"
              + (f"; deletes {', '.join(gone)}" if gone else "") + ")")
    print(f"index: {sum(len(m['exports']) for m in index['models'])} exports of {len(index['models'])} models; "
          f"upload {gib(upload)} plus index.json and README.md")


def push(stage_dir, deletes):
    from huggingface_hub import HfApi, get_token

    if get_token() is None:
        raise SystemExit("no Hugging Face token: set HF_TOKEN or run `huggingface-cli login`")
    # One commit: the exports, index.json and the card land together; `deletes` (removed exports, files a new
    # version dropped) go in the same commit, carried-over exports are not touched.
    info = HfApi().upload_folder(repo_id=REPO, repo_type="model", folder_path=stage_dir,
                                 commit_message="Update Sabitori models", ignore_patterns=[".cache/**"],
                                 delete_patterns=deletes or None)
    print(f"uploaded: {info.commit_url}")


def default_cli():
    """The newest sabitori-cli build of the repo (target/release or target/debug), or None."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exe = "sabitori-cli.exe" if os.name == "nt" else "sabitori-cli"
    builds = [p for p in (os.path.join(root, "target", d, exe) for d in ("release", "debug")) if os.path.isfile(p)]
    return max(builds, key=os.path.getmtime, default=None)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models-dir", default=default_models_dir(),
                   help="models dir holding the exports (default: SABITORI_MODELS_DIR, else the repo's models/)")
    p.add_argument("--cli", default=default_cli(),
                   help="sabitori-cli executable for `export-files` (default: the repo's target/release, else target/debug)")
    p.add_argument("--stage", metavar="DIR", help="build the repo layout in DIR")
    p.add_argument("--dry-run", action="store_true", help="print what an upload would change on the remote")
    p.add_argument("--upload", action="store_true", help=f"push the staged DIR to {REPO} (needs --stage)")
    p.add_argument("--only-published", action="store_true",
                   help="leave out local exports the hub does not have yet")
    p.add_argument("--remove", nargs="+", default=[], metavar="DIR", help="delete these exports from the hub")
    a = p.parse_args()
    if a.upload and not a.stage:
        p.error("--upload pushes the staged folder: give --stage DIR")
    if a.upload and a.dry_run:
        p.error("--dry-run and --upload exclude each other")
    if not (a.stage or a.dry_run):
        p.error("nothing to do: give --stage DIR, --dry-run or both")
    with open(MODELS_JSON, encoding="utf-8") as f:
        credits = json.load(f)["models"]
    if not a.cli or not os.path.isfile(a.cli):
        p.error("no sabitori-cli: build it (cargo build --workspace) or give --cli EXE")
    remote, reason = remote_index()
    if remote is None:
        if a.stage or a.upload:
            raise SystemExit(f"the hub's index.json is needed to keep its other exports: {reason}")
        print(f"remote index not reachable ({reason}); listing the local index only")
        remote = {"models": []}
    index, manifests = build_index(a.models_dir, credits, a.cli,
                                   {e["dir"] for m in remote["models"] for e in m["exports"]} if a.only_published else None)
    local = {e["dir"] for m in index["models"] for e in m["exports"]}
    if gone := sorted(set(a.remove) & local):
        p.error(f"--remove names exports still in the models dir: {', '.join(gone)}")
    carried = merge_remote(index, manifests, remote, set(a.remove))
    if not index["models"]:
        raise SystemExit(f"no exports in {a.models_dir} or on the hub")
    if a.stage:
        os.makedirs(a.stage, exist_ok=True)
        stage(a.stage, a.models_dir, index, readme(index, manifests, credits), local)
    if a.dry_run:
        dry_run(index, remote, set(carried))
    if a.upload:
        push(a.stage, delete_patterns(index, remote))


if __name__ == "__main__":
    sys.exit(main())
