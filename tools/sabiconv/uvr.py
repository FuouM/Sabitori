"""The UVR install and UVR's model hash, shared by every family's model resolution."""

import hashlib
import json
import os


def uvr_dir(arg=None):
    d = arg or os.environ.get("SABITORI_UVR_DIR")
    if not d:
        raise SystemExit("UVR install not given: pass --uvr-dir or set SABITORI_UVR_DIR")
    return d


# gui_data/constants.py
STEM_PAIR_MAPPER = {"Vocals": "Instrumental", "Instrumental": "Vocals", "Lead Vocals": "Backing Vocals",
                    "Backing Vocals": "Lead Vocals", "Primary Stem": "Secondary Stem"}


def secondary_stem(stem):
    """gui_data/constants.py `secondary_stem`."""
    stem = stem if stem else "No "
    if stem in STEM_PAIR_MAPPER:
        return STEM_PAIR_MAPPER[stem]
    return stem.replace("No ", "") if "No " in stem else f"No {stem}"


def model_hash(path):
    """UVR.py get_model_hash: md5 of the file's last 10000*1024 bytes (whole file if smaller)."""
    with open(path, "rb") as f:
        try:
            f.seek(-10000 * 1024, 2)
        except OSError:
            f.seek(0)
        return hashlib.md5(f.read()).hexdigest()


def model_data(family_dir, h, mapper=True):
    """UVR.py get_model_data: the model-data entry of hash `h` under `<family_dir>/model_data`, copied verbatim into
    every manifest as `uvrData`. The user's own `<hash>.json` takes precedence; with `mapper`, the first
    `model_data.json` key containing the hash is next (Apollo has no `model_data.json`). None when UVR has no entry."""
    data_dir = os.path.join(family_dir, "model_data")
    own = os.path.join(data_dir, f"{h}.json")
    if os.path.isfile(own):
        with open(own, encoding="utf-8") as f:
            return json.load(f)
    if not mapper:
        return None
    with open(os.path.join(data_dir, "model_data.json"), encoding="utf-8") as f:
        entries = json.load(f)
    return next((settings for key, settings in entries.items() if h in key), None)
