"""`mamba_ssm` for the golden only: msst_reference.py runs upstream MSST, whose models/bs_mamba2_code/bs_mamba2.py
imports mamba_ssm (CUDA/Triton, not installable here). This package sits next to the golden scripts (on sys.path as
their directory) and serves those imports from the converter's pure-PyTorch stand-in,
tools/vendor/msst/models/bs_mamba2_code/mamba_ssm_ref.py (mamba_ssm's reference math; see its header), loaded by
path because msst_reference.py takes tools/vendor off sys.path. Upstream's demix and model code stay MSST's own."""

import importlib.util
import os
import sys
import types

_REF = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                    "vendor", "msst", "models", "bs_mamba2_code", "mamba_ssm_ref.py")
_spec = importlib.util.spec_from_file_location("mamba_ssm._ref", _REF)
_ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ref)
sys.modules["mamba_ssm._ref"] = _ref

# module path -> names bs_mamba2.py imports from it
_EXPORTS = {
    "modules": [],
    "modules.mamba_simple": ["Mamba"],
    "modules.mamba2": ["Mamba2"],
    "modules.block": ["Block"],
    "modules.mlp": ["GatedMLP"],
    "models": [],
    "models.mixer_seq_simple": ["_init_weights"],
    "ops": [],
    "ops.triton": [],
    "ops.triton.layer_norm": ["RMSNorm"],
    "ops.triton.layernorm_gated": [],
}
for _path, _names in _EXPORTS.items():
    _mod = types.ModuleType(f"{__name__}.{_path}")
    _mod.__path__ = []  # a package, so its children import
    for _n in _names:
        setattr(_mod, _n, getattr(_ref, _n))
    sys.modules[_mod.__name__] = _mod
    _parent, _, _leaf = _mod.__name__.rpartition(".")
    setattr(sys.modules[_parent], _leaf, _mod)
sys.modules[f"{__name__}.ops.triton.layernorm_gated"].RMSNorm = _ref.RMSNormGated
