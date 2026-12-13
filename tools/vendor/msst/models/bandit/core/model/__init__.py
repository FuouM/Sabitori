# Vendored from https://github.com/ZFTurbo/Music-Source-Separation-Training
# models/bandit/core/model/__init__.py @ 9fbe4b6b6908ee521df9bd9a3632bc562093a4f1 (MIT, see tools/vendor/msst/LICENSE). Unmodified.
# models/bandit/core/__init__.py (the training LightningSystem) is not vendored: `models.bandit.core` is a namespace package.
from .bsrnn.wrapper import (
    MultiMaskMultiSourceBandSplitRNNSimple,
)
