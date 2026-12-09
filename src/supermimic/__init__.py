"""Streamlined SuperMimic/PartyMimic whole-body humanoid motion tracking on ThirdParty/mjlab.

Joint-only reference interface, unconditional reference-action skip connection,
semi-implicit structured world model, Muon optimization, and value-gradient consistency.
"""

from __future__ import annotations

import os
import sys

# Prioritize the repository root (for assets/) and bundled ThirdParty/mjlab before any other install.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MJLAB_SRC = os.path.join(_REPO_ROOT, "ThirdParty", "mjlab", "src")
for _p in (_REPO_ROOT, _MJLAB_SRC):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from .runner import SuperMimicRunner, TrainCfg, build_policy_from_ckpt  # noqa: E402

__all__ = ["SuperMimicRunner", "TrainCfg", "build_policy_from_ckpt"]
