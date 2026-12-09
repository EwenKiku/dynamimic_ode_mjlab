"""DynaMimic whole-body humanoid motion tracking on ThirdParty/mjlab.

Physics-informed differentiable world model (contact wrench prediction + analytical
Lagrangian forward dynamics), ODE action-dynamics policy head, value-gradient consistency,
and full CUDA-graph acceleration.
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

from .runner import DynaMimicRunner, TrainCfg, build_policy_from_ckpt  # noqa: E402

__all__ = ["DynaMimicRunner", "TrainCfg", "build_policy_from_ckpt"]
