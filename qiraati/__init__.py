"""Qiraati (قراءاتي): the branded, multi-riwayah surface for :mod:`tajweed_eval`.

Qiraati keeps the shared acoustic backbone and exposes it under a product name while
:mod:`tajweed_eval` remains the implementation package.  Existing ``tajweed_eval`` imports keep
working unchanged; this package adds:

* the same top-level entry points (``assess``, ``assess_v1``, ``__version__``);
* lazy aliases for the public service/judge/profile objects;
* ``qiraati.<submodule>`` aliases for the implementation subpackages;
* a CLI (``qiraati``) for version/riwayah discovery and the Warsh calibration path.

The CLI entry point is :func:`qiraati.cli.main`; ``python -m qiraati`` runs the same command.
"""
from __future__ import annotations

import importlib
import sys

from tajweed_eval import __version__, assess, assess_v1

PRODUCT = "Qiraati"
PRODUCT_AR = "قراءاتي"

# Subpackages are aliased to the implementation modules, so both import styles resolve to the
# same objects (and the same module state): ``import qiraati.rules`` is ``tajweed_eval.rules``.
_SUBMODULES = (
    "acoustic", "api", "api_schema", "api_v1", "assessment", "cache", "eval", "features",
    "gates", "judge", "pins", "rules", "runner", "service", "text",
)
_ALIASED: list[str] = []
for _name in _SUBMODULES:
    try:
        _module = importlib.import_module(f"tajweed_eval.{_name}")
    except ImportError:                                  # optional dependency for that subpackage
        continue
    sys.modules[f"{__name__}.{_name}"] = _module
    globals()[_name] = _module
    _ALIASED.append(_name)

# Heavy public objects are resolved on first attribute access, keeping ``import qiraati`` light.
_LAZY = {
    "MODES": ("tajweed_eval.judge", "MODES"),
    "Judge": ("tajweed_eval.judge", "Judge"),
    "JudgeConfig": ("tajweed_eval.judge", "JudgeConfig"),
    "SCHEMA_VERSION": ("tajweed_eval.service", "SCHEMA_VERSION"),
    "Service": ("tajweed_eval.service", "Service"),
    "HAFS_SHATIBIYYA": ("tajweed_eval.rules", "HAFS_SHATIBIYYA"),
    "HAFS_TAYYIBA": ("tajweed_eval.rules", "HAFS_TAYYIBA"),
    "HAFS_TAYYIBA_QASR": ("tajweed_eval.rules", "HAFS_TAYYIBA_QASR"),
    "WARSH_AZRAQ": ("tajweed_eval.rules", "WARSH_AZRAQ"),
    "PROFILES": ("tajweed_eval.rules", "PROFILES"),
    "Profile": ("tajweed_eval.rules", "Profile"),
}


def __getattr__(name: str):
    """Resolve a public object from :mod:`tajweed_eval` on first use."""
    if name in _LAZY:
        module_name, attribute = _LAZY[name]
        value = getattr(importlib.import_module(module_name), attribute)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["PRODUCT", "PRODUCT_AR", "__version__", "assess", "assess_v1", *_ALIASED, *_LAZY]
