"""Exact versions of the libraries whose output the rules, the mapping repair and the golden tests were built on.

quran-transcript's phonetizer output (phonemes and character mappings) is what Stage 1 is checked against; a new
release can change either silently. Stage 1 therefore refuses another version unless TAJWEED_ALLOW_UNPINNED=1, in
which case it logs a warning and the run is marked unpinned. The notebook installs exactly these versions."""
from __future__ import annotations

import logging
import os
from importlib import metadata

PINS = {"quran-transcript": "0.7.2", "quran-muaalem": "0.4.1"}
ALLOW_ENV = "TAJWEED_ALLOW_UNPINNED"


class UnpinnedLibrary(RuntimeError):
    pass


def installed(names=PINS) -> dict:
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def pin_report() -> list[dict]:
    have = installed()
    return [{"package": n, "pinned": v, "installed": have[n],
             "status": "missing" if have[n] is None else "ok" if have[n] == v else "MISMATCH"}
            for n, v in PINS.items()]


def require(package: str) -> None:
    """Raise UnpinnedLibrary when `package` is installed at another version than PINS (missing is the caller's
    ImportError to raise). TAJWEED_ALLOW_UNPINNED=1 downgrades the error to a warning."""
    have = installed([package])[package]
    if have is None or have == PINS[package]:
        return
    msg = (f"{package} {have} is installed but tajweed_eval {PINS[package]!r} is pinned: phonemes and mappings may "
           f"differ from what the rules were checked against. Install {package}=={PINS[package]}, or set "
           f"{ALLOW_ENV}=1 to run anyway (unvalidated).")
    if os.environ.get(ALLOW_ENV) == "1":
        logging.getLogger("tajweed_eval.pins").warning(msg)
        return
    raise UnpinnedLibrary(msg)


def requirements() -> list[str]:
    """pip requirement strings, for the install cell."""
    return [f"{n}=={v}" for n, v in PINS.items()]
