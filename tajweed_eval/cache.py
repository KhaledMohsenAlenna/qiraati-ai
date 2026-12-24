"""Cache keys: audio_hash + model_version + rules_version. Any change to text/ or rules/ code changes rules_version."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

_PKG = Path(__file__).parent


@lru_cache(maxsize=1)
def rules_version() -> str:
    """Hash of the text/ and rules/ sources. Line endings are normalised first: a Windows checkout (core.autocrlf)
    stores the same code with CRLF, and hashing raw bytes made every judge fitted on Colab / Linux look "calibrated
    under other rules" on Windows (and vice versa), with a false "recalibrate" note on every assessment. Files are
    ordered as Linux orders PosixPath objects (part by part, case-sensitive): Windows sorts paths case-insensitively,
    and the frozen judges were fitted on Linux."""
    h = hashlib.sha256()
    files = sorted(((p.relative_to(_PKG).parts, p) for sub in ("text", "rules") for p in (_PKG / sub).rglob("*")
                    if p.is_file() and p.suffix in {".py", ".json"} and "__pycache__" not in p.parts))
    for parts, p in files:
        h.update("/".join(parts).encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def audio_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def cache_key(audio_h: str, model_version: str, rules_v: str | None = None) -> str:
    return f"{audio_h}:{model_version}:{rules_v or rules_version()}"


def reading_cache_key(audio_h: str, riwayah: str, backend_id: str, rules_v: str | None = None) -> str:
    """Cache key for a non-Hafs reading: (audio, riwayah, backend, rules). The Hafs key above is unchanged; a reading
    key can never equal it (it names the riwayah), so a Warsh run never reuses posteriors computed for Hafs."""
    if str(riwayah).lower() == "hafs":
        raise ValueError("Hafs uses cache_key(); reading_cache_key is for the other riwayat")
    return f"{audio_h}:{riwayah}:{backend_id}:{rules_v or rules_version()}"
