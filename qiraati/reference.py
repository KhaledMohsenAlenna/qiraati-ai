"""Expert reciter reference audio: real recordings, sliced per word for replay. Never synthesised speech.

Source: EveryAyah (https://everyayah.com/data/<folder>/SSSAAA.mp3), one MP3 per ayah named on the Hafs (Kufan)
grid. Public reciter audio is used for internal research and replay only (``internal_research_only``): it is cached
locally, never redistributed in the image or the repo.

Readings and their reciters:
  * Hafs (Shatibiyya): Mahmoud Khalil al-Husary (murattal), the canonical teaching recitation.
  * Warsh (al-Azraq): Ibrahim al-Dosary, then Yassin al-Jazaery. EveryAyah's Warsh files sit on the Hafs grid, so a
    Warsh (Madani) ayah is replayable only when exactly one Hafs-grid file holds exactly that ayah
    (``warsh_hafs_ayah_map.json``); otherwise (e.g. Warsh 55:63, split or merged ayat) there is no clip, with a notice.
  * Shu'bah: no per-ayah Shu'bah recordings are published with a clear licence. Hafs (al-Husary) is offered as a
    fallback, with a notice, and ONLY for words Hafs pronounces exactly as Shu'bah does (per-word phoneme strings
    compared); words that differ (e.g. عَلَيْهِ in 48:10) get no clip rather than the wrong reading.

Word times come from aligning the reference recording with the same engine the learner is assessed with; they are
cached beside the audio (atomic writes)."""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("qiraati.reference")

BASE_URL = os.environ.get("QIRAATI_REFERENCE_BASE", "https://everyayah.com/data")
USER_AGENT = "qiraati/1.1 (reference-audio)"
MAX_BYTES = 25 * 1024 * 1024
TIMEOUT_S = 25


@dataclass(frozen=True)
class Reciter:
    key: str
    folder: str
    name_en: str
    name_ar: str
    reading: str            # the reading this reciter recites


RECITERS: dict[str, tuple[Reciter, ...]] = {
    "hafs_shatibiyya": (Reciter("husary", "Husary_64kbps", "Mahmoud Khalil al-Husary", "محمود خليل الحصري",
                                "hafs_shatibiyya"),),
    "warsh_azraq": (Reciter("dosary_warsh", "warsh/warsh_ibrahim_aldosary_128kbps", "Ibrahim al-Dosary (Warsh)",
                            "إبراهيم الدوسري (ورش)", "warsh_azraq"),
                    Reciter("yassin_warsh", "warsh/warsh_yassin_al_jazaery_64kbps", "Yassin al-Jazaery (Warsh)",
                            "ياسين الجزائري (ورش)", "warsh_azraq")),
    "shuba_shatibiyya": (),
}
# extra Hafs reciters for the evaluation manifest (speaker variety); replay uses RECITERS only
EVAL_HAFS = (Reciter("alafasy", "Alafasy_64kbps", "Mishary Alafasy", "مشاري العفاسي", "hafs_shatibiyya"),
             Reciter("minshawy", "Minshawy_Murattal_128kbps", "Mohamed Siddiq al-Minshawy", "محمد صديق المنشاوي",
                     "hafs_shatibiyya"))
FALLBACK = {"shuba_shatibiyya": "hafs_shatibiyya"}


def enabled() -> bool:
    return os.environ.get("QIRAATI_REFERENCE_AUDIO", "on").lower() not in ("0", "off", "false", "no")


def cache_root() -> Path:
    return Path(os.environ.get("QIRAATI_CACHE", "qiraati_cache")) / "reference"


def file_key(reading: str, sura: int, aya: int) -> tuple[int, int] | None:
    """The Hafs-grid (sura, aya) of the EveryAyah file holding exactly this ayah of `reading`, else None."""
    from . import engine as E
    if reading != E.WARSH:
        return int(sura), int(aya)
    h = E.hafs_for_warsh(sura, aya)
    if len(h) == 1 and E.warsh_for_hafs(*h[0]) == (int(sura), int(aya)):
        return h[0]
    return None


def url_for(rec: Reciter, s: int, a: int) -> str:
    return f"{BASE_URL}/{rec.folder}/{int(s):03d}{int(a):03d}.mp3"


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


_fetch_lock = threading.Lock()


def fetch(rec: Reciter, s: int, a: int, root: Path | None = None) -> Path:
    """The cached MP3 path, downloading it once. Raises OSError on a network or HTTP failure."""
    p = (root or cache_root()) / rec.key / f"{int(s):03d}{int(a):03d}.mp3"
    if p.exists() and p.stat().st_size > 0:
        return p
    if not enabled():
        raise OSError("reference audio download is disabled (QIRAATI_REFERENCE_AUDIO=off)")
    with _fetch_lock:
        if p.exists() and p.stat().st_size > 0:
            return p
        req = urllib.request.Request(url_for(rec, s, a), headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                data = r.read(MAX_BYTES + 1)
        except (urllib.error.URLError, TimeoutError) as e:
            raise OSError(f"could not download {rec.key} {s}:{a}: {e}") from e
        if len(data) > MAX_BYTES or len(data) < 1000:
            raise OSError(f"unexpected reference size for {rec.key} {s}:{a}: {len(data)} bytes")
        _atomic_bytes(p, data)
    return p


def word_match(reading: str, other: str, sura: int, aya: int) -> list[bool] | None:
    """Per word of `reading`'s ayah: is it pronounced exactly as in `other`? None when the word lists differ."""
    from . import engine as E
    try:
        refs = [E.benchmark(r, sura, aya).reference(()) for r in (reading, other)]
    except Exception as e:                                       # a reading that cannot be built: no fallback
        log.warning("word_match %s/%s %s:%s: %s", reading, other, sura, aya, e)
        return None
    if len(refs[0].words) != len(refs[1].words):
        return None
    out = []
    for w in range(len(refs[0].words)):
        ph = []
        for ref in refs:
            lay = next((l for l in ref.phonetic if l.first_word <= w <= l.last_word), None)
            span = ref.phoneme_span(ref.word_spans[w]) if lay is not None else None
            ph.append(lay.phonemes[span[0]:span[1]] if span else None)
        out.append(ph[0] is not None and ph[0] == ph[1])
    return out


def plan(reading: str, sura: int, aya: int) -> dict:
    """What can be replayed for this ayah, without downloading anything."""
    from . import engine as E
    reading = E.canonical(reading)
    out = {"reading": reading, "sura": int(sura), "aya": int(aya), "available": False, "matched_reading": False,
           "reciter": None, "source_reading": None, "file_key": None, "words_allowed": None,
           "notice_en": "", "notice_ar": "", "license_status": "internal_research_only"}
    if not enabled():
        out.update(notice_en="Reciter audio is turned off on this server.",
                   notice_ar="صوت القارئ معطَّل على هذا الخادم.")
        return out
    src = reading
    recs = RECITERS.get(reading, ())
    if not recs and reading in FALLBACK:
        src = FALLBACK[reading]
        recs = RECITERS[src]
    if not recs:
        out.update(notice_en="No reciter recording is available for this reading.",
                   notice_ar="لا يتوفر تسجيل قارئ لهذه الرواية.")
        return out
    k = file_key(src, sura, aya)
    if k is None:
        out.update(notice_en="No single reciter file holds exactly this Warsh ayah (the Madani and Kufan counts split "
                             "or merge it here), so there is no clip to replay.",
                   notice_ar="لا يوجد ملف قارئ يطابق هذه الآية بعدّ المدني الأول (تنقسم أو تندمج هنا مع العدّ الكوفي)، "
                             "فلا يتوفر مقطع للاستماع.")
        return out
    out.update(available=True, reciter={"key": recs[0].key, "name_en": recs[0].name_en, "name_ar": recs[0].name_ar,
                                        "url": url_for(recs[0], *k)},
               source_reading=src, file_key=f"{k[0]}:{k[1]}", matched_reading=src == reading)
    if src != reading:
        allowed = word_match(reading, src, sura, aya)
        out["words_allowed"] = allowed
        if allowed is None:
            out.update(available=False,
                       notice_en=f"No {reading} reciter audio is available, and {src} words do not line up with this "
                                 "ayah, so no clip is offered.",
                       notice_ar="لا يتوفر تسجيل لهذه الرواية، ولا تتطابق كلمات رواية حفص مع هذه الآية.")
        else:
            n_diff = allowed.count(False)
            out["notice_en"] = (f"No Shu'bah reciter recording is available: playing Hafs (al-Husary) as a fallback. "
                                + (f"{n_diff} word(s) are read differently in Hafs and have no clip." if n_diff
                                   else "Hafs and Shu'bah read every word of this ayah the same way."))
            out["notice_ar"] = ("لا يتوفر تسجيل قارئ برواية شعبة: يُستعمل صوت الحصري (حفص) بديلاً. "
                                + (f"{n_diff} كلمة تُقرأ بخلاف حفص ولا مقطع لها." if n_diff
                                   else "تتفق الروايتان في جميع كلمات هذه الآية."))
    return out


class ReferenceAligner:
    """Downloads a reciter clip and aligns it word by word with the engine; results cached as JSON."""

    def __init__(self, engine, root: Path | None = None):
        self.engine = engine
        self.root = root
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, key: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(key, threading.Lock())

    def audio_path(self, reading: str, sura: int, aya: int) -> Path:
        p = plan(reading, sura, aya)
        if not p["available"]:
            raise LookupError(p["notice_en"])
        src = p["source_reading"]
        rec = next(r for r in RECITERS[src] if r.key == p["reciter"]["key"])
        s, a = (int(x) for x in p["file_key"].split(":"))
        return fetch(rec, s, a, self.root)

    def prepare(self, reading: str, sura: int, aya: int) -> dict:
        """plan() plus the cached clip's per-word times (aligning it on first use)."""
        from tajweed_eval.runner.stage2 import load_wave
        p = plan(reading, sura, aya)
        if not p["available"]:
            return {**p, "words": []}
        src = p["source_reading"]
        mp3 = self.audio_path(reading, sura, aya)
        # the clip is aligned as its own reading; for Warsh, file_key is Hafs-numbered but the clip is that Warsh ayah
        cache = mp3.with_suffix(f".{src}.{int(sura)}_{int(aya)}.words.json")
        with self._lock(str(cache)):
            if cache.exists():
                words = json.loads(cache.read_text(encoding="utf-8"))
            else:
                wave = load_wave({"bytes": None, "path": str(mp3)})
                res = self.engine.assess(wave, sura, aya, src, policy="practice")
                words = [{"index": w["index"], "text": w["text"], "t_start": w.get("t_start"),
                          "t_end": w.get("t_end")} for w in res.get("words", [])]
                _atomic_bytes(cache, json.dumps(words, ensure_ascii=False).encode("utf-8"))
        allowed = p.get("words_allowed")
        if allowed is not None:
            for w in words:
                i = w["index"]
                if not (0 <= i < len(allowed) and allowed[i]):
                    w["t_start"] = w["t_end"] = None
                    w["blocked"] = "reading_differs"
        return {**p, "words": words, "audio": f"/api/reference/audio?reading={reading}&sura={sura}&aya={aya}"}


__all__ = ["EVAL_HAFS", "FALLBACK", "RECITERS", "Reciter", "ReferenceAligner", "enabled", "fetch", "file_key", "plan",
           "url_for", "word_match"]
