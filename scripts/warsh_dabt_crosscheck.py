"""Diagnostic for the Warsh dabt mapping (qiraati/readings/warsh_azraq/dabt.py): align every sura's Warsh words with
Tanzil's Hafs words by skeleton, then measure how often a word that has the same skeleton in both is also spelled the
same, before and after the mapping. Words that differ because the two readings differ (naql, ibdal, silah, ...) stay
different by design; a systematic mismatch pattern points at a gap in the mapping.

    python scripts/warsh_dabt_crosscheck.py [--top 25] [--json out.json]

Needs quran_transcript (for Tanzil's Uthmani XML). Read-only; writes nothing unless --json is given."""
import argparse
import difflib
import importlib.util
import json
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qiraati.readings.warsh_azraq import dabt, text as wt  # noqa: E402

PAUSE = {chr(c) for c in range(0x06D6, 0x06DD)} | {"۞", "۩", "ـ"}
SKEL = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي", "ى": "ي", "ے": "ي", "ء": None})


def skeleton(w: str) -> str:
    return "".join(c for c in w if unicodedata.category(c) not in ("Mn", "Lm")).translate(SKEL)


def clean(w: str) -> str:
    return "".join(c for c in w if c not in PAUSE)


def hafs_suras() -> dict[int, list[str]]:
    spec = importlib.util.find_spec("quran_transcript")
    if spec is None:
        raise SystemExit("quran_transcript is not installed (needed for Tanzil's Hafs text)")
    xml = Path(spec.origin).parent / "quran-script" / "quran-uthmani-without-pause-sajda-hizb-marks.xml"
    out = {}
    for s in ET.parse(xml).getroot().iter("sura"):
        words = []
        for a in s.iter("aya"):
            words += [clean(w) for w in a.get("text").split() if clean(w)]
        out[int(s.get("index"))] = words
    return out


def warsh_suras(convert: bool) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    for s, a in wt.ayat():
        t = wt.aya_text(s, a)
        t = dabt.normalise(t).text if convert else t
        out.setdefault(s, []).extend(clean(w) for w in t.split() if clean(w))
    return out


def compare(hafs, warsh):
    same = pairs = 0
    patterns, examples = Counter(), {}
    for s in sorted(hafs):
        h, w = hafs[s], warsh.get(s, [])
        sm = difflib.SequenceMatcher(None, [skeleton(x) for x in h], [skeleton(x) for x in w], autojunk=False)
        for a, b, n in sm.get_matching_blocks():
            for k in range(n):
                hw, ww = h[a + k], w[b + k]
                pairs += 1
                if hw == ww:
                    same += 1
                    continue
                hm, wm = Counter(hw), Counter(ww)
                sig = ("-" + "".join(sorted((hm - wm).elements())), "+" + "".join(sorted((wm - hm).elements())))
                key = " ".join(f"{p[0]}[{' '.join(f'U+{ord(c):04X}' for c in p[1:])}]" for p in sig)
                patterns[key] += 1
                examples.setdefault(key, f"{s}: hafs {hw}  warsh {ww}")
    return same, pairs, patterns, examples


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=25); ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    hafs = hafs_suras()
    report = {}
    for label, convert in (("raw", False), ("mapped", True)):
        same, pairs, patterns, examples = compare(hafs, warsh_suras(convert))
        report[label] = {"aligned_word_pairs": pairs, "identical": same, "rate": round(same / pairs, 4),
                         "top_mismatches": [[k, n, examples[k]] for k, n in patterns.most_common(a.top)]}
        print(f"{label:7} identical {same}/{pairs} = {same / pairs:.1%}")
    print("\ncoverage:", dict(sorted(dabt.coverage(wt.aya_text(s, x) for s, x in wt.ayat()).items())))
    print("\ntop remaining mismatch patterns (mapped):  -removed-from-hafs  +added-in-warsh")
    for k, n, ex in report["mapped"]["top_mismatches"]:
        print(f"{n:6}  {k:44} e.g. {ex}")
    if a.json:
        Path(a.json).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
