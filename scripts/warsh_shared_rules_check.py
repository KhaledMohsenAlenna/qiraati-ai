"""Shared-rule check: the Hafs v1 rules (noon / meem sakin and tanween, ghunna, qalqala, shared mudud, lam, idgham
kinds, wasl ...) must tag a Warsh word exactly as they tag the same Hafs word in the same context.

Words are aligned per sura by skeleton (Tanzil Hafs vs the dabt-mapped KFGQPC Warsh text). A pair is compared when
the word and both its neighbours are spelled identically in the two texts and it is not at an ayah boundary in either
(Madani and Kufan ayah breaks differ, and a stop changes the slots). For those pairs the multiset of core rules tagged
on the word must be equal; rules that Warsh replaces on purpose (ra, Hafs tashil / imala / ibdal / sakt) and every
warsh.* rule are left out.

    python scripts/warsh_shared_rules_check.py [--top 20]

Needs quran_transcript (Tanzil's Hafs text). Read-only."""
import argparse
import difflib
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qiraati.readings.warsh_azraq import text as wt  # noqa: E402
from tajweed_eval.rules import HAFS_SHATIBIYYA, WARSH_AZRAQ  # noqa: E402
from tajweed_eval.rules.extended import tag_all  # noqa: E402
from tajweed_eval.text import build_reference  # noqa: E402

REPLACED = {"tarqeeq", "tafkheem", "tasheel", "imalah", "ibdal", "sakt"}


def _hafs_xml():
    import importlib.util
    spec = importlib.util.find_spec("quran_transcript")
    if spec is None:
        raise SystemExit("quran_transcript is not installed")
    return Path(spec.origin).parent / "quran-script" / "quran-uthmani-without-pause-sajda-hizb-marks.xml"


def _rows(refs_slots):
    """[(word text, rules Counter, at_ayah_edge)] for a sura, from [(ref, slots)]."""
    out = []
    for ref, slots in refs_slots:
        per = [Counter() for _ in ref.words]
        for s in slots:
            v = s.rule.value
            if v in REPLACED or v.startswith("warsh."):
                continue
            per[s.word][v] += 1
        n = len(ref.words)
        out += [(ref.words[k], per[k], k in (0, n - 1)) for k in range(n)]
    return out


def hafs_rows():
    by = {}
    for s in ET.parse(_hafs_xml()).getroot().iter("sura"):
        sura = int(s.get("index"))
        items = []
        for a in s.iter("aya"):
            ref = build_reference(sura, int(a.get("index")), uthmani=a.get("text"), phonetize=False)
            items.append((ref, tag_all(ref, profile=HAFS_SHATIBIYYA)))
        by[sura] = _rows(items)
    return by


def warsh_rows():
    by: dict[int, list] = {}
    for s, a in wt.ayat():
        ref = wt.build_warsh_drill_reference(s, a)
        by.setdefault(s, []).append((ref, tag_all(ref, profile=WARSH_AZRAQ)))
    return {s: _rows(v) for s, v in by.items()}


def run(top: int = 20):
    import importlib.util
    spec = importlib.util.spec_from_file_location("cc", Path(__file__).resolve().parent / "warsh_dabt_crosscheck.py")
    cc = importlib.util.module_from_spec(spec); spec.loader.exec_module(cc)
    hafs, warsh = hafs_rows(), warsh_rows()
    clean = cc.clean
    compared = same = 0
    diffs, examples = Counter(), {}
    for s in sorted(hafs):
        H, W = hafs[s], warsh[s]
        hw = [clean(x[0]) for x in H]
        ww = [clean(x[0]) for x in W]
        sm = difflib.SequenceMatcher(None, [cc.skeleton(x) for x in hw], [cc.skeleton(x) for x in ww], autojunk=False)
        for i, j, n in sm.get_matching_blocks():
            for d in range(1, n - 1):                              # both neighbours inside the same matched run
                a, b = i + d, j + d
                if any(hw[a + e] != ww[b + e] for e in (-1, 0, 1)) or H[a][2] or W[b][2]:
                    continue
                compared += 1
                if H[a][1] == W[b][1]:
                    same += 1
                    continue
                key = (" ".join(f"-{k}" for k in sorted((H[a][1] - W[b][1]).elements()))
                       + " " + " ".join(f"+{k}" for k in sorted((W[b][1] - H[a][1]).elements()))).strip()
                diffs[key] += 1
                examples.setdefault(key, f"{s}: {hw[a - 1]} [{hw[a]}] {hw[a + 1]}")
    return compared, same, diffs, examples


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    compared, same, diffs, examples = run(a.top)
    print(f"identical-context words compared: {compared}; same core rules: {same} ({same / compared:.2%})")
    for k, n in diffs.most_common(a.top):
        print(f"{n:6}  {k:50} e.g. {examples[k]}")
