"""Check the slot-driven phonetizer (qiraati/readings/warsh_azraq/phonetizer.py) against quran_transcript on HAFS:
fed Hafs slots, `phonemes()` must reproduce quran_transcript's Hafs phonemes. Agreement is measured per word (each
word's phonemes through both mappings) and per whole ayah, over the first N suras' ayat read whole.

    python scripts/warsh_phonetizer_check.py [--suras 114] [--top 25]

This validates the conventions the Warsh phonetizer shares with Hafs (madd tokens, doubling, ghunna, qalqala, wasl,
stops); the Warsh transformations themselves are covered by tajweed_eval/eval/test_warsh_phonetizer.py."""
import argparse
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qiraati.readings.warsh_azraq.phonetizer import phonemes  # noqa: E402
from tajweed_eval.rules import HAFS_SHATIBIYYA  # noqa: E402
from tajweed_eval.rules.extended import tag_all  # noqa: E402
from tajweed_eval.text import build_reference  # noqa: E402


def _words(ref, layer_text, offset, ph, maps):
    """[(word, phonemes)] for a chunk, from per-character mappings."""
    out, pos = [], 0
    for w in layer_text.split(" "):
        seg = [m for m in maps[pos:pos + len(w)] if not m[2]]
        out.append((w, "".join(ph[a:b] for a, b, _ in seg)))
        pos += len(w) + 1
    return out


def run(n_suras: int = 114):
    import importlib.util
    spec = importlib.util.find_spec("quran_transcript")
    if spec is None:
        raise SystemExit("quran_transcript is not installed")
    xml = Path(spec.origin).parent / "quran-script" / "quran-uthmani-without-pause-sajda-hizb-marks.xml"
    words = same_w = ayat = same_a = 0
    diffs, ex = Counter(), {}
    for s in ET.parse(xml).getroot().iter("sura"):
        sura = int(s.get("index"))
        if sura > n_suras:
            break
        for a in s.iter("aya"):
            ref = build_reference(sura, int(a.get("index")), uthmani=a.get("text"))
            for v, L in zip(ref.pause_variants, ref.phonetic):
                slots = tag_all(ref, v.first_word, v.last_word, v.stop, HAFS_SHATIBIYYA)
                ph, maps = phonemes(ref, v.first_word, v.last_word, v.stop, v.ibtida_prefix, slots)
                ayat += 1
                same_a += ph == L.phonemes
                mine = _words(ref, L.text, 0, ph, maps)
                theirs = _words(ref, L.text, 0, L.phonemes, list(L.mappings))
                for (w, x), (_, y) in zip(mine, theirs):
                    words += 1
                    if x == y:
                        same_w += 1
                    else:
                        key = f"{y} | {x}"
                        diffs[key] += 1
                        ex.setdefault(key, f"{sura}:{a.get('index')} {w}")
    return words, same_w, ayat, same_a, diffs, ex


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--suras", type=int, default=114); ap.add_argument("--top", type=int, default=25)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    words, same_w, ayat, same_a, diffs, ex = run(a.suras)
    print(f"words: {same_w}/{words} = {same_w / words:.2%}   ayat identical: {same_a}/{ayat} = {same_a / ayat:.2%}")
    print("top differences:  quran_transcript | ours")
    for k, n in diffs.most_common(a.top):
        print(f"{n:6}  {ex[k]:28}  {k}")
