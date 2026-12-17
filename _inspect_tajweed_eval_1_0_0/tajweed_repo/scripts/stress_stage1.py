"""Stage 1 stress test over the whole Mushaf (6,236 ayat).

Text-only mode (no phonetizer, runs anywhere): tags every ayah read to its end, plus `--stops` random mid-ayah stops
per ayah, and reports tagger crashes, rule counts, overlap clusters (which rules share a sound, how often, examples)
and slots with no allowed values.

Phonetized mode (`--phonetize`, needs quran-transcript; run on Colab): additionally, per chunk, the mapping guard's
outcome (none / lengths / offsets / inconsistent) and every slot whose own sound is not inside its mapped span,
categorised by (rule, what the span holds), with examples.

    python scripts/stress_stage1.py --out stress_out                       # text from quran-transcript
    python scripts/stress_stage1.py --xml quran-uthmani.xml --out stress_out   # text from a Tanzil-style XML
    python scripts/stress_stage1.py --phonetize --limit 500 --out stress_out
"""
import argparse
import collections
import logging
import random
import re
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from tajweed_eval.rules import group_overlaps, tag  # noqa: E402
from tajweed_eval.text import build_reference  # noqa: E402


def ayat_from_xml(path):
    s = Path(path).read_text(encoding="utf-8")
    for sm in re.finditer(r'<sura index="(\d+)"[^>]*>(.*?)</sura>', s, re.S):
        for am in re.finditer(r'<aya index="(\d+)" text="([^"]+)"', sm.group(2)):
            yield int(sm.group(1)), int(am.group(1)), am.group(2)


def ayat_from_quran_transcript():
    from quran_transcript import Aya  # type: ignore
    for a in Aya(1, 1).get_ayat_after(num_ayat=6236):
        f = a.get()
        yield f.sura_idx, f.aya_idx, f.uthmani


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml"); ap.add_argument("--out", default="stress_out"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stops", type=int, default=1, help="random mid-ayah stops per ayah")
    ap.add_argument("--phonetize", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.getLogger("tajweed_eval.mapping").setLevel(logging.CRITICAL)
    rng = random.Random(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    src = ayat_from_xml(a.xml) if a.xml else ayat_from_quran_transcript()
    rule_n = collections.Counter(); clusters = collections.Counter(); cluster_ex = {}
    crashes, empties, maps, mism = [], [], [], []
    n = 0
    for sura, aya, text in src:
        n += 1
        if a.limit and n > a.limit:
            break
        try:
            ref0 = build_reference(sura, aya, uthmani=text, phonetize=False)
            nw = len(ref0.words)
            variants = [()] + [(p,) for p in rng.sample(range(nw - 1), min(a.stops, max(0, nw - 1)))]
            for pause in variants:
                ref = build_reference(sura, aya, uthmani=text, pause_after=pause, phonetize=a.phonetize)
                for v in ref.pause_variants:
                    slots = tag(ref, v.first_word, v.last_word, v.stop)
                    for s in slots:
                        rule_n[s.rule.value] += 1
                        if not s.allowed:
                            empties.append({"sura": sura, "aya": aya, "rule": s.rule.value, "word": ref.words[s.word]})
                    for g in group_overlaps(ref, slots):
                        if g.overlapping:
                            key = " + ".join(sorted(r.value for r in g.rules))
                            clusters[key] += 1
                            cluster_ex.setdefault(key, f"{sura}:{aya} {ref.words[g.slots[0].word]}")
                if a.phonetize:
                    from tajweed_eval.runner.stage1 import span_report
                    for l in ref.phonetic:
                        r = l.mapping_report
                        maps.append({"sura": sura, "aya": aya, "pause": pause, "chunk": f"{l.first_word}-{l.last_word}",
                                     "method": getattr(r, "method", ""), "consistent": getattr(r, "consistent", True),
                                     "before": getattr(r, "mismatches_before", 0), "after": getattr(r, "mismatches_after", 0)})
                        rep = span_report(ref, l.first_word, l.last_word,
                                          next(v.stop for v in ref.pause_variants if v.first_word == l.first_word))
                        for row in rep[rep.status != "ok"].to_dict("records"):
                            mism.append({"sura": sura, "aya": aya, "pause": pause, "rule": row["rule"],
                                         "word": row["word_text"], "span": row["phonemes"],
                                         "word_phonemes": row["word_phonemes"], "status": row["status"]})
        except Exception as e:  # noqa: BLE001  every failure is a finding
            crashes.append({"sura": sura, "aya": aya, "error": f"{type(e).__name__}: {e}",
                            "where": traceback.format_exc(limit=-2).strip().splitlines()[-3]})
    pd.DataFrame(sorted(rule_n.items(), key=lambda x: -x[1]), columns=["rule", "slots"]).to_csv(out / "rules.csv", index=False)
    cl = pd.DataFrame([{"cluster": k, "count": c, "example": cluster_ex[k]} for k, c in clusters.most_common()])
    cl.to_csv(out / "overlap_clusters.csv", index=False)
    pd.DataFrame(crashes).to_csv(out / "crashes.csv", index=False)
    pd.DataFrame(empties).to_csv(out / "empty_allowed.csv", index=False)
    print(f"ayat {n - (1 if a.limit and n > a.limit else 0)} | slots {sum(rule_n.values())} | crashes {len(crashes)} "
          f"| empty allowed {len(empties)} | overlap cluster types {len(clusters)}")
    print(cl.head(15).to_string(index=False))
    if crashes:
        print(pd.DataFrame(crashes).groupby("error").size().sort_values(ascending=False).head(10).to_string())
    if a.phonetize:
        md = pd.DataFrame(maps); md.to_csv(out / "mapping.csv", index=False)
        mm = pd.DataFrame(mism); mm.to_csv(out / "mismatches.csv", index=False)
        print(f"chunks {len(md)} | repaired {int((md.method != 'none').sum())} | inconsistent "
              f"{int((~md.consistent.astype(bool)).sum())} | slot mismatches {len(mm)}")
        if len(mm):
            cat = mm.groupby(["rule", "status"]).agg(n=("aya", "size"), example=("word", "first"),
                                                       span=("span", "first")).sort_values("n", ascending=False)
            cat.to_csv(out / "mismatch_categories.csv")
            print(cat.head(25).to_string())


if __name__ == "__main__":
    main()
