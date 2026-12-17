"""Scan quran-transcript's character->phoneme mappings over the whole Quran (each ayah read without stops, ending
with a stop) and report every ayah where check_mappings found drift, could not explain it, or where a slot's span
misses its own sound. Run on Colab before trusting a new quran-transcript version.

    python scripts/scan_mappings.py [--limit 500] [--out mapping_scan.csv]
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from tajweed_eval.runner.stage1 import span_report  # noqa: E402
from tajweed_eval.text import build_reference  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--out", default="mapping_scan.csv")
    a = ap.parse_args()
    logging.getLogger("tajweed_eval.mapping").setLevel(logging.CRITICAL)
    from quran_transcript import Aya  # type: ignore
    rows, n = [], 0
    aya = Aya(1, 1)
    for item in aya.get_ayat_after(num_ayat=6236):        # all 6236 ayat in order, via Aya.step
        s, k = item.get().sura_idx, item.get().aya_idx
        n += 1
        if a.limit and n > a.limit:
            break
        try:
            ref = build_reference(s, k, phonetize=True)
            layer = ref.phonetic[0]; rep = layer.mapping_report
            spans = span_report(ref, 0, len(ref.words) - 1)
            rows.append({"sura": s, "aya": k, "repaired": rep.repaired, "consistent": rep.consistent,
                         "offsets": rep.offsets, "mismatch_before": rep.mismatches_before,
                         "slots": len(spans), "mismatch": int((spans.status != "ok").sum()),
                         "sound_nearby": int(spans.status.str.contains("nearby").sum()), "error": ""})
        except Exception as e:  # noqa: BLE001  record and continue
            rows.append({"sura": s, "aya": k, "error": f"{type(e).__name__}: {e}"})
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False)
    print(f"{len(df)} ayat | repaired {int(df.repaired.fillna(False).sum())} | inconsistent "
          f"{int((~df.consistent.fillna(True).astype(bool)).sum())} | with mismatched slots {int((df.mismatch.fillna(0) > 0).sum())} "
          f"| errors {int((df.error != '').sum())}")
    print(df[(df.repaired == True) | (df.consistent == False) | (df.mismatch > 0) | (df.error != "")].head(40).to_string(index=False))  # noqa: E712
