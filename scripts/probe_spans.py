"""Why does a slot get no_hypothesis_span? Prints, for every slot of the chunk Stage 2 aligns, the character-to-
phoneme mapping, the mapped phonemes and whether the hypotheses come from the mapped span or the letter-anchored
fallback. Needs quran-transcript (Colab).

    python scripts/probe_spans.py                    # 5:109 words 7-14, the qdat passage
    python scripts/probe_spans.py 99 7 0 4           # any sura aya first last
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

from tajweed_eval.runner.stage1 import span_report  # noqa: E402
from tajweed_eval.text import build_reference  # noqa: E402

if __name__ == "__main__":
    sura, aya, first, last = (list(map(int, sys.argv[1:5])) + [5, 109, 7, 14][len(sys.argv) - 1:])[:4]
    ref = build_reference(sura, aya, pause_after=(first - 1,) if first > 0 else (), phonetize=True)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 80):
        print(span_report(ref, first, last).to_string(index=False))
