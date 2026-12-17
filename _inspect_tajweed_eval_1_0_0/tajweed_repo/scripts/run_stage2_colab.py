"""Stage 2 on obadx/qdat_bench (5:109) from the command line. The notebook notebooks/tajweed_pipeline.ipynb runs the
same thing cell by cell; both call tajweed_eval.runner.stage2.run_qdat.

    python scripts/run_stage2_colab.py --out stage2_out [--limit 20] [--cache stage2_cache]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tajweed_eval.runner.stage2 import run_qdat  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="stage2_out"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--cache", default="stage2_cache")
    a = ap.parse_args()
    print(run_qdat(a.out, a.limit, a.cache)["text"])
