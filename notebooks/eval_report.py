import argparse, json, sys

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--stage12-ms", type=float, default=None)
    p.add_argument("--stage3-ms", type=float, default=None)
    p.add_argument("--output", default=None)
    a = p.parse_args()
    raw = json.load(open(a.input, encoding="utf-8"))
    entries = raw if isinstance(raw, list) else [raw]
    first = entries[0] if entries and isinstance(entries[0], dict) else {}
    vs = first.get("verdict_summary") or {}
    rows = []
    for e in entries:
        if isinstance(e, dict):
            for k in ("accepted", "triggered", "uncertain", "not_judged"):
                if isinstance(e.get(k), list):
                    for r in e[k]:
                        if isinstance(r, dict):
                            d = dict(r)
                            d["verdict"] = k
                            rows.append(d)
    acc = vs.get("accept", 0)
    rej = vs.get("reject", 0)
    unc = vs.get("uncertain", 0)
    nj = vs.get("not_judged", 0)
    tot = acc + rej + unc + nj
    pct = lambda c: round((c / tot) * 100, 2) if tot else 0.0
    rep = {
        "viterbi_duration_ratio": [r.get("ratio_vit") for r in rows],
        "viterbi_duration_s": [r.get("dur_vit_s") for r in rows],
        "ghunna_fraction": [r.get("ghunna_frac") for r in rows],
        "canonical_probability": [r.get("p_canonical") for r in rows],
        "verdict_distribution": {
            "accept": {"count": acc, "pct": pct(acc)},
            "reject": {"count": rej, "pct": pct(rej)},
            "uncertain": {"count": unc, "pct": pct(unc)},
            "not_judged": {"count": nj, "pct": pct(nj)},
        },
        "stage_execution_latency": {
            "stages_1_2_ms": a.stage12_ms,
            "stage_3_ms": a.stage3_ms,
        },
        "not_computed_currently": {
            "per": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "false_rejection": None,
            "false_acceptance": None,
            "coverage": None,
        },
    }
    txt = json.dumps(rep, ensure_ascii=False, indent=2) + "\n"
    if a.output:
        open(a.output, "w", encoding="utf-8").write(txt)
    else:
        sys.stdout.write(txt)

if __name__ == "__main__":
    main()
