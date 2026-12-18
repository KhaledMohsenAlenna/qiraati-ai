"""Step 2 of the Warsh calibration plan: can the acoustic model score every phoneme sequence the WarshPhonetizer
emits? `Vocab.ids()` raises on a token the model does not have, and Stage 2 would then score that sequence as NaN.

On Colab (loads quran-muaalem's tokenizer through the repo's own ModelRunner, i.e. the vocabulary Stage 2 uses):

    !git clone https://github.com/KhaledMohsenAlenna/qiraati-ai.git && cd qiraati-ai && pip install -q -e ".[test]"
    !pip install -q quran-muaalem quran-transcript
    !python scripts/colab_warsh_vocab_check.py                 # the drill ayat (drills/drill_ayat.json)
    !python scripts/colab_warsh_vocab_check.py --all --json runs/warsh_vocab_check.json   # all 6214 ayat

Locally, without the model (`--synthetic`): the same check against the synthetic vocabulary (acoustic/synth.py),
which is exactly the alphabet the phonetizer is meant to emit; a token flagged here fails on Colab too.

Each ayah is phonetized read whole, and (for drill items) also with a stop after the focus word, as a drill does.
Read-only: writes nothing unless --json is given; never touches judge.json or the Hafs baseline."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qiraati.readings.warsh_azraq import text as wt  # noqa: E402

DEFERRED_TOKENS = {"۪": "FATHA_MOMALA (taqlil / imala)", "ـ": "ALIF_MOMALA (imala)",
                   "ٲ": "HAMZA_MOSAHALA (tashil)"}


def load_vocab(synthetic: bool):
    if synthetic:
        from tajweed_eval.acoustic.synth import make_vocab
        return make_vocab(), "synthetic (acoustic/synth.py)"
    from tajweed_eval.acoustic.model import ModelRunner
    runner = ModelRunner(cache_dir="stage2_cache")
    return runner.vocab, runner.model_version


def targets(all_ayat: bool):
    """(sura, aya, pause_after) to phonetize: drill items read whole and with a stop after the focus."""
    out = []
    doc = wt.drill_ayat()
    for item in doc["items"]:
        s, a = (int(x) for x in item["warsh_ref"].split(":"))
        words = wt.aya_text(s, a).split()
        ks = [k for k, w in enumerate(words) if w in item["focus"].split()]
        out.append((s, a, ()))
        if ks and max(ks) < len(words) - 1:
            out.append((s, a, (max(ks),)))
    if all_ayat:
        out += [(s, a, ()) for s, a in wt.ayat()]
    return list(dict.fromkeys(out))


def run(vocab, all_ayat: bool):
    missing, examples, errors = Counter(), {}, []
    n_layers = n_ok = 0
    for s, a, pause in targets(all_ayat):
        try:
            ref = wt.build_warsh_drill_reference(s, a, pause, phonetize=True)
        except Exception as e:                                   # a phonetizer failure is a finding, not a crash
            errors.append({"ayah": f"{s}:{a}", "pause_after": list(pause), "error": f"{type(e).__name__}: {e}"})
            continue
        for L in ref.phonetic:
            n_layers += 1
            bad = {t for t in L.phonemes if t not in vocab.tok2id}
            if not bad:
                vocab.ids(L.phonemes)                            # the exact call Stage 2 makes
                n_ok += 1
            for t in bad:
                missing[t] += 1
                examples.setdefault(t, f"{s}:{a} words {L.first_word}-{L.last_word}")
    have_deferred = {t: name for t, name in DEFERRED_TOKENS.items() if t in vocab.tok2id}
    return {"layers": n_layers, "layers_ok": n_ok, "errors": errors,
            "missing": {f"U+{ord(t):04X} {t}": {"layers": n, "e.g.": examples[t]} for t, n in missing.most_common()},
            "deferred_tokens_in_vocab": {f"U+{ord(t):04X}": v for t, v in have_deferred.items()},
            "vocab_size": len(vocab.tok2id)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="also every ayah of the Warsh text (6214)")
    ap.add_argument("--synthetic", action="store_true", help="no model: check against the synthetic vocabulary")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    vocab, name = load_vocab(a.synthetic)
    rep = {"vocabulary": name, **run(vocab, a.all)}
    print(f"vocabulary: {name} ({rep['vocab_size']} tokens)")
    print(f"phonetic layers: {rep['layers_ok']}/{rep['layers']} fully covered; phonetizer errors: {len(rep['errors'])}")
    for t, d in rep["missing"].items():
        print(f"  MISSING {t}: {d['layers']} layers, e.g. {d['e.g.']}")
    for e in rep["errors"][:10]:
        print(f"  ERROR {e}")
    print("deferred tokens present in the vocabulary (for later taqlil / tashil):", rep["deferred_tokens_in_vocab"])
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    sys.exit(1 if rep["missing"] or rep["errors"] else 0)
