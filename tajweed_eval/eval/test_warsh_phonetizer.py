"""WarshPhonetizer (expected phoneme sequences for alignment) and the Warsh calibration scaffold.

Golden sequences are in quran_transcript's phonetic alphabet (the acoustic model's CTC vocabulary). The shared
conventions are checked against quran_transcript on Hafs; the Warsh transformations (naql, ibdal, silat mim
al-jam', Warsh lengths) on the KFGQPC Warsh text. Nothing here judges or calibrates: every Warsh rule stays drill-only."""
import unicodedata

import pandas as pd
import pytest

from qiraati.readings.warsh_azraq import calibration_plan as CP
from qiraati.readings.warsh_azraq import text as wt
from qiraati.readings.warsh_azraq.phonetizer import DEFERRED, WarshPhonetizer, phonemes

_CACHE = {}


def layer(s, a):
    if (s, a) not in _CACHE:
        ref = wt.build_warsh_drill_reference(s, a, phonetize=True)
        L = ref.phonetic[0]
        words, pos = {}, 0
        for w in L.text.split(" "):
            words.setdefault(unicodedata.normalize("NFC", w), "".join(L.phonemes[x:y] for x, y, d in L.mappings[pos:pos + len(w)] if not d))
            pos += len(w) + 1
        _CACHE[(s, a)] = (ref, L, words)
    return _CACHE[(s, a)]


def word(s, a, w):
    return layer(s, a)[2][unicodedata.normalize("NFC", w)]        # mark order differs between texts


# ------------------------------------------------------------------------------------------- Warsh transformations
def test_naql_drops_the_glottal_stop_and_moves_its_vowel():
    assert layer(23, 1)[1].phonemes == "قَدَفلَحَلمُۥۥمِنُۥۥۥۥن"        # قَدَ اَفْلَحَ: no ء, the dal has the fatha
    assert word(2, 10, "ٱلَا۟رْضِ") == "لَرضِ"                         # into the article's lam
    assert word(3, 145, "لِنَفْسٍ") == "لِنَفسِنَ"                      # onto a tanween's noon
    assert "كُففَاارُنُلَااااااءِكَ" in layer(2, 160)[1].phonemes          # كُفَّارٌ ا۟وْلَٰٓئِكَ: waw silent too
    assert word(20, 85, "أَفَطَالَ") == "ءَفَطَاالَ"                    # ayah start: the hamza is said


def test_a_stop_before_a_naql_word_restores_its_hamza():
    """The reader stops, then starts on the naql word: the hamza is said again (the previous chunk ends on a
    sakin: the naql vowel goes with the stop)."""
    w = wt.aya_text(20, 85).split()
    ref = wt.build_warsh_drill_reference(20, 85, (w.index("أَمَ"),), phonetize=True)
    first, second = ref.phonetic
    assert first.phonemes.endswith("ءَم") and second.phonemes.startswith("ءَرَتتُم")
    w = wt.aya_text(2, 52).split()
    ref = wt.build_warsh_drill_reference(2, 52, (w.index("وَإِذَ"),), phonetize=True)
    first, second = ref.phonetic
    assert first.phonemes == "وَءِذ" and second.phonemes.startswith("ءَ" + "ا" * 4 + "تَين")   # hamza back, badal 4


def test_drill_ayat_sequences_are_in_the_alignment_alphabet():
    """Step 2 locally (scripts/colab_warsh_vocab_check.py --synthetic): every drill sequence, read whole and with a
    stop after its focus, uses only tokens of the alignment alphabet. On Colab the same script checks the real
    quran-muaalem vocabulary."""
    import importlib.util
    from pathlib import Path
    from tajweed_eval.acoustic.synth import make_vocab
    path = Path(__file__).resolve().parents[2] / "scripts" / "colab_warsh_vocab_check.py"
    spec = importlib.util.spec_from_file_location("colab_warsh_vocab_check", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rep = mod.run(make_vocab(), all_ayat=False)
    assert rep["layers"] >= 37 and rep["layers_ok"] == rep["layers"] and not rep["missing"] and not rep["errors"]


def test_naql_then_badal_keeps_the_madd():
    assert word(2, 3, "وَبِٱلَاخِرَةِ") == "وَبِلَااااخِرَتِ"              # badal at its expected tawassut (4)
    assert word(2, 52, "اٰتَيْنَا") == "ااااتَينَاا"                     # وَإِذَ اٰتَيْنَا


def test_single_hamza_ibdal_is_a_madd_letter_never_a_glottal_stop():
    assert word(2, 2, "يُومِنُونَ") == "يُۥۥمِنُۥۥنَ"
    assert "ء" not in word(23, 1, "ٱلْمُومِنُونَۖ")
    assert "ء" not in word(3, 145, "مُّوَ۬جَّلًاۖ") and "ٲ" not in word(3, 145, "مُّوَ۬جَّلًاۖ")


def test_silat_mim_al_jam_and_warsh_lengths():
    assert word(2, 5, "عَلَيْهِمُۥٓ") == "عَلَيهِمُ" + "ۥ" * 6         # mim al-jam' joined with a waw of 6
    assert word(2, 5, "سَوَآءٌ") == "سَوَ" + "ا" * 6 + "ءُن"                # muttasil 6
    assert word(2, 3, "بِمَآ") == "بِمَ" + "ا" * 6                          # munfasil 6
    assert word(2, 5, "ءَآنذَرْتَهُمُۥٓ").startswith("ءَ" + "ا" * 6)        # two hamzas: the written ibdal, 6


def test_deferred_transformations_emit_the_written_sound():
    deferred_tokens = {"۪", "ـ", "ٲ"}        # FATHA_MOMALA, ALIF_MOMALA, HAMZA_MOSAHALA
    for s, a in [(2, 50), (3, 16), (20, 1), (2, 2), (97, 5), (2, 5)]:     # taqlil, imala, lam, ra, two hamzas
        assert not deferred_tokens & set(layer(s, a)[1].phonemes)
    assert set(DEFERRED) == {"warsh.taqlil", "warsh.lam_taghliz", "warsh.ra", "warsh.hamzatain"}
    assert set(CP.TIERS["C"]["rules"]) <= set(DEFERRED)


# ------------------------------------------------------------------------------------------- contract
def test_phonetizer_protocol_mappings_and_alphabet():
    from tajweed_eval.acoustic.vocab import HARAKAT, MADD_TOKENS, MEEM_MOKHFAH, NOON_MOKHFAH, QALQALA
    from tajweed_eval.text.phonetizer import Phonetizer
    assert isinstance(WarshPhonetizer(1, 1, wt.normalised(1, 1)), Phonetizer)
    letters = set("ءبتثجحخدذرزسشصضطظعغفقكلمنهوي")
    allowed = letters | HARAKAT | MADD_TOKENS | {QALQALA, NOON_MOKHFAH, MEEM_MOKHFAH}
    for s, a in [(1, 1), (2, 2), (2, 5), (23, 1), (2, 19), (3, 145)]:
        ref, L, _ = layer(s, a)
        assert set(L.phonemes) <= allowed, set(L.phonemes) - allowed
        assert len(L.mappings) == len(L.text)
        ends = [e for _, e, d in L.mappings if not d]
        assert ends == sorted(ends) and ends[-1] == len(L.phonemes)


def test_slot_spans_land_on_their_sounds():
    from tajweed_eval.rules import WARSH_AZRAQ
    from tajweed_eval.rules.extended import tag_all
    ref, L, _ = layer(2, 5)
    silah = [x for x in tag_all(ref, profile=WARSH_AZRAQ) if x.rule.value == "warsh.silat_mim_jam"][0]
    a, b = ref.phoneme_span(silah.units)
    assert L.phonemes[a:b] == "ۥ" * 6


def test_phonetize_is_opt_in_and_raw_builder_still_refuses():
    assert not wt.build_warsh_drill_reference(1, 1).phonetic
    with pytest.raises(wt.WarshDabtNotSigned):
        wt.build_warsh_reference(1, 1, phonetizer=object())


def test_shared_conventions_match_quran_transcript_on_hafs():
    """Fed Hafs slots, the same function reproduces quran_transcript's Hafs phonemes (whole Quran: 99.84% of words,
    98.17% of ayat; see scripts/warsh_phonetizer_check.py)."""
    pytest.importorskip("quran_transcript")
    from tajweed_eval.rules import HAFS_SHATIBIYYA
    from tajweed_eval.rules.extended import tag_all
    from tajweed_eval.text import build_reference
    for s, a in [(1, 7), (2, 3), (2, 6), (2, 105), (2, 124)]:
        ref = build_reference(s, a)
        for v, L in zip(ref.pause_variants, ref.phonetic):
            slots = tag_all(ref, v.first_word, v.last_word, v.stop, HAFS_SHATIBIYYA)
            assert phonemes(ref, v.first_word, v.last_word, v.stop, v.ibtida_prefix, slots)[0] == L.phonemes, (s, a)


# ------------------------------------------------------------------------------------------- calibration scaffold
def _manifest(**over):
    df = pd.DataFrame({"recording_id": ["r1", "r2", "r3", "r4"], "speaker_id": ["s1", "s1", "s2", "s3"],
                       "ayah_key": ["1:1", "2:2-3", "23:1", "2:5"],
                       "audio_path": ["a.wav", "b.wav", "c.wav", "d.wav"], "wajh_badal": [4, 4, 6, 2]})
    for k, v in over.items():
        df[k] = v
    return df


def test_manifest_schema_validation():
    assert CP.validate_manifest(_manifest()) == []
    assert any("clip ids" in p for p in CP.validate_manifest(_manifest(speaker_id=["r1", "r2", "r3", "r4"])))
    assert any("wajh_badal" in p for p in CP.validate_manifest(_manifest(wajh_badal=[4, 3, 6, 2])))
    assert any("Madani" in p for p in CP.validate_manifest(_manifest(ayah_key=["1:8", "2:2", "23:1", "2:5"])))
    assert any("missing column" in p for p in CP.validate_manifest(_manifest().drop(columns=["speaker_id"])))


def test_speaker_folds_never_share_a_reader():
    folds = CP.speaker_folds(["a", "b", "c", "a", "d"], "loso")
    assert len(folds) == 4 and all(len(f.test_speakers) == 1 and not f.test_speakers & f.train_speakers
                                   for f in folds)
    assert len(CP.speaker_folds(list("abcdef"), 3)) == 3
    with pytest.raises(CP.SpeakerLeakError):
        CP.speaker_folds(["a", "b"], 5)


def test_calibrate_warsh_refuses_clip_ids_before_fitting(tmp_path):
    from qiraati import calibration
    meta = pd.DataFrame({"id": ["c1", "c2", "c3"], "speaker": ["c1", "c2", "c3"], "age": [30, 30, 30]})
    with pytest.raises(CP.SpeakerLeakError):
        calibration.calibrate_warsh(pd.DataFrame(), pd.DataFrame(), meta, out_dir=tmp_path, k=2)
    meta2 = meta.assign(speaker=["s1", "s1", "s2"])
    with pytest.raises(CP.SpeakerLeakError):                        # 3 folds, 2 readers
        calibration.calibrate_warsh(pd.DataFrame(), pd.DataFrame(), meta2, out_dir=tmp_path, k=3)
    assert not any(tmp_path.iterdir())                               # nothing written


def test_readiness_reports_but_never_promotes():
    from qiraati import registry
    labels = pd.DataFrame({"recording_id": ["r1", "r3"], "slot_id": ["x", "y"], "rule": ["madd_badal", "warsh.naql"],
                           "label": ["error", "correct"], "heard": [2, "naql"], "annotator": ["A", "A"],
                           "blind": [True, True]})
    rep = CP.readiness(_manifest(), labels)
    assert rep["speakers"] == 3 and rep["tiers"]["A"]["rules"]["madd_badal"]["errors"] == 1
    assert all(t["status"] == "uncalibrated_drill_only" for t in rep["tiers"].values())
    spec = registry.get("warsh_azraq")
    assert all(spec.status_of(r) == "uncalibrated_drill_only" for t in CP.TIERS.values() for r in t["rules"])
    assert CP.validate_labels(labels, _manifest()) == []
    assert any("blind" in p for p in CP.validate_labels(labels.assign(blind=False), _manifest()))
