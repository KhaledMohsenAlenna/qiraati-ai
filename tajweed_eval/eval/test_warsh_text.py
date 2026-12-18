"""2c: the vendored Warsh text (integrity, Madani count, no Hafs fallback), its provenance record, the drill ayat
(30-50, exact substrings, all reviewer-pending) and the fail-closed builder."""
import hashlib
import json

import pytest

from qiraati.readings.warsh_azraq import text as wt

DATA = wt.DATA


def test_vendored_text_matches_its_checksum_and_record():
    assert wt.verify() == wt.SOURCE["sha256"]
    raw = (DATA / wt.SOURCE["text_file"]).read_bytes()
    assert len(raw) == wt.SOURCE["bytes"] and b"\r\n" not in raw             # stored byte-for-byte, LF as published
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    assert blob == wt.SOURCE["git_blob_sha1"]                                 # the exact file the mirror publishes
    terms = DATA / wt.SOURCE["license"]["terms_file"]
    assert hashlib.sha256(terms.read_bytes()).hexdigest() == wt.SOURCE["license"]["terms_sha256"]
    assert "websites, software" in terms.read_text(encoding="utf-8")


def test_tampering_is_detected(tmp_path, monkeypatch):
    bad = tmp_path / wt.SOURCE["text_file"]
    bad.write_bytes((DATA / wt.SOURCE["text_file"]).read_bytes().replace(b"\n", b"\r\n"))   # an autocrlf checkout
    monkeypatch.setattr(wt, "DATA", tmp_path)
    with pytest.raises(wt.WarshTextIntegrityError, match="line endings"):
        wt.verify()


def test_madani_count_and_warsh_readings():
    assert len(wt.ayat()) == wt.N_AYAT == 6214 and len({s for s, _ in wt.ayat()}) == 114
    assert wt.aya_text(1, 1).startswith("اِ۬لْحَمْدُ")                         # basmala not counted
    assert wt.aya_text(1, 3).startswith("مَلِكِ")                               # Nafi': malik, not maalik
    assert wt.aya_text(23, 1).startswith("قَدَ اَفْلَحَ")                       # naql
    with pytest.raises(LookupError, match="Madani"):
        wt.raw_aya_text(1, 7 + 1)                                             # al-Fatiha has 7 ayat in both counts


def test_layout_is_removed_letters_and_dabt_are_kept():
    raw, clean = wt.raw_aya_text(2, 184), wt.aya_text(2, 184)
    assert raw.lstrip().startswith("۞") and "۞" not in clean and not clean[-1].isdigit()
    keep = lambda s: [c for c in s if c not in "۞۩‏‎  " and not "٠" <= c <= "٩"]
    assert keep(raw) == keep(clean)                                           # nothing else touched


def test_no_hafs_text_and_fail_closed_builder():
    from tajweed_eval.text import load_uthmani
    ref = wt.build_warsh_reference(2, 2)
    assert ref.riwayah == "warsh" and ref.uthmani == wt.aya_text(2, 2) and not ref.phonetic
    assert ref.uthmani != load_uthmani(2, 3)                                  # Hafs 2:3 is a different text
    assert not wt.DABT_SIGNED
    with pytest.raises(wt.WarshDabtNotSigned):
        wt.build_warsh_reference(2, 2, phonetizer=object())
    from qiraati.readings.warsh_azraq.tagger import WarshRawText
    from tajweed_eval.rules import WARSH_AZRAQ, tag
    with pytest.raises((NotImplementedError, WarshRawText)):                  # raw KFGQPC text is never tagged:
        tag(ref, profile=WARSH_AZRAQ)                                         # unregistered, or refused if registered


def test_drill_ayat_are_exact_bounded_and_pending():
    doc = wt.drill_ayat()
    items = doc["items"]
    ayat = {i["warsh_ref"] for i in items}
    assert 30 <= len(ayat) <= 50 and len({i["id"] for i in items}) == len(items)
    for i in items:
        s, a = (int(x) for x in i["warsh_ref"].split(":"))
        assert i["focus"] in wt.raw_aya_text(s, a), i["id"]                  # copied from the text, never typed
        assert i["reviewer_status"] == "pending" and i["reviewer"] is None and i["signed_on"] is None
        assert i["features"]


def test_drill_features_are_known_rules():
    from tajweed_eval.rules import Rule
    known = {r.value for r in Rule} | {"warsh.naql", "warsh.taqlil", "warsh.lam_taghliz", "warsh.silat_mim_jam",
                                       "word_integrity"}
    feats = {f for i in wt.drill_ayat()["items"] for f in i["features"]}
    assert feats <= known, feats - known
    assert {"warsh.naql", "warsh.taqlil", "warsh.lam_taghliz", "warsh.silat_mim_jam", "madd_badal"} <= feats


def test_registry_points_at_the_plugin():
    from qiraati import registry
    spec = registry.load_plugin("warsh_azraq")
    assert spec.plugin == "qiraati.readings.warsh_azraq" and spec.maturity == "uncalibrated_drill_only"


def test_drill_list_is_reproducible():
    import subprocess, sys
    gen = wt.DATA.parent / "drills" / "make_drills.py"
    out = json.loads((wt.DATA.parent / "drills" / "drill_ayat.json").read_text(encoding="utf-8"))
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        target = os.path.join(d, "drills.json")
        subprocess.run([sys.executable, "-I", str(gen), str(DATA / wt.SOURCE["text_file"]), target], check=True,
                       capture_output=True)
        assert json.loads(open(target, encoding="utf-8").read()) == out
