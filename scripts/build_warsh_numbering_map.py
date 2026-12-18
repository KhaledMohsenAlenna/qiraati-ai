"""Derive the Warsh (Madani, 6214 ayat) <-> Hafs (Kufan, 6236 ayat) ayah map by word alignment with Tanzil's Hafs
text. Needed whenever audio is numbered on the Kufan grid (e.g. EveryAyah's Warsh folders appear to be): a Kufan
file may hold part of a Warsh ayah, or two of them.

    python scripts/build_warsh_numbering_map.py   # writes qiraati/readings/warsh_azraq/sites/warsh_hafs_ayah_map.json

For every Warsh ayah: the Hafs ayat its words fall in, and `same` = true only when the Warsh ayah and one Hafs ayah of
the same number hold exactly the same aligned words. Derived data: both text checksums recorded, reviewer-pending.
Read-only on the texts; never touches judge.json or the Hafs baseline."""
import difflib
import hashlib
import importlib.metadata
import importlib.util
import json
import sys
import unicodedata
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from qiraati.readings.warsh_azraq import dabt, text as wt  # noqa: E402

OUT = REPO / "qiraati/readings/warsh_azraq/sites/warsh_hafs_ayah_map.json"
SKEL = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي", "ى": "ي", "ے": "ي", "ء": None})


def skeleton(w: str) -> str:
    return "".join(c for c in w if unicodedata.category(c) not in ("Mn", "Lm")).translate(SKEL)


def hafs_xml() -> Path:
    spec = importlib.util.find_spec("quran_transcript")
    if spec is None:
        raise SystemExit("quran_transcript is not installed (needed for Tanzil's Hafs text)")
    return Path(spec.origin).parent / "quran-script" / "quran-uthmani-without-pause-sajda-hizb-marks.xml"


def build() -> dict:
    hafs = {}
    for s in ET.parse(hafs_xml()).getroot().iter("sura"):
        hafs[int(s.get("index"))] = [(int(a.get("index")), w) for a in s.iter("aya") for w in a.get("text").split()]
    warsh: dict[int, list] = {}
    for s, a in wt.ayat():
        warsh.setdefault(s, []).extend((a, w) for w in dabt.normalise(wt.aya_text(s, a)).text.split())
    out, divergent = {}, 0
    for s in sorted(warsh):
        H, W = hafs[s], warsh[s]
        sm = difflib.SequenceMatcher(None, [skeleton(w) for _, w in H], [skeleton(w) for _, w in W], autojunk=False)
        w2h: dict[int, set] = {}
        h2w: dict[int, set] = {}
        for i, j, n in sm.get_matching_blocks():
            for d in range(n):
                ha, wa = H[i + d][0], W[j + d][0]
                w2h.setdefault(wa, set()).add(ha)
                h2w.setdefault(ha, set()).add(wa)
        for wa in sorted({a for a, _ in W}):
            hs = sorted(w2h.get(wa, set()))
            same = hs == [wa] and h2w.get(wa, set()) == {wa}
            divergent += not same
            out[f"{s}:{wa}"] = {"hafs": [f"{s}:{h}" for h in hs], "same": same}
    xml = hafs_xml()
    return {
        "derived": "scripts/build_warsh_numbering_map.py",
        "built_on": date.today().isoformat(),
        "status": "DERIVED, reviewer-pending: word alignment by skeleton with Tanzil Hafs",
        "warsh_text_sha256": wt.SOURCE["sha256"],
        "hafs_text": f"Tanzil Uthmani via quran_transcript {importlib.metadata.version('quran-transcript')}",
        "hafs_text_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        "warsh_ayat": len(out), "divergent": divergent,
        "map": out,
    }


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    doc = build()
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=0) + "\n", encoding="utf-8", newline="\n")
    print(f"{doc['warsh_ayat']} Warsh ayat, {doc['divergent']} not 1:1 with the same Hafs number")
    print("wrote", OUT.relative_to(REPO))
