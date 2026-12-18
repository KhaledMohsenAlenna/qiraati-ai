"""Derive the Warsh word sites the KFGQPC Warsh text cannot show by itself, by aligning it with Tanzil's Hafs text:

  naql_badal   naql into the article's lam where the dropped hamza was followed by a madd alif (وَبِالَاخِرَةِ for
               وَبِٱلْـَٔاخِرَةِ): the alif is a badal madd, not a silent carrier (dabt R10d hint)
  ibdal        a hamza that Warsh changes into a madd letter or a plain letter (يُومِنُونَ for يُؤْمِنُونَ, مُوَجَّلًا
               for مُؤَجَّلًا): position of the letter in the Warsh word, and the hamza's own vowel in Hafs

    python scripts/build_warsh_sites.py            # writes qiraati/readings/warsh_azraq/sites/warsh_sites.json

The output is DERIVED data: it carries the checksums of both texts and stays reviewer-pending. Nothing reads the Hafs
text at runtime; the Warsh plugin reads only this table. Words whose skeletons differ between the readings are not
aligned and are listed as unaligned, never guessed."""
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

OUT = REPO / "qiraati/readings/warsh_azraq/sites/warsh_sites.json"
SKEL = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي", "ى": "ي", "ے": "ي", "ء": None})
CARRIER = {"أ": "ا", "إ": "ا", "ؤ": "و", "ئ": "ي"}
VOWEL = {"َ": "a", "ُ": "u", "ِ": "i", "ْ": "sukun"}


def skeleton(w: str) -> str:
    return "".join(c for c in w if unicodedata.category(c) not in ("Mn", "Lm")).translate(SKEL)


def letters(w: str):
    """[(base, marks)] for every base letter of a word (pause marks dropped). Tanzil's kashida carrying a hamza
    above (ٱلْـَٔاخِرَةِ) is the hamza letter itself; a bare kashida is dropped."""
    out = []
    for c in w:
        if unicodedata.category(c) == "Mn" or c in "ۥۦ":
            if out:
                out[-1][1] += c
        else:
            out.append([c, ""])
    for x in out:
        if x[0] == "ـ" and "ٔ" in x[1]:
            x[0], x[1] = "ء", x[1].replace("ٔ", "")
    return [x for x in out if x[0] != "ـ"]


def hafs_xml() -> Path:
    spec = importlib.util.find_spec("quran_transcript")
    if spec is None:
        raise SystemExit("quran_transcript is not installed (needed for Tanzil's Hafs text)")
    return Path(spec.origin).parent / "quran-script" / "quran-uthmani-without-pause-sajda-hizb-marks.xml"


def hafs_words() -> dict[int, list[str]]:
    out = {}
    for s in ET.parse(hafs_xml()).getroot().iter("sura"):
        out[int(s.get("index"))] = [w for a in s.iter("aya") for w in a.get("text").split()]
    return out


def warsh_words() -> dict[int, list[tuple[int, int, str, dabt.Normalised]]]:
    out: dict[int, list] = {}
    for s, a in wt.ayat():
        n = dabt.normalise(wt.aya_text(s, a))
        for k, w in enumerate(n.text.split()):
            out.setdefault(s, []).append((a, k, w, n))
    return out


def naql_badal(hafs_word: str) -> bool:
    """Hafs ٱلْ + hamza + madd alif: ٱلْـَٔاخِرَةِ، ٱلْءَاخِرِينَ، ءَالْـَٔانَ."""
    L = letters(hafs_word)
    for j, (b, _) in enumerate(L[:-1]):
        if b in "ءأإؤئ":
            nb, nm = L[j + 1]
            return nb == "ا" and not any(c in nm for c in "َُِْ")
    return False


def article_naql(norm: dabt.Normalised, k: int) -> bool:
    """Does word k of the converted ayah carry the dabt's in-word (R10d) naql meta?"""
    starts = [0] + [i + 1 for i, c in enumerate(norm.text) if c == " "]
    lo = starts[k]
    hi = starts[k + 1] - 1 if k + 1 < len(starts) else len(norm.text)
    return any(lo <= pos < hi and kind == "naql" and norm.text[pos] == "ا" and pos > lo + 1
               and norm.text.rfind("ٱ", lo, pos) >= 0 for pos, kind, _ in norm.meta)


def build():
    hafs, warsh = hafs_words(), warsh_words()
    sites: dict[str, list] = {}
    unaligned = 0
    for s in sorted(warsh):
        H, W = hafs[s], warsh[s]
        sm = difflib.SequenceMatcher(None, [skeleton(h) for h in H], [skeleton(w[2]) for w in W], autojunk=False)
        matched = set()
        for i, j, n in sm.get_matching_blocks():
            for d in range(n):
                hw, (a, k, ww, norm) = H[i + d], W[j + d]
                matched.add(j + d)
                key = f"{s}:{a}"
                if article_naql(norm, k) and naql_badal(hw):
                    sites.setdefault(key, []).append({"w": k, "kind": "naql_badal", "hafs": hw, "warsh": ww})
                hl = [(b, m) for b, m in letters(hw) if b.translate(SKEL)]
                wl = [(b, m) for b, m in letters(ww) if b.translate(SKEL)]
                if len(hl) != len(wl):
                    continue
                for p, ((hb, hm), (wb, wm)) in enumerate(zip(hl, wl)):
                    if hb in CARRIER and wb == CARRIER[hb] and wb != "ا":
                        v = next((VOWEL[c] for c in hm if c in VOWEL), None)
                        sites.setdefault(key, []).append({"w": k, "pos": p, "kind": "ibdal", "hamza_vowel": v,
                                                          "tashil_dot": "۬" in wm, "hafs": hw, "warsh": ww})
                    elif hb in CARRIER and hb != "ا" and wb == "ا" and "ْ" in hm:
                        sites.setdefault(key, []).append({"w": k, "pos": p, "kind": "ibdal", "hamza_vowel": "sukun",
                                                          "tashil_dot": False, "hafs": hw, "warsh": ww})
        unaligned += len(W) - len(matched)
    xml = hafs_xml()
    doc = {
        "derived": "scripts/build_warsh_sites.py",
        "built_on": date.today().isoformat(),
        "status": "DERIVED, reviewer-pending: word alignment by skeleton with Tanzil Hafs",
        "warsh_text_sha256": wt.SOURCE["sha256"],
        "hafs_text": f"Tanzil Uthmani via quran_transcript {importlib.metadata.version('quran-transcript')}",
        "hafs_text_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
        "unaligned_warsh_words": unaligned,
        "counts": {},
        "sites": sites,
    }
    for v in sites.values():
        for x in v:
            doc["counts"][x["kind"]] = doc["counts"].get(x["kind"], 0) + 1
    return doc


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    doc = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(doc, ensure_ascii=False, indent=0) + "\n", encoding="utf-8", newline="\n")
    print(doc["counts"], "unaligned Warsh words:", doc["unaligned_warsh_words"])
    print("wrote", OUT.relative_to(REPO))
