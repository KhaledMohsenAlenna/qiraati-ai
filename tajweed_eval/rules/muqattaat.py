"""The disjointed letters (الٓمٓ, كٓهيعٓصٓ, ...): each letter is read by its name, and the names carry the madd."""
from __future__ import annotations

from ..text.alphabet import IKHFA_LETTERS
from .types import Rule

KNOWN = {"الم", "المص", "الر", "المر", "كهيعص", "طه", "طسم", "طس", "يس", "ص", "حم", "عسق", "ق", "ن"}
# letter -> its spoken name; three-letter names with a middle madd carry the lazim madd
NAME = {"ا": "أَلِفْ", "ل": "لَامْ", "م": "مِيمْ", "ن": "نُونْ", "ص": "صَادْ", "ق": "قَافْ", "س": "سِينْ", "ك": "كَافْ",
        "ع": "عَيْنْ", "ر": "رَا", "ح": "حَا", "ط": "طَا", "ه": "هَا", "ي": "يَا"}
LAZIM = set("لمنصقسك")
HARFI_TABII = set("رحطهي")
FINAL = {"ل": "م", "م": "م", "ن": "ن", "ص": "د", "ق": "ف", "س": "ن", "ك": "ف", "ع": "ن"}


def _letters(units) -> str:
    return "".join(u.char for u in units)


def tag_muqattaat(e, ctx) -> set[int]:
    """Tag muqatta'at words in the chunk; returns their word indices. Only the first word of an opening ayah
    (or 42:2) counts. Ghunna across word boundaries after the letters is left to the general tagger (noon_and_yaseen
    and similar choices are package variables)."""
    ref, U, handled = e.ref, ctx.U, set()
    for w in range(ctx.first, ctx.last + 1):
        a, b = ctx.ws[w]
        letters = _letters(U[a:b])
        opening = w == 0 and (ref.aya == 1 or (ref.sura, ref.aya) == (42, 2))
        if not opening or letters not in KNOWN:
            continue
        handled.add(w)
        for k in range(a, b):
            c, nxt = U[k].char, (U[k + 1].char if k + 1 < b else None)
            last_at_stop = k == b - 1 and ctx.at_pause(w)
            if c in HARFI_TABII:
                e.add(Rule.MADD_HARFI_TABII, (k, k + 1), note="harfi")
            elif c == "ع":
                e.add(Rule.MADD_LEEN_HARFI, (k, k + 1), note="harfi")
            elif c in LAZIM:
                fin = FINAL[c]
                merged = nxt is not None and (NAME[nxt][0] == fin or (fin == "ن" and NAME[nxt][0] == "م"))
                rule = Rule.MADD_LAZIM_HARFI_MUTHAQQAL if merged else Rule.MADD_LAZIM_HARFI_MUKHAFFAF
                e.add(rule, (k, k + 1), note="harfi", at_pause=last_at_stop)
                if merged and NAME[nxt][0] == "م":
                    e.add(Rule.MEEM_MOSHADDADAH, (k + 1, k + 2), note="harfi: idgham of the name's final letter")
                elif merged is False and fin == "ن" and nxt is not None and NAME[nxt][0] in IKHFA_LETTERS:
                    e.add(Rule.IKHFA, (k, k + 1), note="harfi: noon of the name before the next name")
            if c == "ع" and nxt is not None and NAME[nxt][0] in IKHFA_LETTERS:
                e.add(Rule.IKHFA, (k, k + 1), note="harfi: noon of عين before the next name")
    return handled
