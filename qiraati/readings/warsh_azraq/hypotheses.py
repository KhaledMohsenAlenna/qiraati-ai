"""Competing readings (hypotheses) for the Warsh rules that calibration tiers A and B will score, registered with the
core through `tajweed_eval.rules.dispatch.register_hypotheses` / `register_family`.

Each function gets the slot, the chunk's phoneme string (WarshPhonetizer output), the slot's phoneme span, and returns
{label: (start, end, replacement)} with the canonical (expected) reading first as a no-op. Stage 2 then measures the
likelihood of every alternative against the canonical one (`dll_<label>`) and, for durations, the canonical span's
length in harakat. Nothing here is a threshold: these are the questions the audio is asked, not the answers.

  tier A (duration)   warsh.silat_mim_jam   madd waw run, lengths 2 / 4 / 6       family 'madd'
                      warsh.leen_mahmuz     waw / ya run, 1 (qasr) / 4 / 6         family 'madd'
  tier B (presence)   warsh.naql            naql (as written) vs tahqiq (the hamza said, the receiver sakin)
                      warsh.ibdal           ibdal (as written) vs the hamza kept
  not registered      tier C (lam taghliz, ra, taqlil), warsh.hamzatain (tashil): deferred, so never scored
"""
from __future__ import annotations

from tajweed_eval.rules.dispatch import register_family, register_hypotheses

HARAKAT = {"َ", "ُ", "ِ"}
MADD = {"ا", "ۥ", "ۦ"}
SILAH_LENGTHS = (2, 4, 6)
LEEN_LENGTHS = (1, 4, 6)          # token counts: 1 = no lengthening (qasr), 4 / 6 = tawassut / ishba'


def _run(ph: str, a: int, b: int, chars) -> tuple[int, int, str] | None:
    """The longest run of one token from `chars` inside [a, b)."""
    best, i = None, a
    while i < b:
        if ph[i] in chars:
            j = i
            while j < b and ph[j] == ph[i]:
                j += 1
            if best is None or j - i > best[1] - best[0]:
                best = (i, j, ph[i])
            i = j
        else:
            i += 1
    return best


def _lengths(ph, span, chars, candidates) -> dict:
    run = _run(ph, span[0], span[1], chars)
    if run is None:
        return {}
    s, e, tok = run
    canon = e - s
    out = {f"len_{canon}": (s, e, tok * canon)}
    out.update({f"len_{n}": (s, e, tok * n) for n in candidates if n != canon})
    return out


def silat_mim_jam(slot, ph, span, unit_vowel=None, letter=None) -> dict:
    return _lengths(ph, span, {"ۥ"}, SILAH_LENGTHS)


def leen_mahmuz(slot, ph, span, unit_vowel=None, letter=None) -> dict:
    return _lengths(ph, span, {"و", "ي"}, LEEN_LENGTHS)


def naql(slot, ph, span, unit_vowel=None, letter=None) -> dict:
    """Only where naql is the expected reading (not at ibtida, where the hamza is said)."""
    if "naql" not in slot.allowed:
        return {}
    a, b = span
    t = ph[a:b]
    if len(t) < 2 or t[-1] not in HARAKAT:
        return {}
    return {"naql": (a, b, t), "tahqiq": (a, b, t[:-1] + "ء" + t[-1])}      # قَدَفلَحَ vs قَدءَفلَحَ


def ibdal(slot, ph, span, unit_vowel=None, letter=None) -> dict:
    a, b = span
    t = ph[a:b]
    if not t:
        return {}
    if set(t) <= MADD:                                   # يُۥۥمِنُ vs يُءمِنُ (hamza sakina)
        return {"ibdal": (a, b, t), "tahqiq": (a, b, "ء")}
    if len(t) >= 2 and t[-1] in HARAKAT:                 # مُوَججَ vs مُءَججَ (hamza with a vowel)
        return {"ibdal": (a, b, t), "tahqiq": (a, b, "ء" + t[1:])}
    return {}


HYPOTHESES = {"warsh.silat_mim_jam": silat_mim_jam, "warsh.leen_mahmuz": leen_mahmuz, "warsh.naql": naql,
              "warsh.ibdal": ibdal}
FAMILIES = {"warsh.silat_mim_jam": "madd", "warsh.leen_mahmuz": "madd"}


def register() -> None:
    """Register the Warsh hypotheses and scorer families with the core (idempotent)."""
    for rule_id, fn in HYPOTHESES.items():
        register_hypotheses(rule_id, fn)
    for rule_id, fam in FAMILIES.items():
        register_family(rule_id, fam)


__all__ = ["FAMILIES", "HYPOTHESES", "ibdal", "leen_mahmuz", "naql", "register", "silat_mim_jam"]
