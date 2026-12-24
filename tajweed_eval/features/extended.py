"""Features for the 19 extended rules (M1-M3), computed after the core slots so the core rows are untouched.

Identity rules (M2): each alternative is an edit of the reference phonemes inside the slot's span (or at its
insertion point when the canonical reading deletes the sound, e.g. hamzat al-wasl in wasl); its CTC likelihood
ratio to the canonical reading is `dll_<alt>`, and `p_canonical` is the posterior of the canonical reading among
them (tempered by DLL_TEMP: CTC ratios are overconfident).
Sifa rules (M3): tafkheem / tarqeeq from the model's tafkheem_or_taqeeq head plus the following vowel's F2 contrast
against the same speaker's vowels after plain consonants in the same clip (heavy letters lower F2); qalqala akbar
from the pre-burst closure in harakat and the burst cues."""
from __future__ import annotations

import numpy as np

from ..acoustic.ctc import log_likelihood_batch
from ..acoustic.measures import closure_ratio, vowel_f2
from ..acoustic.vocab import FATHA, FATHA_MOMALA, HAMZA_MOSAHALA, HARAKAT, KASRA, MADD_TOKENS, MEEM_MOKHFAH, \
    NOON_MOKHFAH, QALQALA, SAKT
from ..rules.types import Rule, Slot
from .extract import span_in_layer

DLL_TEMP = 3.0
HEAVY = set("خصضغطقظ")


def _insertion_point(ref, layer, units) -> int | None:
    """Phoneme index where a deleted unit would be said: start of the next surviving character's phonemes."""
    a, _ = ref.uthmani_span(units)
    for c in range(a - layer.char_offset, len(layer.mappings)):
        if c >= 0:
            s, e, deleted = layer.mappings[c]
            if not deleted and e > s:
                return s
    return len(layer.phonemes)


def identity_edits(slot: Slot, ref, layer) -> dict:
    """label -> (start, end, replacement). First entry = canonical (no-op). {} when the pattern is not found."""
    ph = layer.phonemes
    sp = span_in_layer(ref, layer, slot.units)
    r = slot.rule
    letter = ref.units[slot.units[0]].char
    if not isinstance(r, Rule):                          # a reading's own rule: only its registered hypotheses
        from .hypotheses import reading_edits
        return reading_edits(slot, ph, sp, ref.units[slot.units[1] - 1].vowel, letter)
    if r in (Rule.IZHAR_HALQI, Rule.IZHAR_SHAFAWI):
        if sp is None:
            return {}
        nasal, hidden = ("ن", NOON_MOKHFAH) if r == Rule.IZHAR_HALQI else ("م", MEEM_MOKHFAH)
        k = ph.rfind(nasal, sp[0], sp[1])
        return {} if k < 0 else {"izhar": (k, k + 1, nasal), "ikhfa": (k, k + 1, hidden * 2)}
    if r in (Rule.IDGHAM_BILA_GHUNNAH, Rule.IDGHAM_MUTAMATHILAIN, Rule.IDGHAM_MUTAJANISAIN, Rule.IDGHAM_MUTAQARIBAIN,
             Rule.LAM_SHAMSIYA):
        if sp is None:
            return {}
        seg = ph[sp[0]:sp[1]]
        nxt = ref.units[slot.units[1] - 1].char
        k = seg.find(nxt * 2)
        if k < 0:
            return {}
        s = sp[0] + k
        first = "ن" if r == Rule.IDGHAM_BILA_GHUNNAH else "ل" if r == Rule.LAM_SHAMSIYA else letter
        out = {"idgham": (s, s + 2, nxt * 2), "izhar": (s, s + 2, first + nxt)}
        if r == Rule.IDGHAM_BILA_GHUNNAH:
            out["ghunna"] = (s, s + 2, NOON_MOKHFAH + nxt)
        return out
    if r == Rule.LAM_QAMARIYA:
        if sp is None:
            return {}
        k = ph.find("ل", sp[0], sp[1])
        if k < 0 or k + 1 >= len(ph):
            return {}
        return {"izhar": (k, k + 2, ph[k:k + 2]), "idgham": (k, k + 2, ph[k + 1] * 2)}
    if r == Rule.HAMZAT_WASL:
        if sp is not None and ph[sp[0]:sp[0] + 1] == "ء":           # ibtida: said
            return {"canonical": (sp[0], sp[1], ph[sp[0]:sp[1]]), "pronounced_in_wasl": (sp[0], sp[1], "")}
        k = _insertion_point(ref, layer, slot.units)
        return {"canonical": (k, k, ""), "pronounced_in_wasl": (k, k, "ء" + FATHA)}
    if r == Rule.ILTIQAA_SAKINAIN:
        if "tahreek" in slot.note:
            if sp is None:
                return {}
            k = ph.find("ن" + KASRA, sp[0], min(len(ph), sp[1] + 2))
            return {} if k < 0 else {"canonical": (k, k + 2, "ن" + KASRA), "kept_first": (k, k + 2, "ن")}
        k = _insertion_point(ref, layer, slot.units)
        tok = {"ي": "ۦ", "ى": "ا", "و": "ۥ"}.get(letter, "ا")
        return {"canonical": (k, k, ""), "kept_first": (k, k, tok * 2)}
    if r == Rule.WAQF_CHANGE:
        if sp is None:                                             # written, not said
            k = _insertion_point(ref, layer, slot.units)
            return {"waqf_form": (k, k, ""), "wasl_form": (k, k, "اا")}
        seg = ph[sp[0]:sp[1]]
        if "ة" in slot.note or seg.endswith("ه"):
            k = sp[0] + max(seg.rfind("ه"), 0)
            return {"waqf_form": (k, k + 1, "ه"), "wasl_form": (k, k + 1, "ت")}
        return {"waqf_form": (sp[0], sp[1], seg), "wasl_form": (sp[0], sp[1], "")}
    if r == Rule.SAKT:
        k = ph.find(SAKT, sp[0] if sp else 0, (sp[1] + 2) if sp else len(ph)) if SAKT in ph else -1
        if k >= 0:
            return {"sakt": (k, k + 1, SAKT), "wasl": (k, k + 1, "")}
        return {}
    if r == Rule.TASHEEL:
        if sp is None:
            return {}
        k = ph.find(HAMZA_MOSAHALA, sp[0] - 1, sp[1] + 1)
        return {} if k < 0 else {"tasheel": (k, k + 1, HAMZA_MOSAHALA), "tahqeeq": (k, k + 1, "ء")}
    if r == Rule.IMALAH:
        if sp is None:
            return {}
        lo, hi = sp[0], min(len(ph), sp[1] + 4)
        seg = ph[lo:hi]
        if FATHA_MOMALA not in seg:
            return {}
        fath = seg.replace(FATHA_MOMALA, FATHA).replace("ـ", "ا")
        return {"imalah": (lo, hi, seg), "fath": (lo, hi, fath)}
    if r == Rule.IBDAL:
        if sp is None:
            return {}
        lo, hi = sp[0], min(len(ph), sp[1] + 6)
        seg = ph[lo:hi]
        j = seg.find("ا")
        if j < 0:
            return {}
        e = j
        while e < len(seg) and seg[e] == "ا":
            e += 1
        return {"ibdal": (lo + j, lo + e, "ا" * (e - j)), "tasheel": (lo + j, lo + e, HAMZA_MOSAHALA + FATHA),
                "tahqeeq": (lo + j, lo + e, "ء" + FATHA)}
    return {}


def _post(edits: dict, ll: dict) -> dict:
    labs = list(edits)
    d = np.array([0.0] + [ll.get(l, np.nan) for l in labs[1:]])
    if not np.isfinite(d[1:]).any():
        return {}
    z = np.where(np.isfinite(d), d / DLL_TEMP, -np.inf)
    p = np.exp(z - z.max()); p /= p.sum()
    out = {f"dll_{l}": float(d[i]) for i, l in enumerate(labs) if i}
    out["p_canonical"] = float(p[0])
    out["heard_best"] = labs[int(np.argmax(p))]
    return out


def _head(post, level, frames, pos_label=0) -> float:
    lp = post.heads.get(level); ids = post.vocab.sifa.get(level)
    if lp is None or ids is None or frames is None:
        return np.nan
    p = np.exp(lp[max(0, frames[0]):frames[1]])
    a, b = p[:, ids[0]].sum(), p[:, ids[1]].sum()
    low = post.vocab.sifa.get("tafkheem_low") if level == "tafkheem_or_taqeeq" else None
    if low is not None and low[0] < p.shape[1]:          # lowest-degree heaviness is heaviness, not lightness
        a = a + p[:, low[0]].sum()
    return float(a / (a + b)) if a + b > 0 else np.nan


def vowel_table(layer, al, sig) -> list[tuple[int, str, str, float]]:
    """(phoneme index of the vowel, vowel, consonant before it, F2) for every short vowel of the chunk."""
    ph = layer.phonemes
    out = []
    for k, c in enumerate(ph):
        if c in (FATHA, KASRA, "ُ") and k > 0:
            hs = al.hard_span(k, k)
            if hs is None:
                continue
            j = k + 1
            while j < len(ph) and ph[j] in MADD_TOKENS:            # a following madd belongs to the same vowel
                j += 1
            he = al.hard_span(k, j - 1) or hs
            out.append((k, c, ph[k - 1], vowel_f2(sig.wave, he[0] / al.fps, he[1] / al.fps)))
    return out


def f2_contrast(k_cons: int, ph: str, vowels: list) -> tuple[float, float]:
    """(F2 of the vowel after the consonant at k_cons, z against the same vowel after plain consonants)."""
    mine = next((f for k, v, c, f in vowels if k == k_cons + 1 or (k == k_cons + 2 and ph[k_cons + 1] == ph[k_cons])), np.nan)
    v = ph[k_cons + 1] if k_cons + 1 < len(ph) else ""
    base = np.array([f for k, vv, c, f in vowels if vv == v and c not in HEAVY and c not in "رل" and np.isfinite(f)])
    if not np.isfinite(mine) or len(base) < 2:
        return mine, np.nan
    med = float(np.median(base)); sd = 1.4826 * float(np.median(np.abs(base - med))) + 50.0
    return mine, (mine - med) / sd


def extended_features(ref, layer, slots: list[Slot], post, al, tempo, sig, core_rows: dict | None = None) -> dict:
    """slot id -> values dict for the extended slots. core_rows: core slot values by unit (for qalqala akbar)."""
    ph = layer.phonemes
    edits = {s.id: identity_edits(s, ref, layer) for s in slots}
    from ..features.hypotheses import apply_edits
    want, owner = [], []
    for sid, e in edits.items():
        for lab in list(e)[1:]:
            t = apply_edits(ph, [e[lab]])
            if t is not None:
                want.append(t); owner.append((sid, lab))
    ll: dict = {}
    seqs, keep = [], []
    for t, o in zip(want, owner):
        try:
            seqs.append(post.vocab.ids(t)); keep.append(o)
        except KeyError:
            ll.setdefault(o[0], {})[o[1]] = np.nan
    if seqs:
        vals = log_likelihood_batch(post.phonemes, seqs, post.vocab.blank)
        for (sid, lab), v in zip(keep, vals):
            ll.setdefault(sid, {})[lab] = float(v) - al.ll
    vowels = None
    out = {}
    for s in slots:
        v: dict = {"extended": True}
        e = edits[s.id]
        if e:
            v.update(_post(e, ll.get(s.id, {})))
        sp = span_in_layer(ref, layer, s.units)
        if s.rule in (Rule.TAFKHEEM, Rule.TARQEEQ) and sp is not None:
            hs = al.hard_span(sp[0], sp[1] - 1)
            v["tafkheem_frac"] = _head(post, "tafkheem_or_taqeeq", hs)
            if vowels is None:
                vowels = vowel_table(layer, al, sig)
            k = next((i for i in range(sp[0], sp[1]) if ph[i] not in HARAKAT and ph[i] not in MADD_TOKENS), sp[0])
            v["vowel_f2"], v["f2_contrast_z"] = f2_contrast(k, ph, vowels)
            heavy = s.rule == Rule.TAFKHEEM
            # canonical posterior from the two cues that exist (head; F2 z: heavy -> negative)
            cues = []
            if np.isfinite(v["tafkheem_frac"]):
                cues.append(v["tafkheem_frac"] if heavy else 1 - v["tafkheem_frac"])
            if np.isfinite(v["f2_contrast_z"]):
                z = -v["f2_contrast_z"] if heavy else v["f2_contrast_z"]
                cues.append(1 / (1 + np.exp(-1.5 * z)))
            v["p_canonical"] = float(np.mean(cues)) if cues else np.nan
        if s.rule == Rule.QALQALA_AKBAR:
            core = (core_rows or {}).get(s.units[0], {})
            for k in ("closure_ms", "burst_jump_db", "burst_peak_rel_noise_db", "release_ms", "qal_frac"):
                v[k] = core.get(k, np.nan)
            v["closure_ratio"] = closure_ratio(v["closure_ms"], tempo)
            q = v["qal_frac"]; cr = v["closure_ratio"]
            if np.isfinite(cr):
                p_hold = 1 / (1 + np.exp(-(cr - 0.6) / 0.15))          # (verify) ~1 harakah of held closure
                p_q = q if np.isfinite(q) else 0.5
                v["p_canonical"] = float(p_hold * p_q)
                v["heard_best"] = "qalqala_akbar" if p_hold >= 0.5 and p_q >= 0.5 else (
                    "qalqala_kubra" if p_q >= 0.5 else "none")
        out[s.id] = v
    return out
