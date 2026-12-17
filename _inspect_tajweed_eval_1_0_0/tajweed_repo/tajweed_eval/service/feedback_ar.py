"""Arabic pedagogical feedback (M5): every flagged or hinted item says what was measured and what is wanted, in
plain classroom Arabic, e.g. «مددتَ نحو ٣ حركات، والمطلوب ٤ أو ٥». Wording to be reviewed by a qualified teacher
before launch (verify). gender: "m" (default) or "f" for the second-person verb forms."""
from __future__ import annotations

import json
import math

AR_DIGITS = str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫")


def ar_num(x) -> str:
    if isinstance(x, float) and not float(x).is_integer():
        return f"{x:.1f}".translate(AR_DIGITS)
    return str(int(x)).translate(AR_DIGITS)


def harakat(n, gen: bool = False) -> str:
    """'حركة واحدة' / 'حركتان' ('حركتين' after نحو) / '٣ حركات' / '١٫٥ حركة'."""
    if isinstance(n, float) and not float(n).is_integer():
        return f"{ar_num(n)} حركة"
    n = int(n)
    two = "حركتين" if gen else "حركتان"
    return {0: "لا شيء", 1: "حركة واحدة", 2: two}.get(n, f"{ar_num(n)} حركات" if n <= 10 else f"{ar_num(n)} حركة")


def harakat_list(ns) -> str:
    ns = sorted({int(n) for n in ns})
    if not ns:
        return ""
    if len(ns) == 1:
        return harakat(ns[0])
    return " أو ".join(ar_num(n) for n in ns) + " حركات" if all(n >= 3 for n in ns) else " أو ".join(harakat(n) for n in ns)


def _g(gender: str, m: str, f: str) -> str:
    return f if gender == "f" else m


def _num(row, k) -> float:
    try:
        v = float(row.get(k))
    except (TypeError, ValueError):
        return math.nan
    return v if math.isfinite(v) else math.nan


def _allowed(row) -> list:
    try:
        v = json.loads(row.get("allowed") or "[]")
    except (TypeError, ValueError):
        return []
    return sorted(x for x in v if isinstance(x, (int, float)) and not isinstance(x, bool))


def madd_estimate(row) -> float:
    """Length heard, in harakat (local tempo first)."""
    for k in ("ratio_voiced_local", "ratio_voiced", "ratio_bounded_local", "ratio_bounded"):
        r = _num(row, k)
        if math.isfinite(r):
            return r
    return math.nan


def madd_target(row, mode=None) -> list:
    """The lengths the judge measured against: the profile's allowed set, or its expected value where the judge's
    duration_target says 'expected' for this rule (qdat: aared against the moshaf's 4)."""
    from ..judge.scorers import resolve_mode
    if mode is not None and resolve_mode(mode, row.get("rule")) == "expected":
        try:
            return [int(json.loads(row.get("expected") or "null"))]
        except (TypeError, ValueError):
            pass
    return _allowed(row)


def measurement(row, duration_target=None) -> dict | None:
    """{value, unit, target, display_ar}: the one number the feedback quotes, or None."""
    rule = str(row.get("rule", ""))
    if rule.startswith("madd_"):
        r = madd_estimate(row)
        if not math.isfinite(r):
            return None
        est = max(1, int(round(r)))
        tgt = madd_target(row, duration_target)
        return {"value": round(r, 2), "rounded": est, "unit": "harakat", "target": tgt,
                "display_ar": f"نحو {harakat(est, True)}، والمطلوب {harakat_list(tgt)}" if tgt else f"نحو {harakat(est, True)}"}
    if rule in ("noon_moshaddadah", "meem_moshaddadah"):
        r = _num(row, "run_ratio")
        if math.isfinite(r):
            est = max(0, int(round(r)))
            return {"value": round(r, 2), "rounded": est, "unit": "harakat", "target": [2],
                    "display_ar": f"غنّة نحو {harakat(est, True)}، والمطلوب حركتان"}
    if rule in ("ikhfa", "iqlab", "ikhfa_shafawi"):
        r = _num(row, "murmur_ratio")
        if not math.isfinite(r):
            r = _num(row, "run_ratio")
        if math.isfinite(r):
            est = max(0, int(round(r)))
            return {"value": round(r, 2), "rounded": est, "unit": "harakat", "target": [2],
                    "display_ar": f"غنّة نحو {harakat(est, True)}، والمطلوب حركتان"}
    if rule == "qalqala_akbar":
        r = _num(row, "closure_ratio")
        if math.isfinite(r):
            return {"value": round(r, 2), "rounded": round(r, 1), "unit": "harakat", "target": [1],
                    "display_ar": f"حبستَ الصوت نحو {harakat(round(r, 1), True)} قبل القلقلة، والمطلوب نحو حركة"}
    if rule == "tashdeed":
        r = _num(row, "ratio_bounded")
        if math.isfinite(r):
            return {"value": round(r, 2), "rounded": int(round(r)), "unit": "ratio", "target": [2], "display_ar": ""}
    return None


IDENTITY_FIX = {
    "izhar_halqi": ("أخفيتَ النون في «{w}»", "والصواب إظهارها لأن بعدها حرفًا حلقيًا"),
    "izhar_shafawi": ("أخفيتَ الميم في «{w}»", "والصواب إظهارها بإطباق الشفتين دون غنّة"),
    "idgham_bila_ghunnah": ("أظهرتَ النون في «{w}»", "والصواب إدغامها في الحرف الذي بعدها بلا غنّة"),
    "idgham_mutamathilain": ("فصلتَ الحرفين المتماثلين في «{w}»", "والصواب إدغام الأول في الثاني"),
    "idgham_mutajanisain": ("أظهرتَ الحرف الأول في «{w}»", "والصواب إدغامه في الحرف المجانس بعده"),
    "idgham_mutaqaribain": ("أظهرتَ الحرف الأول في «{w}»", "والصواب إدغامه في الحرف المقارب بعده"),
    "lam_shamsiya": ("نطقتَ اللام في «{w}»", "والصواب إدغامها في الحرف الشمسي بعدها"),
    "lam_qamariya": ("أدغمتَ اللام في «{w}»", "والصواب إظهارها لأن بعدها حرفًا قمريًا"),
    "hamzat_wasl": ("نطقتَ همزة الوصل في «{w}» وأنت واصل", "والصواب إسقاطها في الوصل"),
    "iltiqaa_sakinain": ("أبقيتَ الساكن الأول في «{w}»", "والصواب التخلّص من التقاء الساكنين كما في المصحف"),
    "waqf_change": ("قرأتَ «{w}» بغير ما يُقرأ به", "راجِع ما يُقرأ وصلًا ووقفًا وما يُكتب ولا يُقرأ"),
    "sakt": ("وصلتَ بعد «{w}»", "والصواب السكت سكتةً لطيفة بلا تنفّس عند حفص"),
    "tasheel": ("حقّقتَ الهمزة الثانية في «{w}»", "والصواب تسهيلها بين الهمزة والألف"),
    "imalah": ("فتحتَ الراء في «{w}»", "والصواب إمالتها نحو الكسر"),
    "ibdal": ("حقّقتَ همزة الوصل في «{w}»", "والصواب إبدالها ألفًا ممدودة ستّ حركات أو تسهيلها"),
    "tafkheem": ("رقّقتَ الحرف في «{w}»", "والصواب تفخيمه"),
    "tarqeeq": ("فخّمتَ الحرف في «{w}»", "والصواب ترقيقه"),
}


def feedback(row: dict, decision: str, gender: str = "m", duration_target=None, hint: str | None = None) -> str | None:
    """One sentence for a needs_correction or practice_hint item; None for anything else."""
    if decision not in ("needs_correction", "practice_hint"):
        return None
    rule, w = str(row.get("rule", "")), row.get("word_text", "")
    pre = "للتدريب: " if decision == "practice_hint" else ""
    if hint == "borderline_3h":
        return (f"{pre}مددتَ المنفصل في «{w}» نحو ٣ حركات، وهو قريبٌ من المطلوب؛ "
                f"اجعله ٤ أو ٥ حركات والتزمه في تلاوتك كلّها.").replace("مددتَ", _g(gender, "مددتَ", "مددتِ"))
    if hint == "inconsistent_length":
        return f"{pre}اجعل مقدار المدّ في «{w}» مثل نظيره في بقية تلاوتك (التسوية في المدود)."
    if rule.startswith("madd_"):
        m = measurement(row, duration_target)
        if m and m["target"]:
            verb = _g(gender, "مددتَ", "مددتِ")
            return f"{pre}{verb} في «{w}» نحو {harakat(m['rounded'], True)}، والمطلوب {harakat_list(m['target'])}."
        return f"{pre}راجِع مقدار المدّ في «{w}»."
    if rule in ("noon_moshaddadah", "meem_moshaddadah"):
        letter = "النون" if rule.startswith("noon") else "الميم"
        m = measurement(row)
        if m:
            return f"{pre}غنّة {letter} المشدّدة في «{w}» نحو {harakat(m['rounded'], True)}، والمطلوب حركتان كاملتان."
        return f"{pre}أكمِل غنّة {letter} المشدّدة في «{w}» بمقدار حركتين."
    if rule in ("ikhfa", "iqlab", "ikhfa_shafawi"):
        letter = "الميم" if rule == "ikhfa_shafawi" else "النون"
        if _num(row, "heard_plain") == 1:
            verb = _g(gender, "أظهرتَ", "أظهرتِ")
            act = "قلبها ميمًا مخفاة" if rule == "iqlab" else "إخفاؤها"
            return f"{pre}{verb} {letter} في «{w}»، والصواب {act} مع غنّة بمقدار حركتين."
        m = measurement(row)
        if m:
            return f"{pre}غنّة الإخفاء في «{w}» نحو {harakat(m['rounded'], True)}، والمطلوب حركتان."
        return f"{pre}أكمِل الغنّة في «{w}» بمقدار حركتين."
    if rule in ("idgham_bighunnah", "idgham_shafawi"):
        return f"{pre}أدغِم في «{w}» مع غنّة بمقدار حركتين."
    if rule in ("qalqala_sughra", "qalqala_kubra"):
        if str(row.get("joint_best", "")) == "full_vowel" or _num(row, "dll_full_vowel") > _num(row, "dll_none"):
            verb = _g(gender, "حرّكتَ", "حرّكتِ")
            return f"{pre}{verb} الحرف الساكن في «{w}» بحركة كاملة، والمطلوب قلقلة خفيفة بلا حركة."
        verb = _g(gender, "لم تُقلقل", "لم تُقلقلي")
        return f"{pre}{verb} الحرف الساكن في «{w}»، والمطلوب نبرة واضحة عند خروجه."
    if rule == "qalqala_akbar":
        m = measurement(row)
        if m:
            return f"{pre}{m['display_ar']} في «{w}»."
        return f"{pre}احبس الصوت على الحرف المشدّد في «{w}» ثم أطلِقه بقلقلة."
    if rule == "tashdeed":
        return f"{pre}شدِّد الحرف في «{w}»: احبس الصوت عليه قدر حرفين."
    if rule in IDENTITY_FIX:
        a, b = IDENTITY_FIX[rule]
        a = a.format(w=w)
        if gender == "f":
            a = a.replace("تَ ", "تِ ", 1)
        return f"{pre}{a}، {b}."
    return None


def word_feedback(item: dict, gender: str = "m") -> str:
    """Word-level message for a lahn jali (integrity) flag: never phrased as a tajweed mark."""
    w = item.get("word_text") or item.get("word", "")
    kind = item.get("kind", "")
    verb = {"insertion": _g(gender, "كرّرتَ أو زدتَ", "كرّرتِ أو زدتِ"),
            "deletion": _g(gender, "أسقطتَ", "أسقطتِ"),
            "substitution": _g(gender, "أبدلتَ حرفًا في", "أبدلتِ حرفًا في"),
            "haraka": _g(gender, "غيّرتَ حركةً في", "غيّرتِ حركةً في")}.get(kind, _g(gender, "قرأتَ", "قرأتِ"))
    tail = " شيئًا من" if kind == "deletion" else ""
    return f"يبدو أنك {verb}{tail} «{w}»؛ أعِد قراءة الكلمة كما هي في المصحف قبل تقييم أحكام التجويد فيها."
