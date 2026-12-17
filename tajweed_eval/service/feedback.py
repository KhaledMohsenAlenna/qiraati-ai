"""Arabic tajweed tips for slots flagged needs_correction (or ungraded practice hints): which rule, which word, and
which way to fix it, taken from the features that drove the score (e.g. a madd shorter or longer than allowed,
ghunna heard as plain ن, qalqala replaced by a full vowel). Short, specific, encouraging. Wording to be reviewed
by a qualified teacher before launch (verify)."""
from __future__ import annotations

import json
import math

NUM = {2: "حركتان", 4: "أربع حركات", 5: "خمس حركات", 6: "ستّ حركات"}


def _allowed(row) -> list:
    try:
        v = json.loads(row.get("allowed") or "[]")
    except (TypeError, ValueError):
        return []
    return sorted(x for x in v if isinstance(x, (int, float)) and not isinstance(x, bool))


def _num(row, k):
    try:
        v = float(row.get(k))
    except (TypeError, ValueError):
        return math.nan
    return v


def madd_direction(row) -> str | None:
    """'short' / 'long' relative to the nearest allowed length, from the local voiced ratio."""
    r = _num(row, "ratio_voiced_local")
    r = r if math.isfinite(r) else _num(row, "ratio_voiced")
    t = _allowed(row)
    if not t or not math.isfinite(r):
        return None
    near = min(t, key=lambda n: abs(r - n))
    return "short" if r < near else "long"


def _lengths(row) -> str:
    t = [n for n in _allowed(row) if n in NUM]
    return " أو ".join(NUM[n] for n in t) if t else ""


MADD_NAMES = {"madd_tabii": "المدّ الطبيعي", "madd_monfasel": "المدّ المنفصل", "madd_muttasil": "المدّ المتّصل",
              "madd_aared": "المدّ العارض للسكون", "madd_leen": "مدّ اللين", "madd_badal": "مدّ البدل",
              "madd_iwad": "مدّ العِوَض", "madd_silah_sughra": "مدّ الصلة الصغرى",
              "madd_silah_kubra": "مدّ الصلة الكبرى"}


def tip(row: dict) -> str | None:
    rule, w = str(row.get("rule", "")), row.get("word_text", "")
    if rule.startswith("madd_"):
        name = MADD_NAMES.get(rule, "المدّ")
        d, L = madd_direction(row), _lengths(row)
        if rule == "madd_aared":
            # judged against the reading's chosen length (the moshaf's expected value), not the whole allowed set
            try:
                E = int(json.loads(row.get("expected") or "null"))
            except (TypeError, ValueError):
                E = None
            if E in NUM:
                r = _num(row, "ratio_voiced_local")
                r = r if math.isfinite(r) else _num(row, "ratio_voiced")
                way = "أعطِ" if math.isfinite(r) and r < E else "لا تُطِل"
                return (f"{way} المدّ العارض عند الوقف على «{w}»: التزم {NUM[E]} في تلاوتك كلّها."
                        if way == "أعطِ" else f"لا تُطِل المدّ العارض عند الوقف على «{w}»: التزم {NUM[E]} في تلاوتك كلّها.")
            return f"عند الوقف على «{w}» اجعل {name} بقدرٍ ثابتٍ تلتزمه في تلاوتك ({L})."
        if d == "short":
            return f"أعطِ المدّ في «{w}» حقَّه: {name} {L}."
        if d == "long":
            return f"لا تُطِل المدّ في «{w}» أكثر من حقِّه: {name} {L}."
        return f"راجِع مقدار {name} في «{w}»: {L}."
    if rule == "ikhfa":
        if _num(row, "heard_plain") == 1:
            return f"أخفِ النون في «{w}» ولا تُظهرها: صوتٌ بين الإظهار والإدغام مع غُنّةٍ من الخيشوم."
        return f"أكمِل الغُنّة في إخفاء النون في «{w}» بقدر حركتين."
    if rule == "iqlab":
        return f"اقلب النون ميمًا مخفاةً مع الغُنّة في «{w}»."
    if rule == "idgham_bighunnah":
        return f"أدغِم النون في الحرف الذي بعدها في «{w}» مع الغُنّة."
    if rule == "ikhfa_shafawi":
        return f"أخفِ الميم الساكنة عند الباء في «{w}» مع الغُنّة."
    if rule == "idgham_shafawi":
        return f"أدغِم الميم في الميم في «{w}» مع الغُنّة."
    if rule in ("noon_moshaddadah", "meem_moshaddadah"):
        letter = "النون" if rule.startswith("noon") else "الميم"
        return f"أكمِل الغُنّة في {letter} المشدّدة في «{w}» بقدر حركتين."
    if rule.startswith("qalqala"):
        if str(row.get("joint_best", "")) == "full_vowel" or _num(row, "dll_full_vowel") > _num(row, "dll_none"):
            return f"القلقلة في «{w}» نبرةٌ خفيفة عند النطق بالحرف الساكن، فلا تُحرِّكه بحركةٍ كاملة."
        return f"أظهِر القلقلة في الحرف الساكن في «{w}»: اضبط مخرجه ثم أطلِقه بنبرةٍ واضحة."
    if rule == "tashdeed":
        return f"شدِّد الحرف في «{w}»: احبس الصوت عليه قليلًا قبل الانتقال."
    return None


def practice_hint(row: dict, hint: str) -> str | None:
    if hint == "likely_needs_correction":
        t = tip(row)
        return f"للتدريب: {t}" if t else None
    if hint == "likely_correct":
        return "للتدريب: يبدو صحيحًا."
    return None
