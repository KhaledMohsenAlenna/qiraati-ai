"""Ahkam catalog for the product surface: every rule a reading can report (the 44 Hafs core rules and the reading
rules of Warsh and Shu'bah), with its Arabic and English names, its family (the Ahkam groups a teacher uses), a
one-line description and a corrective tip in both languages, and readable labels for the alternatives Stage 2
scores (ikhfa / izhar, naql / tahqiq, ...).

Wording is instructional, not a ruling: it states what the reading expects, as the profiles and taggers encode it.
Values a reviewer must still sign are marked (verify) in the profiles and plugins, not here."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

CATEGORIES = {  # key -> (Arabic, English), in teaching order
    "noon": ("أحكام النون الساكنة والتنوين", "Noon sakinah & tanween"),
    "meem": ("أحكام الميم الساكنة", "Meem sakinah"),
    "ghunnah": ("الغنّة", "Ghunnah"),
    "madd": ("المدود", "Elongation (madd)"),
    "qalqalah": ("القلقلة", "Qalqalah"),
    "tafkheem": ("التفخيم والترقيق", "Heavy & light letters"),
    "idgham": ("الإدغام واللامات", "Assimilation (idgham) & lam"),
    "hamz": ("الهمز: النقل والتسهيل والإبدال", "Hamzah: naql, tasheel, ibdal"),
    "imalah": ("الإمالة والتقليل", "Imalah & taqlil"),
    "waqf": ("الوقف والسكت", "Stopping & sakt"),
    "farsh": ("فرش الحروف", "Word-level variants (farsh)"),
}


@dataclass(frozen=True)
class Hukm:
    rule: str
    name_ar: str
    name_en: str
    category: str
    desc_ar: str
    desc_en: str
    tip_ar: str
    tip_en: str

    def to_dict(self) -> dict:
        c = CATEGORIES[self.category]
        return {"rule": self.rule, "name_ar": self.name_ar, "name_en": self.name_en, "category": self.category,
                "category_ar": c[0], "category_en": c[1], "desc_ar": self.desc_ar, "desc_en": self.desc_en,
                "tip_ar": self.tip_ar, "tip_en": self.tip_en}


_MADD_TIP_AR = "اضبط زمن المدّ بعدد الحركات المطلوب، وحافظ على تساوي المدّ في نظائره."
_MADD_TIP_EN = "Hold the vowel for the required number of counts, and keep the same length for every madd of this kind."

_H = [
    # ---- madd
    Hukm("madd_tabii", "المدّ الطبيعي", "Natural madd (tabi'i)", "madd",
         "حرف مدّ لا يليه همز ولا سكون، يُمدّ حركتين.", "A madd letter not followed by hamzah or sukun: 2 counts.",
         "مدّ حركتين فقط دون زيادة ولا نقص.", "Exactly 2 counts — neither clipped nor stretched."),
    Hukm("madd_badal", "مدّ البدل", "Madd al-badal", "madd",
         "همز يليه حرف مدّ في الكلمة (ءَامَنُوا).", "A hamzah followed by a madd letter in the word (ءَامَنُوا).",
         "حفص وشعبة: حركتان. ورش: قصر أو توسط أو إشباع، ووجهٌ واحد في المجلس.",
         "Hafs & Shu'bah: 2 counts. Warsh: 2, 4 or 6 — pick one length and keep it for the whole sitting."),
    Hukm("madd_iwad", "مدّ العِوَض", "Madd al-'iwad", "madd",
         "الوقف على تنوين الفتح بألف.", "Stopping on tanween fath: it becomes an alif.",
         "عند الوقف أبدل التنوين ألفًا تُمدّ حركتين.", "At a stop, replace the tanween with an alif of 2 counts."),
    Hukm("madd_silah_sughra", "مدّ الصلة الصغرى", "Minor silah", "madd",
         "هاء الضمير بين متحركين ولا همز بعدها.", "The pronoun ha between two voweled letters, no hamzah after.",
         "صِل الهاء بواو أو ياء مدّية حركتين.", "Join the ha with a 2-count waw / ya."),
    Hukm("madd_silah_kubra", "مدّ الصلة الكبرى", "Major silah", "madd",
         "صلة هاء الضمير وبعدها همزة قطع.", "Silah of the pronoun ha before a hamzat al-qat'.",
         "تُمدّ كالمنفصل: ٤–٥ لحفص وشعبة، و٦ لورش.", "Lengthen like the munfasil: 4–5 (Hafs, Shu'bah), 6 (Warsh)."),
    Hukm("madd_monfasel", "المدّ المنفصل", "Separated madd (munfasil)", "madd",
         "حرف مدّ آخر الكلمة والهمز أول التي تليها.", "Madd letter ending a word, hamzah starting the next.",
         "حفص وشعبة: توسط ٤ (أو ٥). ورش: إشباع ٦.", "Hafs & Shu'bah: 4 (or 5) counts. Warsh: 6 counts."),
    Hukm("madd_muttasil", "المدّ المتّصل", "Joined madd (muttasil)", "madd",
         "حرف مدّ بعده همز في الكلمة نفسها.", "Madd letter followed by hamzah in the same word.",
         "واجب المدّ: ٤–٥ لحفص وشعبة (و٦ عند الوقف جائز)، و٦ لورش.",
         "Obligatory: 4–5 counts for Hafs & Shu'bah (6 allowed at a stop), 6 for Warsh."),
    Hukm("madd_aared", "المدّ العارض للسكون", "Madd 'arid lil-sukun", "madd",
         "حرف مدّ بعده حرف سُكّن للوقف.", "Madd letter before a letter made sakin by the stop.",
         "عند الوقف: قصر ٢ أو توسط ٤ أو إشباع ٦، والتزم وجهًا واحدًا.",
         "At a stop: 2, 4 or 6 counts — keep one choice throughout."),
    Hukm("madd_leen", "مدّ اللين", "Leen madd", "madd",
         "واو أو ياء ساكنة بعد فتح، يليها سكون عارض للوقف.", "Sakin waw / ya after fatha before a stop.",
         "٢ أو ٤ أو ٦ عند الوقف، ولا يزيد على العارض.", "2, 4 or 6 at a stop, never longer than the 'arid."),
    Hukm("madd_lazim_kalimi_muthaqqal", "المدّ اللازم الكلمي المثقّل", "Necessary madd, word, heavy", "madd",
         "حرف مدّ بعده حرف مشدّد في الكلمة (الضّآلّين).", "Madd letter before a doubled letter (ٱلضَّآلِّينَ).",
         "يُمدّ ستّ حركات لزومًا.", "Always 6 counts."),
    Hukm("madd_lazim_kalimi_mukhaffaf", "المدّ اللازم الكلمي المخفّف", "Necessary madd, word, light", "madd",
         "حرف مدّ بعده سكون أصلي (ءَآلْـَٔـٰنَ).", "Madd letter before an original sukun (ءَآلْـَٔـٰنَ).",
         "يُمدّ ستّ حركات.", "6 counts."),
    Hukm("madd_lazim_harfi_muthaqqal", "المدّ اللازم الحرفي المثقّل", "Necessary madd, letter, heavy", "madd",
         "حرف مقطّع ثلاثي أُدغم آخره (لٓمٓ في الٓمٓ).", "A muqatta'at letter name merged into the next (لام in الم).",
         "ستّ حركات مع إظهار الإدغام والغنّة.", "6 counts, with the merge and its ghunnah."),
    Hukm("madd_lazim_harfi_mukhaffaf", "المدّ اللازم الحرفي المخفّف", "Necessary madd, letter, light", "madd",
         "حرف مقطّع ثلاثي لم يُدغم (صٓ ، قٓ).", "A three-letter muqatta'at name not merged (صٓ ، قٓ).",
         "ستّ حركات.", "6 counts."),
    Hukm("madd_harfi_tabii", "المدّ الحرفي الطبيعي", "Natural letter madd", "madd",
         "حروف «حيّ طهر» في فواتح السور.", "The letters of حي طهر in the muqatta'at.",
         "حركتان فقط.", "2 counts only."),
    Hukm("madd_leen_harfi", "مدّ اللين الحرفي (عين)", "Leen letter madd ('ayn)", "madd",
         "العين في «كهيعص» و«حمعسق».", "The 'ayn of كهيعص and حمعسق.",
         "توسّط ٤ أو إشباع ٦.", "4 or 6 counts."),
    # ---- ghunnah
    Hukm("noon_moshaddadah", "النون المشدّدة", "Doubled noon", "ghunnah",
         "نون مشدّدة: غنّة كاملة.", "A doubled noon carries a full ghunnah.",
         "أظهر الغنّة من الخيشوم بمقدار حركتين.", "Sound the nasal ghunnah from the nose for about 2 counts."),
    Hukm("meem_moshaddadah", "الميم المشدّدة", "Doubled meem", "ghunnah",
         "ميم مشدّدة: غنّة كاملة.", "A doubled meem carries a full ghunnah.",
         "أطبق الشفتين مع غنّة حركتين.", "Close the lips and hold the ghunnah for about 2 counts."),
    # ---- noon sakinah & tanween
    Hukm("izhar_halqi", "الإظهار الحلقي", "Throat clarity (izhar halqi)", "noon",
         "نون ساكنة أو تنوين قبل حرف حلقي (ء هـ ع ح غ خ).", "Noon / tanween before a throat letter.",
         "انطق النون واضحة دون غنّة زائدة.", "Pronounce the noon clearly, without extra nasalisation."),
    Hukm("idgham_bighunnah", "الإدغام بغنّة", "Merging with ghunnah", "noon",
         "نون ساكنة أو تنوين قبل (ي ن م و).", "Noon / tanween before ي ن م و.",
         "أدخل النون في الحرف التالي مع غنّة حركتين.", "Merge the noon into the next letter with a 2-count ghunnah."),
    Hukm("idgham_bila_ghunnah", "الإدغام بلا غنّة", "Merging without ghunnah", "noon",
         "نون ساكنة أو تنوين قبل اللام أو الراء.", "Noon / tanween before ل or ر.",
         "أدغم إدغامًا كاملًا بلا غنّة.", "Merge completely, with no ghunnah."),
    Hukm("iqlab", "الإقلاب", "Conversion (iqlab)", "noon",
         "نون ساكنة أو تنوين قبل الباء.", "Noon / tanween before ب.",
         "اقلب النون ميمًا مخفاة مع غنّة، ولا تُطبق الشفتين بقوة.",
         "Turn the noon into a hidden meem with ghunnah; do not press the lips hard."),
    Hukm("ikhfa", "الإخفاء الحقيقي", "Concealment (ikhfa)", "noon",
         "نون ساكنة أو تنوين قبل أحد الحروف الخمسة عشر.", "Noon / tanween before one of the 15 ikhfa letters.",
         "أخفِ النون بين الإظهار والإدغام مع غنّة، ولا تنطقها نونًا صريحة.",
         "Hide the noon between clarity and merging, with ghunnah — never a plain 'n'."),
    # ---- meem sakinah
    Hukm("ikhfa_shafawi", "الإخفاء الشفوي", "Labial concealment", "meem",
         "ميم ساكنة قبل الباء.", "Sakin meem before ب.",
         "أخفِ الميم مع غنّة، وقارب الشفتين دون إطباق شديد.", "Hide the meem with ghunnah; lips lightly together."),
    Hukm("idgham_shafawi", "الإدغام الشفوي", "Labial merging", "meem",
         "ميم ساكنة قبل ميم.", "Sakin meem before meem.",
         "أدغم الميمين مع غنّة حركتين.", "Merge the two meems with a 2-count ghunnah."),
    Hukm("izhar_shafawi", "الإظهار الشفوي", "Labial clarity", "meem",
         "ميم ساكنة قبل غير الميم والباء.", "Sakin meem before any letter but م / ب.",
         "أظهر الميم، واحذر إخفاءها خاصة قبل الواو والفاء.", "Keep the meem clear, especially before و and ف."),
    # ---- qalqalah
    Hukm("qalqala_sughra", "القلقلة الصغرى", "Minor qalqalah", "qalqalah",
         "حرف (قطب جد) ساكن وسط الكلمة.", "A sakin قطب جد letter mid-word.",
         "اقرع الحرف بنبرة خفيفة دون أن تحرّكه.", "Give a light bounce on release — do not add a vowel."),
    Hukm("qalqala_kubra", "القلقلة الكبرى", "Major qalqalah", "qalqalah",
         "حرف (قطب جد) ساكن للوقف.", "A قطب جد letter made sakin by the stop.",
         "أظهر النبرة بوضوح عند الوقف دون إضافة حركة.", "Clear bounce at the stop, without a vowel after it."),
    Hukm("qalqala_akbar", "القلقلة الأكبر", "Strongest qalqalah", "qalqalah",
         "حرف قلقلة مشدّد موقوف عليه (ٱلْحَقُّ).", "A doubled qalqalah letter at a stop (ٱلْحَقُّ).",
         "احبس الحرف قليلًا ثم أطلقه بنبرة قوية.", "Hold the closure briefly, then a strong release."),
    Hukm("tashdeed", "التشديد", "Gemination (shaddah)", "idgham",
         "حرف مشدّد = حرفان أولهما ساكن.", "A doubled letter = two letters, the first sakin.",
         "أعطِ الحرف المشدّد زمنه كاملًا.", "Give the doubled letter its full double length."),
    # ---- idgham & lam
    Hukm("idgham_mutamathilain", "إدغام المتماثلين", "Merging identical letters", "idgham",
         "حرفان متماثلان أولهما ساكن.", "Two identical letters, the first sakin.",
         "أدغم الأول في الثاني فيصيران حرفًا مشدّدًا.", "Merge them into one doubled letter."),
    Hukm("idgham_mutajanisain", "إدغام المتجانسين", "Merging same-articulation letters", "idgham",
         "حرفان اتّحدا مخرجًا واختلفا صفة (قد تبيّن).", "Same articulation point, different qualities.",
         "أدغم الأول في الثاني (مع إبقاء الإطباق في بسطتَ).", "Merge the first into the second (keep the itbaq in بَسَطتَ)."),
    Hukm("idgham_mutaqaribain", "إدغام المتقاربين", "Merging close letters", "idgham",
         "حرفان تقاربا مخرجًا (قل ربّ).", "Close articulation points (قُل رَّبِّ).",
         "أدغم اللام في الراء إدغامًا كاملًا.", "Merge fully (the lam into the ra)."),
    Hukm("lam_shamsiya", "اللام الشمسية", "Sun lam", "idgham",
         "لام التعريف قبل حرف شمسي.", "The article's lam before a sun letter.",
         "لا تنطق اللام، وشدّد الحرف الذي بعدها.", "Do not pronounce the lam; double the next letter."),
    Hukm("lam_qamariya", "اللام القمرية", "Moon lam", "idgham",
         "لام التعريف قبل حرف قمري.", "The article's lam before a moon letter.",
         "أظهر اللام ساكنة واضحة.", "Pronounce the lam clearly, sakin."),
    # ---- hamz
    Hukm("hamzat_wasl", "همزة الوصل", "Connecting hamzah", "hamz",
         "تثبت في الابتداء وتسقط في الوصل.", "Said when starting on it, dropped when joining.",
         "لا تنطقها عند الوصل، وابدأ بها بحركتها الصحيحة.", "Drop it when joining; start on it with the right vowel."),
    Hukm("tasheel", "التسهيل", "Easing (tasheel)", "hamz",
         "تسهيل الهمزة الثانية بين الهمزة والألف (ءَا۬عْجَمِيّ).", "Second hamzah eased between hamzah and alif.",
         "انطقها بين الهمزة والألف، لا همزة محقّقة ولا ألفًا خالصة.", "Between a hamzah and an alif — neither fully."),
    Hukm("ibdal", "الإبدال أو التسهيل", "Substitution or easing (ءآلذكرين)", "hamz",
         "همزة الوصل بعد همزة الاستفهام: تُبدل ألفًا ممدودة أو تُسهَّل.",
         "Hamzat al-wasl after the question hamzah: a long alif, or eased.",
         "إمّا مدّ ستّ حركات وإمّا تسهيل، وكلاهما صحيح.", "Either a 6-count alif or tasheel — both are valid."),
    # ---- imalah
    Hukm("imalah", "الإمالة", "Inclination (imalah)", "imalah",
         "إمالة الفتحة نحو الكسرة والألف نحو الياء (مَجْر۪ىٰهَا).", "Fatha inclined towards kasra (مَجْر۪ىٰهَا).",
         "أمِل الراء والألف إمالة كبرى.", "Incline the ra and alif fully towards 'e'."),
    # ---- tafkheem / tarqeeq
    Hukm("tafkheem", "التفخيم", "Heaviness (tafkheem)", "tafkheem",
         "تسمين الحرف: حروف الاستعلاء، والراء المفتوحة والمضمومة، ولام الجلالة بعد فتح أو ضم.",
         "Heavy letters: the isti'la letters, ra with fatha / damma, the Name's lam after fatha / damma.",
         "ارفع مؤخّر اللسان وفخّم الحرف.", "Raise the back of the tongue: a full, heavy sound."),
    Hukm("tarqeeq", "الترقيق", "Lightness (tarqeeq)", "tafkheem",
         "تنحيف الحرف: الراء المكسورة، ولام الجلالة بعد كسر.", "Light letters: ra with kasra, the Name's lam after kasra.",
         "انطقه خفيفًا مرقّقًا دون تسمين.", "Keep it thin and light, without heaviness."),
    # ---- waqf / sakt
    Hukm("iltiqaa_sakinain", "التقاء الساكنين", "Two sakins meeting", "waqf",
         "يُحرَّك الأول بالكسر أو يُحذف.", "The first is voweled with kasra, or dropped.",
         "احذف حرف المدّ قبل الساكن، أو حرّك التنوين بالكسر.", "Drop the madd letter before the sakin, or give the tanween a kasra."),
    Hukm("waqf_change", "أحكام الوقف", "Stopping forms", "waqf",
         "التاء المربوطة هاءً عند الوقف، وما يُكتب ولا يُقرأ.", "Ta marbuta becomes ha at a stop; letters written but not read.",
         "التزم صورة الوقف أو الوصل الصحيحة.", "Use the correct stop or join form."),
    Hukm("sakt", "السكت", "Brief pause (sakt)", "waqf",
         "سكتة لطيفة دون تنفّس في مواضع حفص الأربعة.", "A breathless pause at Hafs's four places.",
         "اقطع الصوت لحظة دون تنفّس ثم أكمل.", "Stop the voice briefly without breathing, then continue."),
    Hukm("ishmam", "الإشمام", "Lip-rounding (ishmam)", "waqf",
         "ضمّ الشفتين مع الإدغام في تَأْمَ۫نَّا (يُرى ولا يُسمع).", "Lip rounding in تَأْمَ۫نَّا: seen, not heard.",
         "ضمّ شفتيك مع الإدغام؛ لا يُقيَّم صوتيًا.", "Round the lips with the merge; not assessed from audio."),
    # ---- Warsh
    Hukm("warsh.naql", "النقل (ورش)", "Naql (Warsh)", "hamz",
         "نقل حركة الهمزة إلى الساكن قبلها وحذفها (قَدَ ا۟فْلَحَ).",
         "The hamzah's vowel moves to the sakin before it and the hamzah drops (قَدَ ا۟فْلَحَ).",
         "لا تنطق الهمزة؛ حرّك الحرف الساكن بحركتها.", "Do not say the hamzah; give its vowel to the preceding sakin."),
    Hukm("warsh.ibdal", "إبدال الهمز (ورش)", "Hamzah substitution (Warsh)", "hamz",
         "إبدال الهمزة الساكنة (فاء الكلمة) حرف مدّ (يُومِنُونَ).", "A sakin hamzah becomes a madd letter (يُومِنُونَ).",
         "انطقها حرف مدّ بلا همز.", "Say a madd letter, no glottal stop."),
    Hukm("warsh.hamzatain", "الهمزتان (ورش)", "Two hamzahs (Warsh)", "hamz",
         "تسهيل الثانية أو إبدالها مدًّا.", "The second is eased (tashil) or replaced by a madd.",
         "سهّل الثانية أو أبدلها ألفًا ممدودة.", "Ease the second hamzah or turn it into a long alif."),
    Hukm("warsh.silat_mim_jam", "صلة ميم الجمع (ورش)", "Silah of the plural meem (Warsh)", "madd",
         "صلة ميم الجمع بواو قبل همزة القطع.", "The plural meem joined with a waw before hamzat al-qat'.",
         "صِل الميم بواو ممدودة ستّ حركات.", "Join the meem with a 6-count waw."),
    Hukm("warsh.leen_mahmuz", "مدّ اللين المهموز (ورش)", "Leen before hamzah (Warsh)", "madd",
         "واو أو ياء ساكنة بعد فتح قبل همز (شَيْءٍ).", "Sakin waw / ya after fatha before hamzah (شَيْءٍ).",
         "توسّط ٤ أو إشباع ٦.", "4 or 6 counts."),
    Hukm("warsh.lam_taghliz", "تغليظ اللام (ورش)", "Heavy lam (Warsh)", "tafkheem",
         "تغليظ اللام المفتوحة بعد ص ط ظ مفتوحة أو ساكنة (ٱلصَّلَوٰة).",
         "A lam with fatha after ص ط ظ (open or sakin) is made heavy (ٱلصَّلَوٰة).",
         "فخّم اللام تفخيمًا واضحًا.", "Make the lam clearly heavy."),
    Hukm("warsh.ra", "ترقيق الراء (ورش)", "Ra lightening (Warsh)", "tafkheem",
         "ترقيق الراء المفتوحة والمضمومة بعد كسر لازم أو ياء ساكنة (خَبِيرًا).",
         "Ra with fatha / damma is light after a fixed kasra or sakin ya (خَبِيرًا).",
         "رقّق الراء في مواضع الترقيق عند ورش.", "Keep the ra light where Warsh lightens it."),
    Hukm("warsh.taqlil", "التقليل والإمالة (ورش)", "Taqlil (Warsh)", "imalah",
         "الإمالة الصغرى بين الفتح والإمالة (موسى، النار).", "Minor inclination between fath and imalah.",
         "أمِل الفتحة إمالة صغرى بين الفتح والكسر.", "Incline slightly — halfway between 'a' and 'e'."),
    Hukm("warsh.idgham_farshi", "إدغام ورش", "Warsh's idgham", "idgham",
         "مواضع أدغمها ورش (فَقَد ضَّلَّ).", "Places Warsh merges (فَقَد ضَّلَّ).",
         "أدغم الحرف الأول في الثاني.", "Merge the first letter into the second."),
    # ---- Shu'bah
    Hukm("shuba.farsh", "فرش الحروف (شعبة)", "Shu'bah's word variant", "farsh",
         "كلمة يقرؤها شعبة بغير ما يقرأ حفص (عَلَيْهِ ٱللَّهَ، مُجْرَاهَا).",
         "A word Shu'bah reads differently from Hafs (عَلَيْهِ ٱللَّهَ ، مُجْرَاهَا).",
         "اقرأ الكلمة على رواية شعبة كما هي مكتوبة في النص المعروض.", "Read the word as shown, in Shu'bah's form."),
    Hukm("shuba.idraj", "ترك السكت (شعبة)", "No sakt (Shu'bah)", "waqf",
         "لا سكت لشعبة في مواضع حفص؛ يُدغم في مَن رَّاقٍ وبَل رَّانَ.",
         "No sakt where Hafs pauses; merge in مَن رَّاقٍ and بَل رَّانَ.",
         "صِل دون سكت، وأدغم النون واللام في الراء.", "Join without the pause; merge the noon / lam into the ra."),
    Hukm("shuba.imala", "إمالة الحروف المقطّعة (شعبة)", "Imalah of letter names (Shu'bah)", "imalah",
         "إمالة أسماء بعض الحروف المقطّعة (الر، طه، يس، حم).", "Imalah of some letter names (الر ، طه ، يس ، حم).",
         "أمِل اسم الحرف إمالة كبرى.", "Incline the letter's name fully towards 'e'."),
]
CATALOG: dict[str, Hukm] = {h.rule: h for h in _H}

LABELS = {  # alternative labels Stage 2 scores -> (Arabic, English)
    "ikhfa": ("إخفاء", "ikhfa (hidden)"), "izhar": ("إظهار", "izhar (clear)"), "idgham": ("إدغام", "idgham (merged)"),
    "iqlab": ("إقلاب", "iqlab"), "no_ghunna": ("بلا غنّة", "no ghunnah"), "ghunna": ("بغنّة", "with ghunnah"),
    "ghunna_complete": ("غنّة كاملة", "full ghunnah"), "ghunna_partial": ("غنّة ناقصة", "partial ghunnah"),
    "qalqala": ("قلقلة", "qalqalah"), "qalqala_kubra": ("قلقلة كبرى", "major qalqalah"),
    "qalqala_akbar": ("قلقلة أكبر", "strongest qalqalah"), "none": ("بلا قلقلة", "no bounce"),
    "full_vowel": ("حركة كاملة", "a full vowel"), "doubled": ("مشدّد", "doubled"), "single": ("غير مشدّد", "single"),
    "canonical": ("الوجه الصحيح", "the correct form"), "pronounced_in_wasl": ("منطوقة في الوصل", "said while joining"),
    "kept_first": ("إبقاء الساكن الأول", "first sakin kept"), "waqf_form": ("صورة الوقف", "stop form"),
    "wasl_form": ("صورة الوصل", "join form"), "sakt": ("سكت", "sakt"), "wasl": ("وصل", "joined"),
    "tasheel": ("تسهيل", "tasheel"), "tahqeeq": ("تحقيق", "full hamzah"), "tahqiq": ("تحقيق", "full hamzah"),
    "imalah": ("إمالة", "imalah"), "imala": ("إمالة", "imalah"), "fath": ("فتح", "fath (no inclination)"),
    "ibdal": ("إبدال", "substitution"), "tafkheem": ("تفخيم", "heavy"), "tarqeeq": ("ترقيق", "light"),
    "tafkhim": ("تفخيم", "heavy"), "tarqiq": ("ترقيق", "light"), "taghliz": ("تغليظ", "heavy lam"),
    "naql": ("نقل", "naql"), "taqlil": ("تقليل", "taqlil"), "tashil": ("تسهيل", "tasheel"), "isqat": ("إسقاط", "dropped"),
    "shuba": ("رواية شعبة", "Shu'bah's form"), "hafs": ("رواية حفص", "Hafs's form"), "idraj": ("إدراج بلا سكت", "joined, no sakt"),
}


def hukm(rule) -> dict:
    """The catalog entry of a rule id (unknown ids get a neutral entry, never an error)."""
    key = getattr(rule, "value", str(rule))
    h = CATALOG.get(key)
    if h is None:
        return {"rule": key, "name_ar": key, "name_en": key.replace("_", " "), "category": "waqf",
                "category_ar": "", "category_en": "", "desc_ar": "", "desc_en": "", "tip_ar": "", "tip_en": ""}
    return h.to_dict()


def label(value, lang: str = "en") -> str:
    v = str(value)
    if v in LABELS:
        return LABELS[v][0 if lang == "ar" else 1]
    return v.replace("_", " ")


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _ar_digits(s: str) -> str:
    return s.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))


def _allowed(row: dict) -> list:
    raw = row.get("allowed")
    try:
        out = json.loads(raw) if isinstance(raw, str) else list(raw or [])
    except (TypeError, ValueError):
        out = []
    return [a for a in out if a is not True]


def expected_text(row: dict, lang: str = "en") -> str:
    """What the reading expects at this slot, in words."""
    allowed = _allowed(row)
    if str(row.get("measure")) == "duration":
        nums = sorted(int(a) for a in allowed if isinstance(a, (int, float)) or str(a).isdigit())
        if not nums:
            return ""
        s = " / ".join(str(n) for n in nums)
        return f"{_ar_digits(s)} حركات" if lang == "ar" else f"{s} counts"
    if allowed:
        return " / ".join(label(a, lang) for a in allowed)
    return ""


def recited_text(row: dict, lang: str = "en", madd_estimate=None) -> str:
    """What the audio suggests was said: a measured length for durations, else the most likely alternative among the
    hypotheses Stage 2 scored (dll_<label> are log-likelihood ratios to the canonical reading). Empty when unknown."""
    if str(row.get("measure")) == "duration":
        est = _num(madd_estimate(row)) if madd_estimate is not None else None
        if est is None:
            return ""
        s = f"≈{est:.1f}"
        return f"{_ar_digits(s)} حركات" if lang == "ar" else f"{s} counts"
    heard = row.get("heard_best")
    if isinstance(heard, str) and heard:
        return label(heard, lang)
    p = _num(row.get("p_canonical"))
    if str(row.get("measure")) == "sifa" and p is not None:      # heavy / light: the two sifa cues' posterior
        canon = "tafkheem" if str(row.get("rule")) == "tafkheem" else "tarqeeq"
        other = "tarqeeq" if canon == "tafkheem" else "tafkheem"
        return label(canon if p >= 0.5 else other, lang)
    alts = {k[4:]: _num(v) for k, v in row.items() if k.startswith("dll_") and _num(v) is not None}
    if not alts:
        return ""
    best, ll = max(alts.items(), key=lambda kv: kv[1])
    if ll <= 0:                                        # nothing beats the canonical (expected) reading
        allowed = _allowed(row)
        return label(allowed[0], lang) if allowed else ""
    return label(best, lang)


def reading_matrix() -> list[dict]:
    """Rule x reading: what each assessable reading allows (madd lengths), for the Ahkam reference table."""
    from .registry import assessable
    from tajweed_eval.rules import Rule
    specs = [s for s in assessable() if s.name in ("hafs_shatibiyya", "warsh_azraq", "shuba_shatibiyya")]
    rows = []
    for r in Rule:
        if not r.value.startswith("madd_"):
            continue
        h = hukm(r.value)
        row = {"rule": r.value, "name_ar": h["name_ar"], "name_en": h["name_en"]}
        for s in specs:
            vals = sorted(v for v in s.profile.allowed_for(r) if v is not True)
            row[s.name] = vals
        rows.append(row)
    return rows


__all__ = ["CATALOG", "CATEGORIES", "Hukm", "LABELS", "expected_text", "hukm", "label", "reading_matrix",
           "recited_text"]
