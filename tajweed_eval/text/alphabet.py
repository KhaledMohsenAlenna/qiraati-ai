"""Uthmani (Tanzil) code points used by the text and rules layers."""

FATHA, DAMMA, KASRA = "َ", "ُ", "ِ"
TANWEEN_FATH, TANWEEN_DAMM, TANWEEN_KASR = "ً", "ٌ", "ٍ"
SHADDA, SUKUN = "ّ", "ْ"
MADDAH = "ٓ"            # madd sign: lengthening beyond 2 (monfasel, muttasil, lazim)
HAMZA_ABOVE = "ٔ"       # hamza written on a kasheeda
DAGGER_ALIF = "ٰ"       # superscript alif: a madd alif
HAMZAT_WASL = "ٱ"
SMALL_WAW, SMALL_YAA = "ۥ", "ۦ"   # silah of ha al-kinaya, small madd letters
SILENT = "۟"            # rounded zero: never pronounced
SILENT_IN_WASL = "۠"    # upright zero: pronounced only at a stop (e.g. أنا)
KASHEEDA = "ـ"
TASHEEL = "۬"           # tasheel sign: a softened hamza (41:44), never a madd letter
IMALA = "۪"             # imala sign (11:41)
ISHMAM = "۫"            # ishmam sign (12:11): lip rounding, not audible

VOWEL_OF = {FATHA: "a", DAMMA: "u", KASRA: "i", TANWEEN_FATH: "an", TANWEEN_DAMM: "un", TANWEEN_KASR: "in"}
HARAKAT = {FATHA, DAMMA, KASRA}
TANWEEN_VOWELS = {"an", "un", "in"}

# Pause, sajda and ayah marks: kept as metadata, never letters.
PAUSE_MARKS = {chr(c) for c in range(0x06D6, 0x06DC)} | {"۝", "۞", "۩"}

HAMZA_LETTERS = set("ءأإؤئ")
QALQALA_LETTERS = set("قطبجد")
THROAT_LETTERS = set("ءأإؤئهعحغخ")
IKHFA_LETTERS = set("صذثكجشقسدطزفتضظ")
IDGHAM_GHUNNA_LETTERS = set("ينمو")
IDGHAM_NO_GHUNNA_LETTERS = set("لر")
MADD_CHARS = {"ا", "و", "ي", "ى", DAGGER_ALIF, SMALL_WAW, SMALL_YAA}

# Boundary classes, by the sound that starts at the boundary.
PLOSIVES = set("قطبجدكتءأإؤئ")
SONORANTS = set("لرمن")
FRICATIVES = set("فثذسشصضظزحخعغه")
