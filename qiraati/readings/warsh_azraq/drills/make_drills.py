import sys, json, unicodedata
sys.stdout.reconfigure(encoding="utf-8")
src, out = sys.argv[1], sys.argv[2]
rows = json.load(open(src, encoding="utf-8-sig"))
text = {(int(r["sura_no"]), int(r["aya_no"])): r["aya_text"] for r in rows}
MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ؤ": "و", "ئ": "ي", "ى": "ي", "ے": "ي", "ء": None})
def skel(t): return "".join(c for c in t if unicodedata.category(c) not in ("Mn", "Me", "Lm", "Nd")).translate(MAP)
def focus(s, a, needle):
    words = [w for w in text[(s, a)].replace("\u00a0", " ").split() if skel(w)]
    n = len(needle.split())
    for i in range(len(words) - n + 1):
        if needle in " ".join(skel(w) for w in words[i:i + n]):
            return " ".join(words[i:i + n])
    raise SystemExit(f"{s}:{a}: {needle!r} not found")
D = [  # warsh ref, hafs ref, skeleton of focus, features (rule ids), note
 ((1, 3), "1:4", "ملك", ["word_integrity"], "Nafi': مَلِكِ (Hafs: مَالِكِ); a word_integrity drill"),
 ((1, 5), "1:6", "الصرط", ["tafkheem"], "ra heavy before an isti'la letter (exception to tarqiq)"),
 ((2, 2), "2:3", "يومنون", ["ibdal"], "ibdal of hamza sakina: يُومِنُونَ"),
 ((2, 2), "2:3", "الصلوة", ["warsh.lam_taghliz"], "lam after sad with fatha: taghliz"),
 ((2, 3), "2:4", "بما انزل", ["madd_monfasel"], "munfasil 6"),
 ((2, 3), "2:4", "وبالاخرة", ["warsh.naql", "madd_badal"], "naql on lam al-ta'rif + badal"),
 ((2, 5), "2:6", "عليهم انذرتهم", ["warsh.silat_mim_jam", "tasheel"], "silat mim al-jam' before hamza (6) + two hamzas in one word"),
 ((2, 8), "2:9", "امنوا", ["madd_badal"], "badal: qasr / tawassut / ishba', one choice per sitting"),
 ((2, 10), "2:11", "الارض", ["warsh.naql"], "naql into lam al-ta'rif: اِ۬لَارْضِ"),
 ((2, 18), "2:19", "السما", ["madd_muttasil"], "muttasil 6"),
 ((2, 19), "2:20", "شي", ["madd_leen"], "leen mahmooz (shay')"),
 ((2, 19), "2:20", "وابصرهم", ["warsh.taqlil"], "taqlil of alif before ra with kasra"),
 ((2, 39), "2:40", "اسرايل", ["madd_badal"], "badal exception: إسرائيل (no lengthening)"),
 ((2, 50), "2:51", "موسي", ["warsh.taqlil"], "dhawat al-ya (fath / taqlil)"),
 ((2, 52), "2:53", "واذ اتينا موسي", ["warsh.naql", "madd_badal", "warsh.taqlil"], "naql + badal + موسى in wasl (badal/taqlil combinations)"),
 ((2, 58), "2:59", "ظلموا", ["warsh.lam_taghliz"], "lam after zha: taghliz"),
 ((2, 123), "2:124", "ابرهيم", ["tafkheem"], "ra exception: foreign name, heavy"),
 ((2, 179), "2:180", "خيرا", ["tarqeeq"], "ra light after ya sakina"),
 ((2, 184), "2:185", "القران", ["madd_badal"], "badal exception: sakin sahih before the hamza"),
 ((2, 201), "2:203", "اتقي", ["warsh.taqlil"], "dhawat al-ya"),
 ((2, 223), "2:225", "يواخذكم", ["madd_badal"], "badal exception: يؤاخذ"),
 ((2, 229), "2:231", "ضرارا", ["tafkheem"], "repeated ra: heavy"),
 ((2, 231), "2:233", "فصالا", ["warsh.lam_taghliz"], "lam taghliz with an alif between: both readings"),
 ((3, 16), "3:16", "عذاب النار", ["warsh.taqlil"], "taqlil of alif before ra with kasra"),
 ((3, 145), "3:145", "موجلا", ["ibdal"], "ibdal of hamza with fatha after damma: مُّوَ۬جَّلا"),
 ((4, 57), "4:58", "بصيرا", ["tarqeeq"], "ra light"),
 ((4, 115), "4:116", "فقد ضل", ["idgham_mutaqaribain"], "Warsh idgham of dal into dad (verify the rule id)"),
 ((10, 51), "10:51", "الن وقد", ["madd_badal"], "badal exception: آلآن (verify the allowed set)"),
 ((10, 91), "10:91", "الن وقد", ["madd_badal"], "badal exception: آلآن (verify the allowed set)"),
 ((11, 40), "11:40", "جا امرنا", ["tasheel", "ibdal"], "two hamzas across words"),
 ((20, 1), "20:1", "طه", ["imalah"], "imala kubra of ha (Madani count: طه is not its own ayah)"),
 ((20, 85), "20:86", "افطال", ["warsh.lam_taghliz"], "lam taghliz with an alif between: both readings"),
 ((23, 1), "23:1", "قد افلح", ["warsh.naql"], "naql across words: قَدَ اَفْلَحَ"),
 ((53, 49), "53:50", "عادا الاولي", ["warsh.naql", "madd_badal"], "عاداً الأولى: naql + idgham + badal exception"),
 ((91, 1), "91:1", "وضحيها", ["warsh.taqlil"], "verse-end in sura 91: no taqlil mark in the KFGQPC dabt (reviewer: allowed set)"),
 ((91, 2), "91:2", "تليها", ["warsh.taqlil"], "verse-end in sura 91 (reviewer: allowed set)"),
 ((97, 5), "97:5", "مطلع", ["warsh.lam_taghliz"], "lam after ta: taghliz"),
]
items = []
for n, ((s, a), hafs, needle, feats, note) in enumerate(D, 1):
    items.append({"id": f"wd{n:02d}", "warsh_ref": f"{s}:{a}", "hafs_ref": hafs, "focus": focus(s, a, needle),
                  "features": feats, "note": note, "reviewer_status": "pending", "reviewer": None, "signed_on": None})
doc = {"reading": "warsh_azraq", "numbering": "Madani (as in the KFGQPC Warsh text); hafs_ref is for orientation only",
       "text_sha256": "f05d0dc652fd46b38563cacb13242f76f80db4cc64d25873da0bce157253872f",
       "status": "UNSIGNED: every item awaits reviewer sign-off (reading, allowed set, and focus span)",
       "items": items}
open(out, "w", encoding="utf-8", newline="\n").write(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
print(len(items), "items,", len({i["warsh_ref"] for i in items}), "distinct ayat")
for i in items: print(i["id"], i["warsh_ref"], i["focus"], i["features"])
