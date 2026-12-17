"""Golden expectations, Hafs via Shatibiyya, written by hand from the tajweed rules (to be signed off by a reviewer).
Each case: ayah, chunk words [first, last] read with a stop after `last`, expected (word, rule) slots, exactly.
Words are 0-based within the ayah. TASHDEED is listed wherever a letter carries shadda (other than ن and م)."""
from collections import Counter

T, BADAL, IWAD = "madd_tabii", "madd_badal", "madd_iwad"
MON, MUT, AAR, LEEN = "madd_monfasel", "madd_muttasil", "madd_aared", "madd_leen"
LZM_KM = "madd_lazim_kalimi_muthaqqal"
LH_MUTH, LH_MUKH = "madd_lazim_harfi_muthaqqal", "madd_lazim_harfi_mukhaffaf"
NOON_SH, MEEM_SH, IKHFA, IDGHAM, IQLAB = "noon_moshaddadah", "meem_moshaddadah", "ikhfa", "idgham_bighunnah", "iqlab"
IKHFA_SH, IDGHAM_SH = "ikhfa_shafawi", "idgham_shafawi"
QS, QK, SH = "qalqala_sughra", "qalqala_kubra", "tashdeed"


def C(*pairs):
    return Counter(pairs)


CASES = {
    # 1. 5:109 whole ayah, the qdat_bench span, and the two dynamic pauses
    "5:109 whole": ((5, 109), (0, 14), C(
        (1, QS), (2, SH), (2, T), (3, SH), (4, T), (5, T), (5, MON), (6, QS), (7, T), (7, T), (8, T),
        (10, MON), (11, NOON_SH), (12, IKHFA), (13, SH), (13, T), (14, AAR), (14, QK))),
    "5:109 qdat span": ((5, 109), (7, 14), C(
        (7, T), (7, T), (8, T), (10, MON), (11, NOON_SH), (12, IKHFA), (13, SH), (13, T), (14, AAR), (14, QK))),
    "5:109 stop after lana": ((5, 109), (7, 10), C((7, T), (7, T), (8, T), (10, T))),      # monfasel -> natural
    "5:109 restart at innaka": ((5, 109), (11, 14), C((11, NOON_SH), (12, IKHFA), (13, SH), (13, T), (14, AAR), (14, QK))),
    "5:109 stop after anta": ((5, 109), (7, 12), C((7, T), (7, T), (8, T), (10, MON), (11, NOON_SH), (12, IKHFA))),
    # 2. aared + qalqala kubra at a stop
    "85:20 muhit": ((85, 20), (0, 3), C(
        (0, SH), (0, T), (1, IDGHAM), (2, MUT), (2, IDGHAM_SH), (3, AAR), (3, QK))),
    "85:1 al-buruj": ((85, 1), (0, 2), C((0, SH), (0, MUT), (1, T), (2, AAR), (2, QK))),
    # 3. lazim kalimi muthaqqal + doubled lam + aared
    "1:7 ad-dallin": ((1, 7), (0, 8), C(
        (0, T), (1, SH), (1, T), (5, T), (8, SH), (8, LZM_KM), (8, SH), (8, AAR))),
    # 4. muttasil (and at a stop on the hamza), with a madd that is NOT aared (a letter intervenes)
    "86:1 as-sama": ((86, 1), (0, 1), C((0, SH), (0, MUT), (1, SH), (1, T), (1, QK))),
    "86:1 stop on as-sama": ((86, 1), (0, 0), C((0, SH), (0, MUT))),
    # 5 + 12. monfasel; long ayah with pauses (leen appears only when stopping on ilayka)
    "2:4 whole": ((2, 4), (0, 11), C(
        (0, SH), (0, T), (1, T), (2, MON), (3, IKHFA), (5, MON), (6, IKHFA), (7, IKHFA), (8, QS), (9, BADAL),
        (11, T), (11, AAR))),
    "2:4 stop after ilayka": ((2, 4), (0, 4), C((0, SH), (0, T), (1, T), (2, MON), (3, IKHFA), (4, LEEN))),
    # 6. badal, and madds dropped before hamzat al-wasl
    "103:3 amanu": ((103, 3), (0, 8), C(
        (0, SH), (1, SH), (1, T), (2, BADAL), (2, T), (4, SH), (4, T), (4, T), (5, T), (6, SH), (7, T),
        (8, SH), (8, QS))),
    # 7. leen at a stop (and a badal on the yaa after hamza)
    "106:1 quraysh": ((106, 1), (0, 1), C((0, BADAL), (0, T), (1, LEEN))),
    # 8. idgham with ghunna (noon and tanween); silah dropped at the stop
    "99:7 man ya'mal": ((99, 7), (0, 5), C((0, IDGHAM), (2, T), (3, SH), (4, IDGHAM))),
    "99:7 stop on khayra": ((99, 7), (0, 4), C((0, IDGHAM), (2, T), (3, SH), (4, IWAD))),
    # 9 + 12. iqlab, ikhfa, qalqala sughra; dynamic pauses
    "30:4 whole": ((30, 4), (0, 11), C(
        (0, T), (2, T), (3, SH), (3, T), (5, IKHFA), (6, QS), (7, IQLAB), (9, IDGHAM), (11, AAR))),
    "30:4 stop after sinin": ((30, 4), (0, 2), C((0, T), (2, AAR))),
    "30:4 lillah .. ba'd (stop)": ((30, 4), (3, 8), C((3, SH), (3, T), (5, IKHFA), (6, QS), (7, IQLAB), (8, QK))),
    # 10. qalqala sughra
    "30:59 yatba'u": ((30, 59), (0, 7), C(
        (0, T), (1, QS), (2, SH), (2, T), (3, T), (4, T), (5, SH), (5, T), (6, T), (7, AAR))),
    # 11. an ayah with no madd at all (112:1 is NOT one: the Name carries a natural madd)
    "108:2 no madd": ((108, 2), (0, 2), C((0, SH), (1, SH))),
    "112:1 has the Name's madd": ((112, 1), (0, 3), C((2, SH), (2, T), (3, QK))),
    # extra: ikhfa shafawi, idgham of tanween into a doubled meem, tashdeed + aared group
    "105:4 sijjil": ((105, 4), (0, 3), C((0, T), (0, IKHFA_SH), (1, T), (1, IDGHAM), (2, IKHFA), (3, SH), (3, AAR))),
    # extra: muqatta'at
    "2:1 alif lam mim": ((2, 1), (0, 0), C((0, LH_MUTH), (0, MEEM_SH), (0, LH_MUKH))),
}

# Expected overlap groups (rules in reading order) and the kind of each shared boundary.
GROUPS = {
    "85:20 muhit": [((AAR, QK), ("plosive_closure",))],
    "85:1 al-buruj": [((AAR, QK), ("plosive_closure",))],
    "1:7 ad-dallin": [((SH, LZM_KM, SH, AAR), ("vowel_onset", "sonorant", "vowel_onset"))],
    "105:4 sijjil": [((SH, AAR), ("vowel_onset",))],
}

# Allowed values that depend on context.
ALLOWED = {
    "86:1 stop on as-sama": {(0, MUT): {4, 5, 6}},     # muttasil with the stop on its hamza
    "86:1 as-sama": {(0, MUT): {4, 5}},
    "5:109 stop after lana": {(10, T): {2}},
    "5:109 qdat span": {(10, MON): {4, 5}, (14, AAR): {2, 4, 6}},
    "2:4 stop after ilayka": {(4, LEEN): {2, 4, 6}},
    "1:7 ad-dallin": {(8, LZM_KM): {6}, (8, AAR): {2, 4, 6}},
}
