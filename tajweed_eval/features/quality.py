"""Quality flags decided before any scoring: a flagged slot goes to `uncertain`, it never reaches the thresholds."""
from __future__ import annotations

from ..acoustic.ctc import Alignment, greedy
from ..acoustic.model import Posteriors
from ..acoustic.tempo import Tempo
from ..acoustic.vocab import MADD_TOKENS, is_consonant

TRUNCATED_END = "truncated_end"            # audio stops at (or before) the last sound of the passage
TRUNCATED_START = "truncated_start"        # speech already running when the clip starts
UNALIGNED_EDGE = "unaligned_edge"          # edge tokens aligned with low posterior
LOW_ALIGNMENT = "low_alignment_conf"       # the slot's own frames are uncertain (choppy or garbled)
BOUNDARY_LOW = "boundary_low_conf"
TEMPO_PRIOR = "tempo_prior_only"           # no syllables to measure tempo on
NO_HYPOTHESIS = "reference_mismatch"       # the slot's own sound is not inside its mapped phoneme span: not judged
LEGACY_NO_HYPOTHESIS = "no_hypothesis_span"  # same flag in Stage 2 CSVs written before 0.5
TEMPO_IMPLAUSIBLE = "tempo_implausible"    # harakah unit outside [0.10, 0.50] s: durations not judged
LAHN_JALI = "lahn_jali"                    # M2: the word was not read as written: its tajweed is not judged
NOT_AUDIBLE = "not_audible"                # ishmam: seen, not heard
NO_EVIDENCE = "no_evidence"                # a sifa with neither its model head nor a usable F2 / closure measure
TAIL_UNCONFIRMED = "tail_unconfirmed"      # greedy decode's tail lacks the last consonant (diagnostic, not blocking)

EDGE_MIN_S, ALIGN_MIN, BOUNDARY_MIN = 0.03, 0.5, 0.3
TRUNC_MARGIN_S = 0.04      # one model frame (25 fps): a finer margin is below what the alignment can resolve


def token_end_s(al: Alignment, k: int) -> float | None:
    """End of token k's own frames (not the blank after it)."""
    import numpy as np
    own = np.where(np.asarray(al.path) == 2 * k + 1)[0]
    return (own.max() + 1) / al.fps if len(own) else None


TAIL_S, PEAK_S, LOUD_DROP_DB, DECAY_DB = 0.02, 0.10, 10.0, 6.0


def end_is_loud(sig, end_s: float) -> bool:
    """The audio stops while the sound is still going: the last 20 ms are within 10 dB of the speaker's voiced level
    AND within 6 dB of the loudest point of the final 100 ms (no decay). Comparing with the peak, not with the
    window just before, matters for a final qalqala: closure silence, burst, decay. Against the silent closure a
    decaying burst looks like it is still rising."""
    import numpy as np
    e = np.asarray(sig.env2ms); i = int(end_s / 0.002); t, p = int(TAIL_S / 0.002), int(PEAK_S / 0.002)
    tail, recent = e[max(0, i - t):i], e[max(0, i - p):i]
    if not len(tail):
        return False
    tail_db, peak_db = float(np.median(tail)), float(np.max(recent))
    return tail_db >= sig.voiced_db - LOUD_DROP_DB and peak_db - tail_db < DECAY_DB


def slot_truncated(post: Posteriors, al: Alignment, span: tuple[int, int] | None, cut: bool) -> bool:
    """Slot level: only when the clip is cut (end_is_loud) and this slot's last token is pushed into the final frames
    (within one frame per token still to come after it, the way CTC squeezes a cut-off tail)."""
    if not cut or span is None:
        return False
    k = span[1] - 1
    t = token_end_s(al, k)
    after = len(al.tokens) - 1 - k
    return t is None or t >= post.orig_end_s - TRUNC_MARGIN_S - after / al.fps


def _edge_conf(al: Alignment, order, n: int = 3) -> float:
    """Mean per-token confidence of the first n non-madd tokens in `order`. Madd tokens are left out: their count
    is what gets judged, so a reader's 6 against a reference 4 must not make the edge look unaligned."""
    ks = [k for k in order if al.tokens[k] not in MADD_TOKENS][:n]
    return sum(al.confidence(k, k) for k in ks) / len(ks) if ks else 0.0


def clip_flags(post: Posteriors, al: Alignment, tempo: Tempo, sig=None) -> set[str]:
    flags = set()
    lp = post.phonemes
    T = len(al.path)
    cons = [k for k, t in enumerate(al.tokens) if is_consonant(t)]
    if cons:
        last, first = cons[-1], cons[0]
        cut = sig is not None and end_is_loud(sig, post.orig_end_s)
        if slot_truncated(post, al, (0, len(al.tokens)), cut):     # cut while the final sound is still going
            flags.add(TRUNCATED_END)
        heard_tail = greedy(lp, post.vocab.id2tok, post.vocab.blank)[-4:]
        if al.tokens[last] not in heard_tail:
            flags.add(TAIL_UNCONFIRMED)
        on = al.onset(first)
        if on is None or on / al.fps - post.offset_s < EDGE_MIN_S / 2:
            flags.add(TRUNCATED_START)
        if min(_edge_conf(al, range(first, len(al.tokens))), _edge_conf(al, range(last, -1, -1))) < ALIGN_MIN:
            flags.add(UNALIGNED_EDGE)
    if tempo.tier == 3 and tempo.confidence == 0.0:     # global prior only (no session estimate either)
        flags.add(TEMPO_PRIOR)
    from ..acoustic.tempo import plausible
    if not plausible(tempo.unit_s):
        flags.add(TEMPO_IMPLAUSIBLE)
    return flags


QALQALA_EVIDENCE_S = 0.03   # burst + 30 ms of release is enough to judge qalqala, even if the echo tail is cut


def duration_evidence(post: Posteriors, al: Alignment, run_end_token: int) -> bool:
    """A duration is complete once the sound after it has started inside the audio (its end boundary was heard)."""
    if run_end_token >= len(al.tokens):
        return False
    on = al.onset(run_end_token)
    return on is not None and on / al.fps < post.orig_end_s - TRUNC_MARGIN_S


def qalqala_evidence(post: Posteriors, al: Alignment, sig, echo_token: int) -> bool:
    """Qalqala is judgeable when the release burst and 30 ms after it are inside the audio. The burst is the
    largest 4 ms energy rise from the letter's onset to the end."""
    import numpy as np
    on = al.onset(max(0, echo_token - 1))
    if on is None:
        return False
    e = np.asarray(sig.env2ms); i0, i1 = int(on / al.fps / 0.002), int(post.orig_end_s / 0.002)
    if i1 - i0 < 4:
        return False
    rise = e[i0 + 2:i1] - e[i0:i1 - 2]
    k = int(np.argmax(rise))
    if rise[k] < 6.0:                                    # no burst at all inside the audio
        return False
    return post.orig_end_s - (i0 + k + 2) * 0.002 >= QALQALA_EVIDENCE_S
