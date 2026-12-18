"""Reference = what the reader is expected to say: Uthmani units + optional phonetic layer from quran_transcript."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .pauses import PauseVariant, pause_variants
from .uthmani import Tokens, Unit, tokenize

_GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden" / "ayat.json"


@dataclass(frozen=True)
class PhoneticLayer:
    """quran_transcript output for exactly one chunk's text (its own waqf and ibtida applied)."""
    first_word: int
    last_word: int
    text: str                                   # the Uthmani chunk that was phonetized
    char_offset: int                            # where `text` starts in the ayah string
    phonemes: str
    sifa_groups: tuple                          # SifaOutput objects, one per phoneme group
    mappings: tuple[tuple[int, int, bool], ...]  # per chunk character: (ph_start, ph_end, deleted)
    tajweed_rules: tuple = ()                   # (rule_type_name, uth_start, uth_end) from quran_transcript, if exposed
    mapping_report: object = None               # text.mapping_check.MappingReport: drift found / repaired
    tajweed_rules_ph: tuple = ()                # (rule_type_name, ph_start, ph_end): upstream pivots in phoneme space


@dataclass(frozen=True)
class Reference:
    sura: int
    aya: int
    riwayah: str
    uthmani: str
    tokens: Tokens
    pause_variants: tuple[PauseVariant, ...]
    phonetic: tuple[PhoneticLayer, ...] = field(default=())   # one layer per pause variant, when phonetized

    @property
    def units(self) -> tuple[Unit, ...]: return self.tokens.units
    @property
    def words(self) -> tuple[str, ...]: return self.tokens.words
    @property
    def word_spans(self) -> tuple[tuple[int, int], ...]: return self.tokens.word_spans
    @property
    def key(self) -> str: return f"{self.riwayah}:{self.sura}:{self.aya}"

    def uthmani_span(self, units: tuple[int, int]) -> tuple[int, int]:
        """Character range in the ayah text covered by a unit range [start, end)."""
        return self.units[units[0]].char_span[0], self.units[units[1] - 1].char_span[1]

    def phoneme_span(self, units: tuple[int, int]) -> tuple[int, int] | None:
        """Phoneme range for a unit range, from the phonetic layer of the chunk that contains it."""
        a, b = self.uthmani_span(units)
        for layer in self.phonetic:
            lo = self.tokens.word_char_spans[layer.first_word][0]
            hi = self.tokens.word_char_spans[layer.last_word][1]
            if lo <= a and b <= hi:
                spans = [layer.mappings[c - layer.char_offset] for c in range(a, b)
                         if 0 <= c - layer.char_offset < len(layer.mappings)]
                kept = [(s, e) for s, e, deleted in spans if not deleted and e > s]
                return (min(s for s, _ in kept), max(e for _, e in kept)) if kept else None
        return None


@lru_cache(maxsize=1)
def _golden_text() -> dict[str, str]:
    return json.loads(_GOLDEN.read_text(encoding="utf-8"))["ayat"]


def load_uthmani(sura: int, aya: int) -> str:
    """quran_transcript's text when installed, else the bundled golden fixtures (test ayat only)."""
    try:
        from quran_transcript import Aya  # type: ignore
        return Aya(sura, aya).get().uthmani
    except ImportError:
        key = f"{sura}:{aya}"
        if key in _golden_text():
            return _golden_text()[key]
        raise LookupError(f"{key}: install quran-transcript to load ayat outside the golden set")


def default_moshaf():
    from quran_transcript import MoshafAttributes  # type: ignore
    return MoshafAttributes(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4,
                            madd_mottasel_waqf=4, madd_aared_len=4)


from .mapping_check import check_mappings  # noqa: E402


def _phonetize(ref_text: str, tokens: Tokens, v: PauseVariant, moshaf) -> PhoneticLayer:
    from quran_transcript import quran_phonetizer  # type: ignore
    from ..pins import require
    require("quran-transcript")                                    # the output the mapping guard was built against
    a, b = tokens.word_char_spans[v.first_word][0], tokens.word_char_spans[v.last_word][1]
    chunk = ref_text[a:b]
    out = quran_phonetizer(chunk, moshaf, remove_spaces=True)
    maps = tuple((int(m.start), int(m.end), bool(getattr(m, "deleted", False))) for m in out.mappings)
    maps, report = check_mappings(chunk, out.phonemes, maps)      # guard: repair (and log) any position drift
    rules, rules_ph = (), ()
    getter = getattr(out.mappings, "get_ph_to_tajweed_rules", None)
    if getter is not None:
        seen, seen_ph = set(), set()
        for per_ph in getter(out.phonemes):
            for _, meta in per_ph:
                seen.add((meta.rule_type.name, a + meta.uth_pivot[0], a + meta.uth_pivot[1]))
                seen_ph.add((meta.rule_type.name, int(meta.pivot[0]), int(meta.pivot[1])))
        rules = tuple(sorted(seen, key=lambda r: (r[1], r[0])))
        rules_ph = tuple(sorted(seen_ph, key=lambda r: (r[1], r[0])))
    return PhoneticLayer(v.first_word, v.last_word, chunk, a, out.phonemes, tuple(out.sifat), maps, rules, report,
                         rules_ph)


def build_reference(sura: int, aya: int, uthmani: str | None = None, riwayah: str = "hafs",
                    pause_after: tuple[int, ...] = (), phonetize: bool | None = None, moshaf=None,
                    phonetizer=None) -> Reference:
    """Build the reference for an ayah read in chunks that end after each word in `pause_after`.
    phonetize=None: phonetize when the phonetizer is available; True: require it; False: Uthmani layer only.
    Hafs with phonetizer=None: quran_transcript with `moshaf` or the default Hafs moshaf (unchanged).
    Any other riwayah phonetizes only with its own `phonetizer` (text.phonetizer.Phonetizer) or an explicit
    riwayah-specific `moshaf`. NOTE: with uthmani=None the text loaded is the Hafs text whatever the riwayah (as
    before); reading plugins must pass their own text, which the reading layer enforces (not this function, so the
    existing fail-closed tests keep their meaning)."""
    is_hafs = str(riwayah).lower() == "hafs"
    if phonetizer is not None:
        if str(phonetizer.riwayah).lower() != str(riwayah).lower():
            raise ValueError(f"phonetizer is for {phonetizer.riwayah!r}, the reference is {riwayah!r}")
        if moshaf is not None:
            raise ValueError("pass a phonetizer or a moshaf, not both")
    text = uthmani if uthmani is not None else load_uthmani(sura, aya)
    tokens = tokenize(text)
    variants = pause_variants(tokens.words, pause_after)
    layers: tuple[PhoneticLayer, ...] = ()
    if phonetize is not False and phonetizer is not None:
        try:
            layers = tuple(phonetizer.phonetize(text, tokens, v) for v in variants)
        except ImportError:
            if phonetize:
                raise
    elif phonetize is not False:
        if not is_hafs and moshaf is None:
            raise ValueError(f"{riwayah} phonetic references require an explicit riwayah-specific moshaf "
                             "or phonetizer")
        try:
            m = moshaf or default_moshaf()
            layers = tuple(_phonetize(text, tokens, v, m) for v in variants)
        except ImportError:
            if phonetize:
                raise
    return Reference(sura, aya, riwayah, text, tokens, variants, layers)
