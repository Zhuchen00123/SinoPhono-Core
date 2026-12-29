"""Cross-family & Sinitic syllable/word schemas (`sinophono` v4.0, pure MIT).

Provides:
  - `SiniticIMVEV4Schema`: dual pre-split (`encode_split`) & whole-syllable
    (`encode_syllable`) paths with explicit syllabic-consonant N0 promotion,
    length/non-syllabic alignment, 7 frozen `syllable_flags`, strict bijection
    checks, and optional many-to-one `CG` projection views.
  - `MSEASyllableSchema`: structured `MinorSyllable(onset, nucleus, coda)` +
    main `[I0, I1, M, N0, N1, E]` (9 slots total) + `T` + 7 flags.
  - `GenericAlignedSlotSchema`: configurable multi-syllable word schema with
    per-syllable `(citation_tone, surface_tone)` dual track (`+` boundary).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .inventory import (
    APICAL_VOWEL_BASES,
    MSEA_CODA_BASES,
    NonCanonicalSegmentError,
    ParsedSegment,
    SINITIC_CODA_BASES,
    STOP_CODA_BASES,
    SECONDARY_RANK,
    parse_canonical,
    render_canonical,
)
from .normalize import (
    DEFAULT_PROFILE,
    NormOp,
    STATUS_PRIORITY,
    SequenceIngestResult,
    SourceProfile,
    ToneIngestResult,
    ingest_sequence,
    is_cldf_tone_token,
    normalize_tone_token,
    resolve_cldf_segment_slash,
    split_trailing_tone,
)

PAD_TOKEN = "<PAD>"
MASK_TOKEN = "<MASK>"
UNK_TOKEN = "<UNK>"
ZERO_TOKEN = "<ZERO>"
# Syllable-slot zero-initial sentinels (schema layer only, never a `ParsedSegment` base).
# Note: lowercase `ø` (U+00F8) is intentionally NOT included — it is the IPA close-mid front rounded vowel.
ZERO_INITIAL_PREFIXES: Tuple[str, ...] = (ZERO_TOKEN, "∅", "Ø", "○")
ZERO_INITIAL_DIGIT_ALIASES: FrozenSet[str] = frozenset({"0", "\uff10"})
ZERO_INITIAL_ALIASES = frozenset({"", *ZERO_INITIAL_PREFIXES})

IMVE_V4_SLOTS: Tuple[str, ...] = ("I0", "I1", "M", "N0", "N1", "E")
MSEA_SLOTS: Tuple[str, ...] = ("Pre_I", "Pre_N", "Pre_E", "I0", "I1", "M", "N0", "N1", "E")

MAX_INITIAL_SLOTS = 2
MAX_FINAL_SLOTS = 4

# Frozen 7-bool `syllable_flags` column order (`master_plan_v4.md` §2.3)
SYLLABLE_FLAG_NAMES: Tuple[str, ...] = (
    "syllabic_cons_promoted",
    "bare_sonorant_promoted",
    "has_long_nucleus",
    "has_short_breve",
    "has_nasal_nucleus",
    "has_rhotic_nucleus",
    "has_checked_coda",
)

_HIGH_MEDIAL_VOWELS = frozenset({"i", "y", "u", "ɪ", "ʏ", "ʊ", "ɯ", "ɨ", "ʉ"})
_GLIDE_CONSONANTS = frozenset({"j", "w", "ɥ", "ɰ"})
OVERFLOW_FAILURE_CODES = frozenset(
    {
        "OVERFLOW_INITIAL_SLOTS",
        "OVERFLOW_NUCLEUS_SLOTS",
        "OVERFLOW_FINAL_SLOTS",
        "OVERFLOW_MINOR_SYLLABLE",
    }
)


def _entry_rank(status: str, failure_code: Optional[str]) -> int:
    """Exact §4.2 entry-level precedence: REJECTED > UNKNOWN > AMBIGUOUS > OVERFLOW > OK."""
    if status == "OK":
        return 0
    if failure_code in OVERFLOW_FAILURE_CODES:
        return 1
    if status == "AMBIGUOUS":
        return 2
    if status == "UNKNOWN":
        return 3
    return 4


@dataclass(frozen=True)
class MinorSyllable:
    """Structured minor syllable `[Pre_I, Pre_N, Pre_E]` for sesquisyllabic MSEA words."""

    onset: str = PAD_TOKEN
    nucleus: str = PAD_TOKEN
    coda: str = PAD_TOKEN

    def as_tuple(self) -> Tuple[str, str, str]:
        return (self.onset, self.nucleus, self.coda)

    @property
    def is_empty(self) -> bool:
        return self.onset == PAD_TOKEN and self.nucleus == PAD_TOKEN and self.coda == PAD_TOKEN


@dataclass(frozen=True)
class EncodeMeta:
    """Provenance metadata for a single encoded syllable."""

    schema_name: str
    source_entry_origin: str  # split_ini_promoted|split_ini_bare_promoted|split_fin_native|whole_syllable|msea_whole
    boundary_source: str = "LONGEST_MATCH"
    slash_confidence: str = "NONE"
    ops: Tuple[NormOp, ...] = ()
    ambiguity_candidates: Tuple[Tuple[str, ...], ...] = ()
    minor_syllable: Optional[MinorSyllable] = None
    candidates_truncated: bool = False


@dataclass(frozen=True)
class SyllableEncodeResult:
    """Structured output for `SiniticIMVEV4Schema` and `MSEASyllableSchema`."""

    status: str  # OK | AMBIGUOUS | UNKNOWN | REJECTED
    failure_code: Optional[str]
    slots: Optional[Tuple[str, ...]]
    tone: Optional[str]
    tone_result: ToneIngestResult
    flags: Tuple[bool, bool, bool, bool, bool, bool, bool]
    meta: EncodeMeta

    @property
    def flags_dict(self) -> Dict[str, bool]:
        return {name: val for name, val in zip(SYLLABLE_FLAG_NAMES, self.flags)}


@dataclass(frozen=True)
class GenericSyllableSlots:
    """One aligned syllable inside a multi-syllable word."""

    onset: Tuple[str, ...]
    nucleus: Tuple[str, ...]
    coda: Tuple[str, ...]
    citation_tone: Optional[str]
    surface_tone: Optional[str]
    tone_result: ToneIngestResult
    flags: Tuple[bool, bool, bool, bool, bool, bool, bool]
    status: str = "OK"
    failure_code: Optional[str] = None

    @property
    def flags_dict(self) -> Dict[str, bool]:
        return {name: val for name, val in zip(SYLLABLE_FLAG_NAMES, self.flags)}


@dataclass(frozen=True)
class WordEncodeResult:
    """Output for multi-syllable `GenericAlignedSlotSchema`."""

    status: str  # OK | AMBIGUOUS | UNKNOWN | REJECTED
    failure_code: Optional[str]
    syllables: Tuple[GenericSyllableSlots, ...]
    ops: Tuple[NormOp, ...] = ()
    raw_input: str = ""


# ---------------------------------------------------------------------------
# Internal phonological helpers
# ---------------------------------------------------------------------------
def _to_profile(profile: Optional[Union[SourceProfile, Mapping[str, Any]]]) -> SourceProfile:
    if profile is None:
        return DEFAULT_PROFILE
    if isinstance(profile, SourceProfile):
        return profile
    return SourceProfile.from_dict(profile)


def _worst_status(a: str, b: str) -> str:
    return a if STATUS_PRIORITY.get(a, 0) >= STATUS_PRIORITY.get(b, 0) else b


def _is_medial_candidate(p: ParsedSegment, *, apical_medials: Optional[bool] = None) -> bool:
    if p.is_syllabic_consonant:
        return False
    if p.is_non_syllabic_vowel and (
        p.base in _HIGH_MEDIAL_VOWELS or p.base in APICAL_VOWEL_BASES
    ):
        return True
    if p.is_apical_vowel:
        # R0-P1-06 / t14 F-05: a bare apical vowel (ʮ/ɿʷ/...) is a medial only
        # when apical_medials is explicitly True. Explicit non-syllabic
        # ʮ̯/ɿ̯ʷ was already accepted above and is unaffected. `None` preserves
        # the legacy R0-A role-gate call (which has no profile parameter);
        # schema alignment / is_valid_canonical always pass an explicit bool.
        return True if apical_medials is None else bool(apical_medials)
    if p.base in _GLIDE_CONSONANTS:
        return True
    if p.base in {"i", "y", "u", "ɪ", "ʏ", "ʊ"} and p.duration not in ("long", "half_long"):
        return True
    return False


def _final_alignment_failure(
    fin_parsed: Sequence[ParsedSegment],
    profile: SourceProfile,
    *,
    msea: bool = False,
) -> Optional[Tuple[str, str]]:
    """Return `(status, failure_code)` for unresolved final alignment/medial conventions."""
    if len(fin_parsed) < 2:
        return None
    p0, p1 = fin_parsed[0], fin_parsed[1]
    # R0-P1-06: apical vowel followed by another vowel could be medial or nucleus.
    if (
        p0.base in APICAL_VOWEL_BASES
        and not p0.is_non_syllabic_vowel
        and p1.is_vowel
        and not p1.is_non_syllabic_vowel
        and not profile.apical_medials
    ):
        return ("AMBIGUOUS", "AMBIGUOUS_APICAL_MEDIAL")
    # R0-P1-02: short high-vowel + high-vowel has no language-neutral direction.
    if (
        profile.final_alignment == "unresolved"
        and p0.is_vowel
        and p1.is_vowel
        and not p0.is_non_syllabic_vowel
        and not p1.is_non_syllabic_vowel
        and p0.base in _HIGH_MEDIAL_VOWELS
        and p1.base in _HIGH_MEDIAL_VOWELS
        and p0.duration != "long"
    ):
        return ("AMBIGUOUS", "AMBIGUOUS_FINAL_ALIGNMENT")
    return None


def _is_zero_digit_marker_active(profile: SourceProfile) -> bool:
    return bool(profile.zero_initial_digit_zero and profile.profile_contract_version == "r0b-v1")


def _is_explicit_zero_initial_input(
    part: Optional[Union[str, Sequence[str]]],
    profile: SourceProfile,
) -> bool:
    if part is None:
        return False
    if isinstance(part, str):
        s = part.strip()
        if _custom_map_matches_prefix(s, profile):
            return False
        if s in ZERO_INITIAL_PREFIXES:
            return True
        if _is_zero_digit_marker_active(profile) and s in ZERO_INITIAL_DIGIT_ALIASES:
            return True
        return any(s.startswith(m) for m in ZERO_INITIAL_PREFIXES)
    cleaned = [t.strip() for t in part if t and t.strip()]
    if not cleaned or _custom_map_matches_prefix(cleaned[0], profile):
        return False
    if cleaned[0] in ZERO_INITIAL_PREFIXES:
        return True
    return bool(_is_zero_digit_marker_active(profile) and cleaned[0] in ZERO_INITIAL_DIGIT_ALIASES)


def _is_coda_segment(p: ParsedSegment, *, msea: bool = False) -> bool:
    if p.is_syllabic_consonant:
        return False
    if p.is_consonant:
        return p.base in (MSEA_CODA_BASES if msea else SINITIC_CODA_BASES)
    return False


def _is_nucleus_capable(p: ParsedSegment) -> bool:
    """Return True iff segment can occupy syllabic nucleus `N0` (excludes non-syllabic `i̯`/`u̯`)."""
    return (p.is_vowel and not p.is_non_syllabic_vowel) or p.is_syllabic_consonant


def _compute_flags(
    n0: Optional[ParsedSegment],
    n1: Optional[ParsedSegment],
    coda: Optional[ParsedSegment],
    *,
    syllabic_cons_promoted: bool = False,
    bare_sonorant_promoted: bool = False,
) -> Tuple[bool, bool, bool, bool, bool, bool, bool]:
    nuclei = [p for p in (n0, n1) if p is not None]
    has_long = any(p.duration == "long" for p in nuclei)
    has_breve = any(p.duration == "extra_short" for p in nuclei)
    has_nasal = any(p.nasal for p in nuclei)
    has_rhotic = any(p.rhotic for p in nuclei)
    has_checked = bool(coda is not None and coda.base in STOP_CODA_BASES)
    return (
        syllabic_cons_promoted,
        bare_sonorant_promoted,
        has_long,
        has_breve,
        has_nasal,
        has_rhotic,
        has_checked,
    )


def _assign_final_4slots(
    fin_toks: Sequence[str],
    fin_parsed: Sequence[ParsedSegment],
    *,
    msea: bool = False,
    apical_medials: bool = False,
    final_alignment: str = "unresolved",
) -> Tuple[str, str, str, str]:
    """Deterministic mapping of 1..4 final tokens into `(M, N0, N1, E)`."""
    lf = len(fin_toks)
    if lf == 1:
        return (PAD_TOKEN, fin_toks[0], PAD_TOKEN, PAD_TOKEN)
    if lf == 2:
        t0, t1 = fin_toks[0], fin_toks[1]
        p0, p1 = fin_parsed[0], fin_parsed[1]
        both_high = (
            p0.is_vowel
            and p1.is_vowel
            and p0.base in _HIGH_MEDIAL_VOWELS
            and p1.base in _HIGH_MEDIAL_VOWELS
            and not p1.is_non_syllabic_vowel
        )
        force_nucleus_first = (
            both_high
            and final_alignment == "nucleus_first"
            and not p0.is_non_syllabic_vowel
        )
        force_medial_first = both_high and final_alignment == "medial_first"
        if (
            not force_nucleus_first
            and (
                p0.is_non_syllabic_vowel
                or force_medial_first
                or _is_medial_candidate(p0, apical_medials=apical_medials)
            )
            and (not _is_coda_segment(p1, msea=msea))
            and (not p1.is_non_syllabic_vowel)
            and p0.effective_sonority <= p1.effective_sonority
        ):
            return (t0, t1, PAD_TOKEN, PAD_TOKEN)
        return (PAD_TOKEN, t0, PAD_TOKEN, t1)
    if lf == 3:
        t0, t1, t2 = fin_toks[0], fin_toks[1], fin_toks[2]
        p0, p1, p2 = fin_parsed[0], fin_parsed[1], fin_parsed[2]
        both_high = (
            p0.is_vowel
            and p1.is_vowel
            and p0.base in _HIGH_MEDIAL_VOWELS
            and p1.base in _HIGH_MEDIAL_VOWELS
            and not p1.is_non_syllabic_vowel
        )
        force_nucleus_first = (
            both_high
            and final_alignment == "nucleus_first"
            and not p0.is_non_syllabic_vowel
        )
        force_medial_first = both_high and final_alignment == "medial_first"
        if (
            not force_nucleus_first
            and (
                p0.is_non_syllabic_vowel
                or force_medial_first
                or _is_medial_candidate(p0, apical_medials=apical_medials)
            )
            and (not _is_coda_segment(p1, msea=msea))
            and (not p1.is_non_syllabic_vowel)
            and p0.effective_sonority <= p1.effective_sonority
            and (
                _is_coda_segment(p2, msea=msea)
                or p2.is_non_syllabic_vowel
                or p1.effective_sonority >= p2.effective_sonority
            )
        ):
            return (t0, t1, PAD_TOKEN, t2)
        return (PAD_TOKEN, t0, t1, t2)
    return (fin_toks[0], fin_toks[1], fin_toks[2], fin_toks[3])


def _is_onset_segment_valid(parsed: ParsedSegment) -> bool:
    return parsed.is_consonant and not parsed.is_syllabic_consonant


def _is_assigned_nucleus_valid(parsed: Optional[ParsedSegment], bare_promoted: bool) -> bool:
    return parsed is not None and (
        _is_nucleus_capable(parsed) or (bare_promoted and parsed.is_sonorant_consonant)
    )


def _split_onset_final(
    toks: Sequence[str],
    parsed: Sequence[ParsedSegment],
    *,
    promote_bare_sonorant: bool = False,
) -> Tuple[List[str], List[ParsedSegment], List[str], List[ParsedSegment], bool, Optional[str]]:
    """Split a whole-syllable sequence into `(ini_toks, ini_parsed, fin_toks, fin_parsed, bare_prom, err)`."""
    if not toks:
        return [], [], [], [], False, "EMPTY_SYLLABLE"

    first_nuc: Optional[int] = None
    for idx, p in enumerate(parsed):
        if _is_nucleus_capable(p):
            first_nuc = idx
            break

    if first_nuc is None:
        if any(p.is_non_syllabic_vowel for p in parsed):
            return list(toks), list(parsed), [], [], False, "EMPTY_NUCLEUS_NON_SYLLABIC_ONLY"
        if (
            promote_bare_sonorant
            and len(toks) == 1
            and parsed[-1].is_sonorant_consonant
            and parsed[-1].base not in _GLIDE_CONSONANTS
        ):
            return (
                list(toks[:-1]),
                list(parsed[:-1]),
                [toks[-1]],
                [parsed[-1]],
                True,
                None,
            )
        return list(toks), list(parsed), [], [], False, "EMPTY_FINAL_BARE_CONSONANT"

    # Pull pre-nuclear non-syllabic vowels (e.g. `i̯ a`, `p i̯ a`) and post-consonantal
    # glides (e.g. `k w a`) into final medial `M` while within MAX_FINAL_SLOTS
    split_idx = first_nuc
    while split_idx >= 1 and len(toks) - (split_idx - 1) <= MAX_FINAL_SLOTS:
        prev_p = parsed[split_idx - 1]
        if prev_p.is_non_syllabic_vowel:
            split_idx -= 1
        elif (
            split_idx >= 2
            and prev_p.base in _GLIDE_CONSONANTS
            and not prev_p.is_syllabic_consonant
        ):
            split_idx -= 1
        else:
            break

    return (
        list(toks[:split_idx]),
        list(parsed[:split_idx]),
        list(toks[split_idx:]),
        list(parsed[split_idx:]),
        False,
        None,
    )


def _custom_map_matches_prefix(text: str, profile: SourceProfile) -> bool:
    return any(bool(src) and text.startswith(src) for src, _ in profile.custom_char_map)


def _strip_leading_zero_initial_str(
    body: str,
    profile: SourceProfile,
) -> Tuple[str, Optional[str]]:
    """Strip at most one leading zero-initial sentinel (`∅`, `Ø`, `○`, `<ZERO>`), honoring `custom_char_map`."""
    s = body.strip()
    if not s or _custom_map_matches_prefix(s, profile):
        return s, None
    for marker in ZERO_INITIAL_PREFIXES:
        if s.startswith(marker):
            return s[len(marker) :].lstrip(), marker
    if _is_zero_digit_marker_active(profile):
        for marker in ZERO_INITIAL_DIGIT_ALIASES:
            if s.startswith(marker):
                return s[len(marker) :].lstrip(), marker
    return s, None


def _strip_leading_zero_initial_seq(
    tokens: Sequence[str],
    profile: SourceProfile,
) -> Tuple[List[str], Optional[str]]:
    """Strip at most one leading zero-initial sentinel token, honoring `custom_char_map`."""
    cleaned = [t.strip() for t in tokens if t and t.strip()]
    if not cleaned:
        return [], None
    first = cleaned[0]
    if _custom_map_matches_prefix(first, profile):
        return cleaned, None
    if first in ZERO_INITIAL_PREFIXES:
        return cleaned[1:], first
    if _is_zero_digit_marker_active(profile) and first in ZERO_INITIAL_DIGIT_ALIASES:
        return cleaned[1:], first
    return cleaned, None


def _zero_marker_ops(marker: Optional[str]) -> Tuple[NormOp, ...]:
    if marker is None or marker == ZERO_TOKEN:
        return ()
    if marker in ZERO_INITIAL_DIGIT_ALIASES:
        return (NormOp("zero_initial_digit_zero", marker, ZERO_TOKEN),)
    return (NormOp("zero_initial_alias", marker, ZERO_TOKEN),)


def _ingest_part(
    part: Optional[Union[str, Sequence[str]]],
    profile: SourceProfile,
    *,
    clean_zero: bool = False,
) -> SequenceIngestResult:
    if part is None:
        return SequenceIngestResult(
            "", (), (), ((),), (), "OK", None, "PRE_SPLIT", "NONE", (), ()
        )
    if isinstance(part, str):
        s = part.strip()
        if not s:
            return SequenceIngestResult(
                part, (), (), ((),), (), "OK", None, "PRE_SPLIT", "NONE", (), ()
            )
        if clean_zero and not _custom_map_matches_prefix(s, profile):
            if s in ZERO_INITIAL_PREFIXES:
                return SequenceIngestResult(
                    part, (), (), ((),), _zero_marker_ops(s), "OK", None, "PRE_SPLIT", "NONE", (), ()
                )
            if profile.zero_initial_digit_zero and s in ZERO_INITIAL_DIGIT_ALIASES:
                return SequenceIngestResult(
                    part,
                    (),
                    (),
                    ((),),
                    (NormOp("zero_initial_digit_zero", s, ZERO_TOKEN),),
                    "OK",
                    None,
                    "PRE_SPLIT",
                    "NONE",
                    (),
                    (),
                )
            for marker in ZERO_INITIAL_PREFIXES:
                if s.startswith(marker):
                    rest_s = s[len(marker) :].lstrip()
                    if rest_s and not any(rest_s.startswith(m2) for m2 in ZERO_INITIAL_PREFIXES):
                        return SequenceIngestResult(
                            part,
                            (s,),
                            (None,),
                            (),
                            _zero_marker_ops(marker),
                            "REJECTED",
                            "INVALID_ZERO_INITIAL_WITH_ONSET",
                            "PRE_SPLIT",
                            "NONE",
                            ("REJECTED",),
                            ("INVALID_ZERO_INITIAL_WITH_ONSET",),
                            False,
                        )
                    break
        return ingest_sequence(s, profile)
    cleaned = [t.strip() for t in part if t and t.strip()]
    if not cleaned:
        return SequenceIngestResult(
            "", (), (), ((),), (), "OK", None, "PRE_SPLIT", "NONE", (), ()
        )
    if clean_zero and len(cleaned) == 1 and not _custom_map_matches_prefix(cleaned[0], profile):
        if cleaned[0] in ZERO_INITIAL_PREFIXES:
            return SequenceIngestResult(
                cleaned[0], (), (), ((),), _zero_marker_ops(cleaned[0]), "OK", None, "PRE_SPLIT", "NONE", (), ()
            )
        if profile.zero_initial_digit_zero and cleaned[0] in ZERO_INITIAL_DIGIT_ALIASES:
            return SequenceIngestResult(
                cleaned[0],
                (),
                (),
                ((),),
                (NormOp("zero_initial_digit_zero", cleaned[0], ZERO_TOKEN),),
                "OK",
                None,
                "PRE_SPLIT",
                "NONE",
                (),
                (),
            )
    if (
        clean_zero
        and len(cleaned) >= 2
        and cleaned[0] in ZERO_INITIAL_PREFIXES
        and not _custom_map_matches_prefix(cleaned[0], profile)
        and cleaned[1] not in ZERO_INITIAL_PREFIXES
    ):
        return SequenceIngestResult(
            " ".join(cleaned),
            tuple(cleaned),
            tuple(None for _ in cleaned),
            (),
            _zero_marker_ops(cleaned[0]),
            "REJECTED",
            "INVALID_ZERO_INITIAL_WITH_ONSET",
            "PRE_SPLIT",
            "NONE",
            tuple("REJECTED" for _ in cleaned),
            tuple("INVALID_ZERO_INITIAL_WITH_ONSET" for _ in cleaned),
            False,
        )
    return ingest_sequence(cleaned, profile)


def _empty_flags() -> Tuple[bool, bool, bool, bool, bool, bool, bool]:
    return (False, False, False, False, False, False, False)


# ---------------------------------------------------------------------------
# 1. SiniticIMVEV4Schema (default Sinitic schema)
# ---------------------------------------------------------------------------
class SiniticIMVEV4Schema:
    """6-slot Sinitic IMVE v4 schema (`[I0, I1, M, N0, N1, E]`) + tone + 7 flags."""

    name = "SiniticIMVEV4Schema"
    slot_names = IMVE_V4_SLOTS
    max_initial_slots = MAX_INITIAL_SLOTS
    max_final_slots = MAX_FINAL_SLOTS

    def __init__(self, default_profile: Optional[SourceProfile] = None) -> None:
        self.default_profile = default_profile or DEFAULT_PROFILE

    def encode_split(
        self,
        initial: Optional[Union[str, Sequence[str]]],
        final: Optional[Union[str, Sequence[str]]],
        tone: Optional[str] = None,
        *,
        source_profile: Optional[Union[SourceProfile, Mapping[str, Any]]] = None,
        promote_bare_sonorant: bool = False,
        tone_denominator_hint: Optional[str] = None,
    ) -> SyllableEncodeResult:
        """Encode pre-split `(initial, final, tone)` into canonical 6 IMVE slots."""
        profile = _to_profile(source_profile) if source_profile is not None else self.default_profile
        t_res = normalize_tone_token(
            tone,
            dataset_profile=profile.dataset_profile,
            variety=profile.variety,
            tone_denominator_hint=tone_denominator_hint,
        )
        t_val = t_res.citation_tone if t_res.denominator in ("comparable_chao", "explicit_neutral") else None

        ini_res = _ingest_part(initial, profile, clean_zero=True)
        fin_res = _ingest_part(final, profile, clean_zero=False)
        ops = ini_res.ops + fin_res.ops
        sconf = ini_res.slash_confidence if ini_res.slash_confidence != "NONE" else fin_res.slash_confidence
        split_truncated = bool(ini_res.candidates_truncated or fin_res.candidates_truncated)

        worst = _worst_status(ini_res.status, fin_res.status)
        if worst != "OK":
            fail = ini_res.failure_code if ini_res.status == worst else fin_res.failure_code
            bsrc = "AMBIGUOUS" if worst == "AMBIGUOUS" else ini_res.boundary_source
            return SyllableEncodeResult(
                status=worst,
                failure_code=fail,
                slots=None,
                tone=t_val,
                tone_result=t_res,
                flags=_empty_flags(),
                meta=EncodeMeta(
                    schema_name=self.name,
                    source_entry_origin="split_error",
                    boundary_source=bsrc,
                    slash_confidence=sconf,
                    ops=ops,
                    ambiguity_candidates=(
                        ini_res.ambiguity_candidates
                        if ini_res.status == "AMBIGUOUS"
                        else fin_res.ambiguity_candidates
                    ),
                    candidates_truncated=split_truncated,
                ),
            )

        ini_toks = list(ini_res.primary_tokens)
        ini_parsed = [p for p in ini_res.primary_parsed if p is not None]
        fin_toks = list(fin_res.primary_tokens)
        fin_parsed = [p for p in fin_res.primary_parsed if p is not None]

        syl_promoted = False
        bare_promoted = False
        origin = "split_fin_native"
        explicit_zero = _is_explicit_zero_initial_input(initial, profile)

        if not fin_toks:
            if not ini_toks:
                return SyllableEncodeResult(
                    "REJECTED", "EMPTY_SYLLABLE", None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, "split_empty", ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
                )
            if ini_parsed[-1].is_syllabic_consonant:
                fin_toks = [ini_toks.pop()]
                fin_parsed = [ini_parsed.pop()]
                syl_promoted = True
                origin = "split_ini_promoted"
            elif (
                promote_bare_sonorant
                and len(ini_toks) == 1
                and ini_parsed[-1].is_sonorant_consonant
                and ini_parsed[-1].base not in _GLIDE_CONSONANTS
            ):
                fin_toks = [ini_toks.pop()]
                fin_parsed = [ini_parsed.pop()]
                bare_promoted = True
                origin = "split_ini_bare_promoted"
            else:
                return SyllableEncodeResult(
                    "REJECTED",
                    "EMPTY_FINAL_BARE_CONSONANT",
                    None,
                    t_val,
                    t_res,
                    _empty_flags(),
                    EncodeMeta(self.name, "split_empty_final", ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
                )

        # R0-P1-03: unify word-initial glide convention between split and whole.
        if (
            profile.glide_initial_mode == "medial"
            and not explicit_zero
            and len(ini_toks) == 1
            and ini_parsed[0].base in _GLIDE_CONSONANTS
            and not ini_parsed[0].is_syllabic_consonant
            and fin_toks
            and len(fin_toks) + 1 <= MAX_FINAL_SLOTS
        ):
            moved = ini_toks.pop(0)
            moved_p = ini_parsed.pop(0)
            fin_toks.insert(0, moved)
            fin_parsed.insert(0, moved_p)
            ops = ops + (NormOp("glide_initial_as_medial", moved, f"M={moved}"),)
        elif (
            not ini_toks
            and not explicit_zero
            and profile.glide_initial_mode == "onset"
            and len(fin_toks) > 1
            and fin_parsed[0].base in _GLIDE_CONSONANTS
            and not fin_parsed[0].is_syllabic_consonant
        ):
            moved = fin_toks.pop(0)
            moved_p = fin_parsed.pop(0)
            ini_toks.append(moved)
            ini_parsed.append(moved_p)
            ops = ops + (NormOp("glide_initial_as_onset", moved, f"I0={moved}"),)

        if len(ini_toks) > MAX_INITIAL_SLOTS:
            return SyllableEncodeResult(
                "REJECTED", "OVERFLOW_INITIAL_SLOTS", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, origin, ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
            )
        if len(fin_toks) > MAX_FINAL_SLOTS:
            return SyllableEncodeResult(
                "REJECTED", "OVERFLOW_FINAL_SLOTS", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, origin, ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
            )

        # Role validation: onset tokens must be non-syllabic consonants; final must have a nucleus
        if any(not _is_onset_segment_valid(p) for p in ini_parsed):
            return SyllableEncodeResult(
                "REJECTED", "INVALID_ONSET_SEGMENT", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, origin, ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
            )
        if not any(_is_nucleus_capable(p) for p in fin_parsed):
            if any(p.is_non_syllabic_vowel for p in fin_parsed):
                return SyllableEncodeResult(
                    "REJECTED", "EMPTY_NUCLEUS_NON_SYLLABIC_ONLY", None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, origin, ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
                )
            if promote_bare_sonorant and len(fin_parsed) == 1 and fin_parsed[0].is_sonorant_consonant:
                bare_promoted = True
            else:
                return SyllableEncodeResult(
                    "REJECTED", "EMPTY_FINAL_BARE_CONSONANT", None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, origin, ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
                )

        align_err = _final_alignment_failure(fin_parsed, profile, msea=False)
        if align_err is not None:
            return SyllableEncodeResult(
                align_err[0], align_err[1], None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, origin, ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
            )

        if len(ini_toks) == 0:
            i0, i1 = ZERO_TOKEN, PAD_TOKEN
        elif len(ini_toks) == 1:
            i0, i1 = ini_toks[0], PAD_TOKEN
        else:
            i0, i1 = ini_toks[0], ini_toks[1]

        m_tok, n0_tok, n1_tok, e_tok = _assign_final_4slots(
            fin_toks,
            fin_parsed,
            msea=False,
            apical_medials=profile.apical_medials,
            final_alignment=profile.final_alignment,
        )
        parsed_by_slot: Dict[str, Optional[ParsedSegment]] = {
            tok: p for tok, p in zip(fin_toks, fin_parsed)
        }
        n0_parsed = parsed_by_slot.get(n0_tok)
        if not _is_assigned_nucleus_valid(n0_parsed, bare_promoted):
            return SyllableEncodeResult(
                "REJECTED", "INVALID_NUCLEUS_SEGMENT", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, origin, ops=ops, slash_confidence=sconf, candidates_truncated=split_truncated),
            )
        flags = _compute_flags(
            n0_parsed,
            parsed_by_slot.get(n1_tok),
            parsed_by_slot.get(e_tok),
            syllabic_cons_promoted=syl_promoted,
            bare_sonorant_promoted=bare_promoted,
        )
        slots = (i0, i1, m_tok, n0_tok, n1_tok, e_tok)
        bsrc = fin_res.boundary_source if ini_toks == [] else ini_res.boundary_source
        return SyllableEncodeResult(
            status="OK",
            failure_code=None,
            slots=slots,
            tone=t_val,
            tone_result=t_res,
            flags=flags,
            meta=EncodeMeta(
                schema_name=self.name,
                source_entry_origin=origin,
                boundary_source=bsrc,
                slash_confidence=sconf,
                ops=ops,
                candidates_truncated=split_truncated,
            ),
        )

    def encode_syllable(
        self,
        raw_syllable: Union[str, Sequence[str]],
        *,
        tone: Optional[str] = None,
        source_profile: Optional[Union[SourceProfile, Mapping[str, Any]]] = None,
        promote_bare_sonorant: bool = False,
        tone_denominator_hint: Optional[str] = None,
    ) -> SyllableEncodeResult:
        """Encode an unsegmented syllable string (or token sequence) into 6 IMVE slots."""
        profile = _to_profile(source_profile) if source_profile is not None else self.default_profile

        zero_marker: Optional[str] = None
        if isinstance(raw_syllable, str):
            if tone is None:
                body, extracted_tone, split_err = split_trailing_tone(raw_syllable)
                if (
                    split_err == "ANOMALOUS_DIGIT_IN_IPA"
                    and _is_zero_digit_marker_active(profile)
                    and _strip_leading_zero_initial_str(body, profile)[1] in ZERO_INITIAL_DIGIT_ALIASES
                ):
                    split_err = None
            else:
                body, extracted_tone, split_err = raw_syllable.strip(), tone, None
            t_res = normalize_tone_token(
                extracted_tone,
                dataset_profile=profile.dataset_profile,
                variety=profile.variety,
                tone_denominator_hint=tone_denominator_hint,
            )
            t_val = t_res.citation_tone if t_res.denominator in ("comparable_chao", "explicit_neutral") else None
            if split_err is not None:
                return SyllableEncodeResult(
                    "REJECTED", split_err, None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, "whole_syllable"),
                )
            body, zero_marker = _strip_leading_zero_initial_str(body, profile)
            z_ops = _zero_marker_ops(zero_marker)
            if zero_marker is not None and not body:
                return SyllableEncodeResult(
                    "REJECTED", "EMPTY_SYLLABLE", None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, "whole_syllable", ops=z_ops),
                )
            seq = ingest_sequence(body, profile)
        else:
            t_res = normalize_tone_token(
                tone,
                dataset_profile=profile.dataset_profile,
                variety=profile.variety,
                tone_denominator_hint=tone_denominator_hint,
            )
            t_val = t_res.citation_tone if t_res.denominator in ("comparable_chao", "explicit_neutral") else None
            rem_tokens, zero_marker = _strip_leading_zero_initial_seq(raw_syllable, profile)
            z_ops = _zero_marker_ops(zero_marker)
            if zero_marker is not None and not rem_tokens:
                return SyllableEncodeResult(
                    "REJECTED", "EMPTY_SYLLABLE", None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, "whole_syllable", boundary_source="PRE_SPLIT", ops=z_ops),
                )
            seq = ingest_sequence(rem_tokens, profile)

        all_ops = z_ops + seq.ops
        truncated = bool(seq.candidates_truncated)

        if seq.status != "OK":
            return SyllableEncodeResult(
                status=seq.status,
                failure_code=seq.failure_code,
                slots=None,
                tone=t_val,
                tone_result=t_res,
                flags=_empty_flags(),
                meta=EncodeMeta(
                    schema_name=self.name,
                    source_entry_origin="whole_syllable",
                    boundary_source=seq.boundary_source,
                    slash_confidence=seq.slash_confidence,
                    ops=all_ops,
                    candidates_truncated=truncated,
                    ambiguity_candidates=seq.ambiguity_candidates,
                ),
            )

        toks = list(seq.primary_tokens)
        parseds = [p for p in seq.primary_parsed if p is not None]
        ini_t, ini_p, fin_t, fin_p, bare_prom, split_err2 = _split_onset_final(
            toks, parseds, promote_bare_sonorant=promote_bare_sonorant
        )
        if split_err2 is not None:
            return SyllableEncodeResult(
                "REJECTED", split_err2, None, t_val, t_res, _empty_flags(),
                EncodeMeta(
                    self.name, "whole_syllable",
                    boundary_source=seq.boundary_source,
                    slash_confidence=seq.slash_confidence,
                    ops=all_ops,
                    candidates_truncated=truncated,
                ),
            )

        if zero_marker is not None and ini_t:
            if (
                len(ini_t) == 1
                and ini_p[0].base in _GLIDE_CONSONANTS
                and not ini_p[0].is_syllabic_consonant
            ):
                if len(fin_t) + 1 > MAX_FINAL_SLOTS:
                    return SyllableEncodeResult(
                        "REJECTED", "OVERFLOW_FINAL_SLOTS", None, t_val, t_res, _empty_flags(),
                        EncodeMeta(
                            self.name, "whole_syllable",
                            boundary_source=seq.boundary_source,
                            slash_confidence=seq.slash_confidence,
                            ops=all_ops,
                            candidates_truncated=truncated,
                        ),
                    )
                fin_t = [ini_t[0], *fin_t]
                fin_p = [ini_p[0], *fin_p]
                ini_t = []
                ini_p = []
            else:
                return SyllableEncodeResult(
                    "REJECTED", "INVALID_ZERO_INITIAL_WITH_ONSET", None, t_val, t_res, _empty_flags(),
                    EncodeMeta(
                        self.name, "whole_syllable",
                        boundary_source=seq.boundary_source,
                        slash_confidence=seq.slash_confidence,
                        ops=all_ops,
                        candidates_truncated=truncated,
                    ),
                )

        if (
            profile.glide_initial_mode == "medial"
            and zero_marker is None
            and len(ini_t) == 1
            and ini_p[0].base in _GLIDE_CONSONANTS
            and not ini_p[0].is_syllabic_consonant
            and len(fin_t) + 1 <= MAX_FINAL_SLOTS
        ):
            moved = ini_t.pop(0)
            moved_p = ini_p.pop(0)
            fin_t.insert(0, moved)
            fin_p.insert(0, moved_p)
            all_ops = all_ops + (NormOp("glide_initial_as_medial", moved, f"M={moved}"),)

        if len(ini_t) > MAX_INITIAL_SLOTS:
            return SyllableEncodeResult(
                "REJECTED", "OVERFLOW_INITIAL_SLOTS", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "whole_syllable", boundary_source=seq.boundary_source, ops=all_ops, candidates_truncated=truncated),
            )
        if len(fin_t) > MAX_FINAL_SLOTS:
            return SyllableEncodeResult(
                "REJECTED", "OVERFLOW_FINAL_SLOTS", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "whole_syllable", boundary_source=seq.boundary_source, ops=all_ops, candidates_truncated=truncated),
            )

        align_err = _final_alignment_failure(fin_p, profile, msea=False)
        if align_err is not None:
            return SyllableEncodeResult(
                align_err[0], align_err[1], None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "whole_syllable", boundary_source=seq.boundary_source, ops=all_ops, candidates_truncated=truncated),
            )

        if len(ini_t) == 0:
            i0, i1 = ZERO_TOKEN, PAD_TOKEN
        elif len(ini_t) == 1:
            i0, i1 = ini_t[0], PAD_TOKEN
        else:
            i0, i1 = ini_t[0], ini_t[1]

        if any(not _is_onset_segment_valid(p) for p in ini_p):
            return SyllableEncodeResult(
                "REJECTED", "INVALID_ONSET_SEGMENT", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "whole_syllable", boundary_source=seq.boundary_source, ops=all_ops, candidates_truncated=truncated),
            )
        m_tok, n0_tok, n1_tok, e_tok = _assign_final_4slots(
            fin_t,
            fin_p,
            msea=False,
            apical_medials=profile.apical_medials,
            final_alignment=profile.final_alignment,
        )
        p_map = {t: p for t, p in zip(fin_t, fin_p)}
        if not _is_assigned_nucleus_valid(p_map.get(n0_tok), bare_prom):
            return SyllableEncodeResult(
                "REJECTED", "INVALID_NUCLEUS_SEGMENT", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "whole_syllable", boundary_source=seq.boundary_source, ops=all_ops, candidates_truncated=truncated),
            )
        flags = _compute_flags(
            p_map.get(n0_tok),
            p_map.get(n1_tok),
            p_map.get(e_tok),
            syllabic_cons_promoted=False,
            bare_sonorant_promoted=bare_prom,
        )
        return SyllableEncodeResult(
            status="OK",
            failure_code=None,
            slots=(i0, i1, m_tok, n0_tok, n1_tok, e_tok),
            tone=t_val,
            tone_result=t_res,
            flags=flags,
            meta=EncodeMeta(
                schema_name=self.name,
                source_entry_origin="whole_syllable",
                boundary_source=seq.boundary_source,
                slash_confidence=seq.slash_confidence,
                ops=all_ops,
                candidates_truncated=truncated,
            ),
        )

    @staticmethod
    def decode(slots: Sequence[str]) -> Tuple[List[str], List[str]]:
        """Extract `(ini_toks, fin_toks)` from 6 IMVE v4 string slots."""
        if len(slots) != 6:
            raise ValueError(f"Expected 6 IMVE slots, got {len(slots)}")
        ini = [t for t in slots[:2] if t not in (PAD_TOKEN, ZERO_TOKEN)]
        fin = [t for t in slots[2:] if t != PAD_TOKEN]
        return ini, fin

    @classmethod
    def is_valid_canonical(
        cls,
        slots: Sequence[str],
        *,
        allow_bare_sonorant_nucleus: bool = False,
        apical_medials: bool = False,
        final_alignment: str = "unresolved",
    ) -> bool:
        """Structural & bijection check for canonical 6-slot IMVE v4."""
        if len(slots) != 6:
            return False
        s = tuple(slots)
        if any(t in (MASK_TOKEN, UNK_TOKEN) for t in s):
            return False
        if s[0] == PAD_TOKEN:
            return False
        if s[0] == ZERO_TOKEN and s[1] != PAD_TOKEN:
            return False
        if ZERO_TOKEN in s[1:]:
            return False
        if s[3] == PAD_TOKEN:  # N0 must be populated
            return False

        parsed_slots: List[Optional[ParsedSegment]] = []
        for t in s:
            if t in (PAD_TOKEN, ZERO_TOKEN):
                parsed_slots.append(None)
                continue
            try:
                parsed_slots.append(parse_canonical(t))
            except NonCanonicalSegmentError:
                return False

        # Onset slots must hold non-syllabic consonants
        for p_ini in parsed_slots[:2]:
            if p_ini is not None and not _is_onset_segment_valid(p_ini):
                return False

        # N0 must be nucleus-capable (or explicitly authorized bare sonorant consonant)
        p_n0 = parsed_slots[3]
        if p_n0 is None:
            return False
        if not _is_nucleus_capable(p_n0):
            if not (allow_bare_sonorant_nucleus and p_n0.is_sonorant_consonant):
                return False

        fin_toks = [t for t in s[2:] if t != PAD_TOKEN]
        fin_parsed = [p for p in parsed_slots[2:] if p is not None]
        if not fin_toks:
            return False
        return (
            _assign_final_4slots(
                fin_toks,
                fin_parsed,
                msea=False,
                apical_medials=apical_medials,
                final_alignment=final_alignment,
            )
            == s[2:]
        )

    @staticmethod
    def to_cg_expanded(slots: Sequence[str]) -> Tuple[str, ...]:
        """Optional many-to-one projection: `kʷ + a -> k + u + a` (NOT claimed bijective)."""
        if len(slots) != 6:
            raise ValueError(f"Expected 6 IMVE slots, got {len(slots)}")
        i0, i1, m_tok, n0, n1, e_tok = slots
        if i0 in (PAD_TOKEN, ZERO_TOKEN, MASK_TOKEN, UNK_TOKEN) or i1 != PAD_TOKEN or m_tok != PAD_TOKEN:
            return tuple(slots)
        p0 = parse_canonical(i0)
        for sec, med_v in (("lab_pal", "y"), ("labial", "u"), ("palatal", "i")):
            if sec in p0.secondary:
                new_sec = tuple(x for x in p0.secondary if x != sec)
                stripped = ParsedSegment(
                    base=p0.base,
                    pre=p0.pre,
                    voice_mod=p0.voice_mod,
                    laryngeal_ipa=p0.laryngeal_ipa,
                    secondary=new_sec,
                    nasal=p0.nasal,
                    rhotic=p0.rhotic,
                    friction=p0.friction,
                    shift=p0.shift,
                    duration=p0.duration,
                    syllabicity=p0.syllabicity,
                    release=p0.release,
                    phonation_style=p0.phonation_style,
                )
                return (render_canonical(stripped), PAD_TOKEN, med_v, n0, n1, e_tok)
        return tuple(slots)

    @staticmethod
    def to_cg_fused(slots: Sequence[str]) -> Tuple[str, ...]:
        """Optional many-to-one projection: `k + u/w + a -> kʷ + a` (merges `kʷ+a` & `k+w+a`)."""
        if len(slots) != 6:
            raise ValueError(f"Expected 6 IMVE slots, got {len(slots)}")
        i0, i1, m_tok, n0, n1, e_tok = slots
        if (
            i0 in (PAD_TOKEN, ZERO_TOKEN, MASK_TOKEN, UNK_TOKEN)
            or i1 != PAD_TOKEN
            or m_tok in (PAD_TOKEN, ZERO_TOKEN, MASK_TOKEN, UNK_TOKEN)
        ):
            return tuple(slots)
        p0 = parse_canonical(i0)
        pm = parse_canonical(m_tok)
        if not p0.is_consonant:
            return tuple(slots)
        sec_map = {"u": "labial", "w": "labial", "i": "palatal", "j": "palatal", "y": "lab_pal", "ɥ": "lab_pal"}
        sec = sec_map.get(pm.base)
        if sec is None or sec in p0.secondary:
            return tuple(slots)
        # Only fuse strictly unmodified (or non_syllabic glide) medial to prevent silent loss (e.g. ẙ)
        if (
            not pm.pre.is_default
            or pm.voice_mod != "none"
            or pm.laryngeal_ipa != "none"
            or pm.secondary != ()
            or pm.nasal
            or pm.rhotic
            or pm.friction != "none"
            or not pm.shift.is_default
            or pm.duration != "normal"
            or pm.syllabicity not in ("default", "non_syllabic")
            or pm.release != "default"
        ):
            return tuple(slots)
        new_sec = tuple(sorted((*p0.secondary, sec), key=lambda x: SECONDARY_RANK[x]))
        fused = ParsedSegment(
            base=p0.base,
            pre=p0.pre,
            voice_mod=p0.voice_mod,
            laryngeal_ipa=p0.laryngeal_ipa,
            secondary=new_sec,
            nasal=p0.nasal,
            rhotic=p0.rhotic,
            friction=p0.friction,
            shift=p0.shift,
            duration=p0.duration,
            syllabicity=p0.syllabicity,
            release=p0.release,
            phonation_style=p0.phonation_style,
        )
        return (render_canonical(fused), PAD_TOKEN, PAD_TOKEN, n0, n1, e_tok)


# ---------------------------------------------------------------------------
# 2. MSEASyllableSchema (9 slots: structured MinorSyllable + IMVE main)
# ---------------------------------------------------------------------------
class MSEASyllableSchema:
    """9-slot MSEA sesquisyllable schema: `[Pre_I, Pre_N, Pre_E, I0, I1, M, N0, N1, E]`."""

    name = "MSEASyllableSchema"
    slot_names = MSEA_SLOTS

    def __init__(self, default_profile: Optional[SourceProfile] = None) -> None:
        self.default_profile = default_profile or DEFAULT_PROFILE

    @staticmethod
    def _encode_minor(
        pre_toks: Sequence[str], pre_parsed: Sequence[ParsedSegment]
    ) -> Tuple[Optional[MinorSyllable], Optional[str]]:
        n = len(pre_toks)
        if n == 0:
            return MinorSyllable(), None
        if n == 1:
            if _is_nucleus_capable(pre_parsed[0]):
                return MinorSyllable(ZERO_TOKEN, pre_toks[0], PAD_TOKEN), None
            return MinorSyllable(pre_toks[0], PAD_TOKEN, PAD_TOKEN), None
        if n == 2:
            if _is_nucleus_capable(pre_parsed[0]) and pre_parsed[1].is_consonant and not pre_parsed[1].is_syllabic_consonant:
                return MinorSyllable(ZERO_TOKEN, pre_toks[0], pre_toks[1]), None
            if pre_parsed[0].is_consonant and not pre_parsed[0].is_syllabic_consonant and _is_nucleus_capable(pre_parsed[1]):
                return MinorSyllable(pre_toks[0], pre_toks[1], PAD_TOKEN), None
            return None, "INVALID_MINOR_SYLLABLE"
        if n == 3:
            if (
                pre_parsed[0].is_consonant
                and not pre_parsed[0].is_syllabic_consonant
                and _is_nucleus_capable(pre_parsed[1])
                and pre_parsed[2].is_consonant
                and not pre_parsed[2].is_syllabic_consonant
            ):
                return MinorSyllable(pre_toks[0], pre_toks[1], pre_toks[2]), None
            return None, "INVALID_MINOR_SYLLABLE"
        return None, "OVERFLOW_MINOR_SYLLABLE"

    def encode_syllable(
        self,
        raw_syllable: str,
        *,
        tone: Optional[str] = None,
        source_profile: Optional[Union[SourceProfile, Mapping[str, Any]]] = None,
        promote_bare_sonorant: bool = False,
        tone_denominator_hint: Optional[str] = None,
    ) -> SyllableEncodeResult:
        """Encode an MSEA mono- or sesquisyllable (`Cə.CV`, `CCV`, `CʷV`, `-kp`, `-c`)."""
        profile = _to_profile(source_profile) if source_profile is not None else self.default_profile
        if tone is None:
            body, extracted_tone, split_err = split_trailing_tone(raw_syllable)
            if (
                split_err == "ANOMALOUS_DIGIT_IN_IPA"
                and _is_zero_digit_marker_active(profile)
                and _strip_leading_zero_initial_str(body.split(".")[-1].strip(), profile)[1]
                in ZERO_INITIAL_DIGIT_ALIASES
            ):
                split_err = None
        else:
            body, extracted_tone, split_err = raw_syllable.strip(), tone, None

        t_res = normalize_tone_token(
            extracted_tone,
            dataset_profile=profile.dataset_profile,
            variety=profile.variety,
            tone_denominator_hint=tone_denominator_hint,
        )
        t_val = t_res.citation_tone if t_res.denominator in ("comparable_chao", "explicit_neutral") else None
        if split_err is not None:
            return SyllableEncodeResult(
                "REJECTED", split_err, None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole"),
            )

        parts = [p.strip() for p in body.split(".") if p.strip()]
        if not parts:
            return SyllableEncodeResult(
                "REJECTED", "EMPTY_SYLLABLE", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole"),
            )
        if len(parts) > 2:
            return SyllableEncodeResult(
                "REJECTED", "OVERFLOW_MINOR_SYLLABLE", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole"),
            )

        ops: List[NormOp] = []
        minor = MinorSyllable()
        bsrc = "EXPLICIT_DOT" if len(parts) == 2 else "LONGEST_MATCH"
        truncated = False

        if len(parts) == 2:
            pre_seq = ingest_sequence(parts[0], profile)
            ops.extend(pre_seq.ops)
            truncated = bool(pre_seq.candidates_truncated)
            if pre_seq.status != "OK":
                return SyllableEncodeResult(
                    pre_seq.status, pre_seq.failure_code, None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, "msea_whole", boundary_source=pre_seq.boundary_source, ops=tuple(ops), candidates_truncated=truncated),
                )
            minor_obj, m_err = self._encode_minor(
                pre_seq.primary_tokens, [p for p in pre_seq.primary_parsed if p is not None]
            )
            if m_err is not None or minor_obj is None:
                return SyllableEncodeResult(
                    "REJECTED", m_err, None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
                )
            minor = minor_obj
            main_raw = parts[1]
        else:
            main_raw = parts[0]

        main_raw, main_zero = _strip_leading_zero_initial_str(main_raw, profile)
        ops.extend(_zero_marker_ops(main_zero))
        if main_zero is not None and not main_raw:
            return SyllableEncodeResult(
                "REJECTED", "EMPTY_SYLLABLE", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
            )

        main_seq = ingest_sequence(main_raw, profile)
        ops.extend(main_seq.ops)
        truncated = truncated or bool(main_seq.candidates_truncated)
        if main_seq.status != "OK":
            return SyllableEncodeResult(
                main_seq.status, main_seq.failure_code, None, t_val, t_res, _empty_flags(),
                EncodeMeta(
                    self.name, "msea_whole",
                    boundary_source=main_seq.boundary_source,
                    ops=tuple(ops),
                    ambiguity_candidates=main_seq.ambiguity_candidates,
                    candidates_truncated=truncated,
                ),
            )
        if len(parts) == 1:
            bsrc = main_seq.boundary_source

        toks = list(main_seq.primary_tokens)
        parseds = [p for p in main_seq.primary_parsed if p is not None]
        ini_t, ini_p, fin_t, fin_p, bare_prom, s_err = _split_onset_final(
            toks, parseds, promote_bare_sonorant=promote_bare_sonorant
        )
        if s_err is not None:
            return SyllableEncodeResult(
                "REJECTED", s_err, None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
            )
        if main_zero is not None and ini_t:
            if (
                len(ini_t) == 1
                and ini_p[0].base in _GLIDE_CONSONANTS
                and not ini_p[0].is_syllabic_consonant
            ):
                if len(fin_t) + 1 > MAX_FINAL_SLOTS:
                    return SyllableEncodeResult(
                        "REJECTED", "OVERFLOW_FINAL_SLOTS", None, t_val, t_res, _empty_flags(),
                        EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
                    )
                fin_t = [ini_t[0], *fin_t]
                fin_p = [ini_p[0], *fin_p]
                ini_t = []
                ini_p = []
            else:
                return SyllableEncodeResult(
                    "REJECTED", "INVALID_ZERO_INITIAL_WITH_ONSET", None, t_val, t_res, _empty_flags(),
                    EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
                )
        if (
            profile.glide_initial_mode == "medial"
            and main_zero is None
            and len(ini_t) == 1
            and ini_p[0].base in _GLIDE_CONSONANTS
            and not ini_p[0].is_syllabic_consonant
            and len(fin_t) + 1 <= MAX_FINAL_SLOTS
        ):
            moved = ini_t.pop(0)
            moved_p = ini_p.pop(0)
            fin_t.insert(0, moved)
            fin_p.insert(0, moved_p)
            ops.append(NormOp("glide_initial_as_medial", moved, f"M={moved}"))
        if len(ini_t) > MAX_INITIAL_SLOTS:
            return SyllableEncodeResult(
                "REJECTED", "OVERFLOW_INITIAL_SLOTS", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
            )
        if len(fin_t) > MAX_FINAL_SLOTS:
            return SyllableEncodeResult(
                "REJECTED", "OVERFLOW_FINAL_SLOTS", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
            )

        align_err = _final_alignment_failure(fin_p, profile, msea=True)
        if align_err is not None:
            return SyllableEncodeResult(
                align_err[0], align_err[1], None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
            )

        if len(ini_t) == 0:
            i0, i1 = ZERO_TOKEN, PAD_TOKEN
        elif len(ini_t) == 1:
            i0, i1 = ini_t[0], PAD_TOKEN
        else:
            i0, i1 = ini_t[0], ini_t[1]

        if any(not _is_onset_segment_valid(p) for p in ini_p):
            return SyllableEncodeResult(
                "REJECTED", "INVALID_ONSET_SEGMENT", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
            )
        m_tok, n0_tok, n1_tok, e_tok = _assign_final_4slots(
            fin_t,
            fin_p,
            msea=True,
            apical_medials=profile.apical_medials,
            final_alignment=profile.final_alignment,
        )
        p_map = {t: p for t, p in zip(fin_t, fin_p)}
        if not _is_assigned_nucleus_valid(p_map.get(n0_tok), bare_prom):
            return SyllableEncodeResult(
                "REJECTED", "INVALID_NUCLEUS_SEGMENT", None, t_val, t_res, _empty_flags(),
                EncodeMeta(self.name, "msea_whole", boundary_source=bsrc, ops=tuple(ops), candidates_truncated=truncated),
            )
        flags = _compute_flags(
            p_map.get(n0_tok),
            p_map.get(n1_tok),
            p_map.get(e_tok),
            syllabic_cons_promoted=False,
            bare_sonorant_promoted=bare_prom,
        )
        slots = (*minor.as_tuple(), i0, i1, m_tok, n0_tok, n1_tok, e_tok)
        return SyllableEncodeResult(
            status="OK",
            failure_code=None,
            slots=slots,
            tone=t_val,
            tone_result=t_res,
            flags=flags,
            meta=EncodeMeta(
                schema_name=self.name,
                source_entry_origin="msea_whole",
                boundary_source=bsrc,
                slash_confidence=main_seq.slash_confidence,
                ops=tuple(ops),
                minor_syllable=minor,
                candidates_truncated=truncated,
            ),
        )

    @staticmethod
    def is_valid_canonical(
        slots: Sequence[str],
        *,
        allow_bare_sonorant_nucleus: bool = False,
        apical_medials: bool = False,
        final_alignment: str = "unresolved",
    ) -> bool:
        """Role-aware canonical validation of all 9 MSEA slots `[Pre_I, Pre_N, Pre_E, I0..E]`."""
        if len(slots) != 9:
            return False
        s = tuple(slots)
        if any(t in (MASK_TOKEN, UNK_TOKEN) for t in s):
            return False

        # Validate structured minor syllable `[Pre_I, Pre_N, Pre_E]`
        pre_i, pre_n, pre_e = s[:3]
        if pre_n == ZERO_TOKEN or pre_e == ZERO_TOKEN:
            return False
        if pre_i == ZERO_TOKEN and pre_n == PAD_TOKEN:
            return False
        if pre_i == PAD_TOKEN and (pre_n != PAD_TOKEN or pre_e != PAD_TOKEN):
            return False
        if pre_n == PAD_TOKEN and pre_e != PAD_TOKEN:
            return False
        if not (pre_i == PAD_TOKEN and pre_n == PAD_TOKEN and pre_e == PAD_TOKEN):
            pre_toks: List[str] = []
            pre_parsed: List[ParsedSegment] = []
            for t in (pre_i, pre_n, pre_e):
                if t in (PAD_TOKEN, ZERO_TOKEN):
                    continue
                try:
                    p = parse_canonical(t)
                    if render_canonical(p) != t:
                        return False
                except NonCanonicalSegmentError:
                    return False
                pre_toks.append(t)
                pre_parsed.append(p)
            re_minor, err = MSEASyllableSchema._encode_minor(pre_toks, pre_parsed)
            if err is not None or re_minor is None or re_minor.as_tuple() != (pre_i, pre_n, pre_e):
                return False

        # Validate main 6 slots using MSEA coda set & role-aware canonical rules
        main = s[3:]
        if main[0] == PAD_TOKEN or (main[0] == ZERO_TOKEN and main[1] != PAD_TOKEN):
            return False
        if ZERO_TOKEN in main[1:] or main[3] == PAD_TOKEN:
            return False
        parsed_main: List[Optional[ParsedSegment]] = []
        for t in main:
            if t in (PAD_TOKEN, ZERO_TOKEN):
                parsed_main.append(None)
                continue
            try:
                p = parse_canonical(t)
                if render_canonical(p) != t:
                    return False
                parsed_main.append(p)
            except NonCanonicalSegmentError:
                return False
        for p_ini in parsed_main[:2]:
            if p_ini is not None and not _is_onset_segment_valid(p_ini):
                return False
        p_n0 = parsed_main[3]
        if p_n0 is None:
            return False
        if not _is_nucleus_capable(p_n0):
            if not (allow_bare_sonorant_nucleus and p_n0.is_sonorant_consonant):
                return False
        fin_toks = [t for t in main[2:] if t != PAD_TOKEN]
        fin_parsed = [p for p in parsed_main[2:] if p is not None]
        if not fin_toks:
            return False
        return (
            _assign_final_4slots(
                fin_toks,
                fin_parsed,
                msea=True,
                apical_medials=apical_medials,
                final_alignment=final_alignment,
            )
            == main[2:]
        )

    @staticmethod
    def decode(slots: Sequence[str]) -> Tuple[MinorSyllable, List[str], List[str]]:
        if len(slots) != 9:
            raise ValueError(f"Expected 9 MSEA slots, got {len(slots)}")
        minor = MinorSyllable(slots[0], slots[1], slots[2])
        ini = [t for t in slots[3:5] if t not in (PAD_TOKEN, ZERO_TOKEN)]
        fin = [t for t in slots[5:] if t != PAD_TOKEN]
        return minor, ini, fin


# ---------------------------------------------------------------------------
# 3. GenericAlignedSlotSchema (multi-syllable words & CLDF `+` segments)
# ---------------------------------------------------------------------------
class GenericAlignedSlotSchema:
    """Configurable cross-family / multi-syllable aligned word schema (`+` boundaries)."""

    name = "GenericAlignedSlotSchema"

    def __init__(
        self,
        max_onset: int = 3,
        max_nucleus: int = 2,
        max_coda: int = 3,
        morpheme_sep: str = "+",
        default_profile: Optional[SourceProfile] = None,
    ) -> None:
        if max_onset < 1:
            raise ValueError(f"max_onset must be >= 1, got {max_onset}")
        if max_nucleus < 1:
            raise ValueError(f"max_nucleus must be >= 1, got {max_nucleus}")
        if max_coda < 0:
            raise ValueError(f"max_coda must be >= 0, got {max_coda}")
        self.max_onset = max_onset
        self.max_nucleus = max_nucleus
        self.max_coda = max_coda
        self.morpheme_sep = morpheme_sep
        self.default_profile = default_profile or DEFAULT_PROFILE

    def _align_one_syllable(
        self,
        toks: Sequence[str],
        parseds: Sequence[ParsedSegment],
        tone_res: ToneIngestResult,
        *,
        profile: Optional[SourceProfile] = None,
        promote_bare_sonorant: bool = False,
    ) -> GenericSyllableSlots:
        cit = tone_res.citation_tone
        surf = tone_res.surface_tone
        prof = profile or self.default_profile
        if not toks:
            return GenericSyllableSlots(
                (PAD_TOKEN,) * self.max_onset,
                (PAD_TOKEN,) * self.max_nucleus,
                (PAD_TOKEN,) * self.max_coda,
                cit, surf, tone_res, _empty_flags(), "REJECTED", "EMPTY_SYLLABLE",
            )

        # R0-P1-02/06: reject unresolved final alignment before slot projection.
        for idx in range(len(parseds) - 1):
            p0, p1 = parseds[idx], parseds[idx + 1]
            if (
                p0.base in APICAL_VOWEL_BASES
                and not p0.is_non_syllabic_vowel
                and p1.is_vowel
                and not p1.is_non_syllabic_vowel
                and not prof.apical_medials
            ):
                return GenericSyllableSlots(
                    (PAD_TOKEN,) * self.max_onset,
                    (PAD_TOKEN,) * self.max_nucleus,
                    (PAD_TOKEN,) * self.max_coda,
                    cit, surf, tone_res, _empty_flags(), "AMBIGUOUS", "AMBIGUOUS_APICAL_MEDIAL",
                )
            if (
                prof.final_alignment == "unresolved"
                and p0.is_vowel
                and p1.is_vowel
                and not p0.is_non_syllabic_vowel
                and not p1.is_non_syllabic_vowel
                and p0.base in _HIGH_MEDIAL_VOWELS
                and p1.base in _HIGH_MEDIAL_VOWELS
                and p0.duration == "normal"
                and p1.duration == "normal"
            ):
                return GenericSyllableSlots(
                    (PAD_TOKEN,) * self.max_onset,
                    (PAD_TOKEN,) * self.max_nucleus,
                    (PAD_TOKEN,) * self.max_coda,
                    cit, surf, tone_res, _empty_flags(), "AMBIGUOUS", "AMBIGUOUS_FINAL_ALIGNMENT",
                )

        # Find contiguous nucleus span (strictly syllabic vowels or syllabic consonants)
        nuc_indices = [i for i, p in enumerate(parseds) if _is_nucleus_capable(p)]

        bare_prom = False
        if not nuc_indices:
            if any(p.is_non_syllabic_vowel for p in parseds):
                return GenericSyllableSlots(
                    (PAD_TOKEN,) * self.max_onset,
                    (PAD_TOKEN,) * self.max_nucleus,
                    (PAD_TOKEN,) * self.max_coda,
                    cit, surf, tone_res, _empty_flags(), "REJECTED", "EMPTY_NUCLEUS_NON_SYLLABIC_ONLY",
                )
            if promote_bare_sonorant and parseds[-1].is_sonorant_consonant:
                nuc_start = len(toks) - 1
                nuc_end = len(toks)
                bare_prom = True
            else:
                return GenericSyllableSlots(
                    (PAD_TOKEN,) * self.max_onset,
                    (PAD_TOKEN,) * self.max_nucleus,
                    (PAD_TOKEN,) * self.max_coda,
                    cit, surf, tone_res, _empty_flags(), "REJECTED", "EMPTY_FINAL_BARE_CONSONANT",
                )
        else:
            nuc_start = nuc_indices[0]
            nuc_end = nuc_start + 1
            while (
                nuc_end < len(parseds)
                and _is_nucleus_capable(parseds[nuc_end])
                and not parseds[nuc_end].is_non_syllabic_vowel
            ):
                nuc_end += 1
            if (
                prof.glide_initial_mode == "medial"
                and nuc_start == 1
                and parseds[0].base in _GLIDE_CONSONANTS
                and not parseds[0].is_syllabic_consonant
                and nuc_end - 1 <= self.max_nucleus
            ):
                nuc_start = 0
            # If > max_nucleus vowels, spill leading medial into onset or trailing offglide into coda
            while nuc_end - nuc_start > self.max_nucleus:
                if _is_medial_candidate(parseds[nuc_start], apical_medials=prof.apical_medials) and nuc_start < self.max_onset:
                    nuc_start += 1
                else:
                    nuc_end -= 1

        ons_t = list(toks[:nuc_start])
        nuc_t = list(toks[nuc_start:nuc_end])
        nuc_p = list(parseds[nuc_start:nuc_end])
        cod_t = list(toks[nuc_end:])
        cod_p = list(parseds[nuc_end:])

        if len(ons_t) > self.max_onset:
            return GenericSyllableSlots(
                (PAD_TOKEN,) * self.max_onset, (PAD_TOKEN,) * self.max_nucleus,
                (PAD_TOKEN,) * self.max_coda, cit, surf, tone_res, _empty_flags(),
                "REJECTED", "OVERFLOW_INITIAL_SLOTS",
            )
        if len(nuc_t) > self.max_nucleus:
            return GenericSyllableSlots(
                (PAD_TOKEN,) * self.max_onset, (PAD_TOKEN,) * self.max_nucleus,
                (PAD_TOKEN,) * self.max_coda, cit, surf, tone_res, _empty_flags(),
                "REJECTED", "OVERFLOW_NUCLEUS_SLOTS",
            )
        if len(cod_t) > self.max_coda:
            return GenericSyllableSlots(
                (PAD_TOKEN,) * self.max_onset, (PAD_TOKEN,) * self.max_nucleus,
                (PAD_TOKEN,) * self.max_coda, cit, surf, tone_res, _empty_flags(),
                "REJECTED", "OVERFLOW_FINAL_SLOTS",
            )

        if not ons_t:
            ons_pad = (ZERO_TOKEN,) + (PAD_TOKEN,) * (self.max_onset - 1)
        else:
            ons_pad = tuple(ons_t) + (PAD_TOKEN,) * (self.max_onset - len(ons_t))
        nuc_pad = tuple(nuc_t) + (PAD_TOKEN,) * (self.max_nucleus - len(nuc_t))
        cod_pad = tuple(cod_t) + (PAD_TOKEN,) * (self.max_coda - len(cod_t))

        flags = _compute_flags(
            nuc_p[0] if nuc_p else None,
            nuc_p[1] if len(nuc_p) > 1 else None,
            cod_p[-1] if cod_p else None,
            bare_sonorant_promoted=bare_prom,
        )
        return GenericSyllableSlots(
            onset=ons_pad,
            nucleus=nuc_pad,
            coda=cod_pad,
            citation_tone=cit,
            surface_tone=surf,
            tone_result=tone_res,
            flags=flags,
            status="OK",
            failure_code=None,
        )

    def encode_cldf_segments(
        self,
        segments_str: str,
        *,
        dataset_profile: Optional[str] = None,
        variety: Optional[str] = None,
        source_profile: Optional[Union[SourceProfile, Mapping[str, Any]]] = None,
        promote_bare_sonorant: bool = False,
    ) -> WordEncodeResult:
        """Encode a CLDF space-separated `Segments` cell with `+` morpheme/syllable separators."""
        base_prof = _to_profile(source_profile) if source_profile is not None else self.default_profile
        profile = (
            replace(
                base_prof,
                dataset_profile=dataset_profile or base_prof.dataset_profile,
                variety=variety or base_prof.variety,
            )
            if (dataset_profile or variety)
            else base_prof
        )

        raw_parts = [t for t in segments_str.strip().split() if t and t != "_"]
        groups: List[List[str]] = [[]]
        for tok in raw_parts:
            if tok == self.morpheme_sep:
                if groups[-1]:
                    groups.append([])
            else:
                groups[-1].append(tok)
        groups = [g for g in groups if g]

        if not groups:
            return WordEncodeResult("REJECTED", "EMPTY_SYLLABLE", (), (), segments_str)

        ops: List[NormOp] = []
        out_syls: List[GenericSyllableSlots] = []
        overall = "OK"
        first_fail: Optional[str] = None

        for grp in groups:
            seg_toks: List[str] = []
            seg_parseds: List[ParsedSegment] = []
            tone_raws: List[str] = []
            grp_status = "OK"
            grp_fail: Optional[str] = None
            grp_zero_marker: Optional[str] = None
            saw_seg_token = False
            cmap_srcs = {src for src, _ in profile.custom_char_map}

            for tok in grp:
                if not saw_seg_token:
                    is_zero_tok = tok in ZERO_INITIAL_PREFIXES or (
                        _is_zero_digit_marker_active(profile)
                        and tok in ZERO_INITIAL_DIGIT_ALIASES
                    )
                    if is_zero_tok and tok not in cmap_srcs:
                        saw_seg_token = True
                        grp_zero_marker = tok
                        ops.extend(_zero_marker_ops(tok))
                        continue
                    if (
                        tok in ZERO_INITIAL_DIGIT_ALIASES
                        and not _is_zero_digit_marker_active(profile)
                        and tok not in cmap_srcs
                    ):
                        # Fail closed as a digit-bearing segment (not as a tone token).
                        saw_seg_token = True
                        seq = ingest_sequence(tok, profile)
                        ops.extend(seq.ops)
                        if seq.status != "OK":
                            grp_status = _worst_status(grp_status, seq.status)
                            grp_fail = seq.failure_code or seq.status
                        continue
                if is_cldf_tone_token(tok, profile.dataset_profile):
                    tone_raws.append(tok)
                    continue
                if not saw_seg_token:
                    saw_seg_token = True
                if "/" in tok:
                    rhs, _, fail, op = resolve_cldf_segment_slash(tok, profile.dataset_profile)
                    if op is not None:
                        ops.append(op)
                    if fail is not None or rhs is None:
                        grp_status = _worst_status(grp_status, "REJECTED")
                        grp_fail = grp_fail or fail
                        continue
                    sub_res = ingest_sequence(rhs, profile)
                else:
                    sub_res = ingest_sequence(tok, profile)
                ops.extend(sub_res.ops)
                if sub_res.status != "OK":
                    if STATUS_PRIORITY[sub_res.status] > STATUS_PRIORITY[grp_status]:
                        grp_status = sub_res.status
                        grp_fail = sub_res.failure_code
                else:
                    seg_toks.extend(sub_res.primary_tokens)
                    seg_parseds.extend(p for p in sub_res.primary_parsed if p is not None)

            # Validate ALL tone tokens in the group (never silently drop earlier tones!)
            tone_results = [
                normalize_tone_token(
                    tr,
                    dataset_profile=profile.dataset_profile,
                    variety=profile.variety,
                )
                for tr in tone_raws
            ]
            if not tone_results:
                t_res = normalize_tone_token(
                    None, dataset_profile=profile.dataset_profile, variety=profile.variety
                )
            else:
                bad_tones = [r for r in tone_results if r.status != "OK"]
                worst_t = (
                    max(bad_tones, key=lambda r: STATUS_PRIORITY[r.status])
                    if bad_tones
                    else tone_results[-1]
                )
                t_res = worst_t
                if bad_tones and STATUS_PRIORITY[worst_t.status] > STATUS_PRIORITY[grp_status]:
                    grp_status = worst_t.status
                    grp_fail = worst_t.failure_code
                # MULTIPLE_TONES_IN_SYLLABLE is REJECTED: outranks UNKNOWN tone errors (e.g. `a ⁵/⁶ ⁵³`),
                # while preserving an earlier REJECTED tone error (e.g. `a ²/ ⁵³` -> EMPTY_SLASH_TARGET).
                if len(tone_results) > 1 and STATUS_PRIORITY["REJECTED"] > STATUS_PRIORITY[grp_status]:
                    grp_status = "REJECTED"
                    grp_fail = "MULTIPLE_TONES_IN_SYLLABLE"

            if grp_status != "OK":
                out_syls.append(
                    GenericSyllableSlots(
                        (PAD_TOKEN,) * self.max_onset,
                        (PAD_TOKEN,) * self.max_nucleus,
                        (PAD_TOKEN,) * self.max_coda,
                        t_res.citation_tone,
                        t_res.surface_tone,
                        t_res,
                        _empty_flags(),
                        grp_status,
                        grp_fail,
                    )
                )
            else:
                gs_cldf = self._align_one_syllable(
                    seg_toks,
                    seg_parseds,
                    t_res,
                    profile=profile,
                    promote_bare_sonorant=promote_bare_sonorant,
                )
                if grp_zero_marker is not None and gs_cldf.status == "OK" and gs_cldf.onset[0] != ZERO_TOKEN:
                    ons_real = [t for t in gs_cldf.onset if t not in (PAD_TOKEN, ZERO_TOKEN)]
                    only_medial_glide = (
                        len(ons_real) == 1
                        and (
                            parse_canonical(ons_real[0]).base in _GLIDE_CONSONANTS
                            or parse_canonical(ons_real[0]).is_non_syllabic_vowel
                        )
                    )
                    if not only_medial_glide:
                        gs_cldf = GenericSyllableSlots(
                            (PAD_TOKEN,) * self.max_onset,
                            (PAD_TOKEN,) * self.max_nucleus,
                            (PAD_TOKEN,) * self.max_coda,
                            t_res.citation_tone,
                            t_res.surface_tone,
                            t_res,
                            _empty_flags(),
                            "REJECTED",
                            "INVALID_ZERO_INITIAL_WITH_ONSET",
                        )
                out_syls.append(gs_cldf)

            cur = out_syls[-1]
            if _entry_rank(cur.status, cur.failure_code) > _entry_rank(overall, first_fail):
                overall = cur.status
                first_fail = cur.failure_code

        return WordEncodeResult(overall, first_fail, tuple(out_syls), tuple(ops), segments_str)

    def encode_word(
        self,
        raw_word: str,
        *,
        source_profile: Optional[Union[SourceProfile, Mapping[str, Any]]] = None,
        promote_bare_sonorant: bool = False,
    ) -> WordEncodeResult:
        """Encode a `+`-separated unsegmented multi-syllable word string."""
        profile = _to_profile(source_profile) if source_profile is not None else self.default_profile
        raw_syls = [p.strip() for p in raw_word.split(self.morpheme_sep) if p.strip()]
        if not raw_syls:
            return WordEncodeResult("REJECTED", "EMPTY_SYLLABLE", (), (), raw_word)

        ops: List[NormOp] = []
        out_syls: List[GenericSyllableSlots] = []
        overall = "OK"
        first_fail: Optional[str] = None

        for piece in raw_syls:
            body, raw_t, split_err = split_trailing_tone(piece)
            if (
                split_err == "ANOMALOUS_DIGIT_IN_IPA"
                and _is_zero_digit_marker_active(profile)
                and _strip_leading_zero_initial_str(body, profile)[1] in ZERO_INITIAL_DIGIT_ALIASES
            ):
                split_err = None
            t_res = normalize_tone_token(
                raw_t, dataset_profile=profile.dataset_profile, variety=profile.variety
            )
            if split_err is not None:
                gs = GenericSyllableSlots(
                    (PAD_TOKEN,) * self.max_onset, (PAD_TOKEN,) * self.max_nucleus,
                    (PAD_TOKEN,) * self.max_coda, t_res.citation_tone, t_res.surface_tone,
                    t_res, _empty_flags(), "REJECTED", split_err,
                )
            else:
                body, w_zero = _strip_leading_zero_initial_str(body, profile)
                ops.extend(_zero_marker_ops(w_zero))
                if w_zero is not None and not body:
                    gs = GenericSyllableSlots(
                        (PAD_TOKEN,) * self.max_onset, (PAD_TOKEN,) * self.max_nucleus,
                        (PAD_TOKEN,) * self.max_coda, t_res.citation_tone, t_res.surface_tone,
                        t_res, _empty_flags(), "REJECTED", "EMPTY_SYLLABLE",
                    )
                else:
                    seq = ingest_sequence(body, profile)
                    ops.extend(seq.ops)
                    if seq.status != "OK":
                        gs = GenericSyllableSlots(
                            (PAD_TOKEN,) * self.max_onset, (PAD_TOKEN,) * self.max_nucleus,
                            (PAD_TOKEN,) * self.max_coda, t_res.citation_tone, t_res.surface_tone,
                            t_res, _empty_flags(), seq.status, seq.failure_code,
                        )
                    else:
                        gs = self._align_one_syllable(
                            seq.primary_tokens,
                            [p for p in seq.primary_parsed if p is not None],
                            t_res,
                            profile=profile,
                            promote_bare_sonorant=promote_bare_sonorant,
                        )
                        if w_zero is not None and gs.status == "OK" and gs.onset[0] != ZERO_TOKEN:
                            ons_real = [t for t in gs.onset if t not in (PAD_TOKEN, ZERO_TOKEN)]
                            only_medial_glide = (
                                len(ons_real) == 1
                                and (
                                    parse_canonical(ons_real[0]).base in _GLIDE_CONSONANTS
                                    or parse_canonical(ons_real[0]).is_non_syllabic_vowel
                                )
                            )
                            if not only_medial_glide:
                                gs = GenericSyllableSlots(
                                    (PAD_TOKEN,) * self.max_onset, (PAD_TOKEN,) * self.max_nucleus,
                                    (PAD_TOKEN,) * self.max_coda, t_res.citation_tone, t_res.surface_tone,
                                    t_res, _empty_flags(), "REJECTED", "INVALID_ZERO_INITIAL_WITH_ONSET",
                                )
            out_syls.append(gs)
            if _entry_rank(gs.status, gs.failure_code) > _entry_rank(overall, first_fail):
                overall = gs.status
                first_fail = gs.failure_code

        return WordEncodeResult(overall, first_fail, tuple(out_syls), tuple(ops), raw_word)


__all__ = [
    "EncodeMeta",
    "GenericAlignedSlotSchema",
    "GenericSyllableSlots",
    "IMVE_V4_SLOTS",
    "MASK_TOKEN",
    "MAX_FINAL_SLOTS",
    "MAX_INITIAL_SLOTS",
    "MSEA_SLOTS",
    "MSEASyllableSchema",
    "MinorSyllable",
    "PAD_TOKEN",
    "SYLLABLE_FLAG_NAMES",
    "SiniticIMVEV4Schema",
    "SyllableEncodeResult",
    "UNK_TOKEN",
    "WordEncodeResult",
    "ZERO_TOKEN",
]
