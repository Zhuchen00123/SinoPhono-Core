"""Lossy logged ingestion, two-stage sequence splitting, and slash/tone normalization (`sinophono` v4.0).

Strictly separates ingestion (`ingest_segment`, `ingest_sequence`) from the
strict bijection (`parse_canonical` <-> `render_canonical`) in `sinophono_core.inventory`.
Zero external data files, zero prohibited GPL imports, pure stdlib.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from dataclasses import dataclass, field, replace
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

from .inventory import (
    ALL_KNOWN_POST_MOD_CHARS,
    ASP_SUP,
    BASE_ALIASES,
    BASE_SPECS,
    BASES_LONGEST_FIRST,
    BREATHY_CONS_SUP,
    BREATHY_VOWEL_COMB,
    CHAR_TO_PRENASAL,
    CHAR_TO_RELEASE,
    CHAR_TO_SECONDARY,
    CHAR_TO_SHIFT,
    COMPOUND_ALIASES,
    CREAKY_COMB,
    DEVOICED_ABOVE,
    DEVOICED_BELOW,
    DOT_ABOVE_RIGHT,
    DUAL_ATTACH_CHARS,
    EJECTIVE_SUP,
    EXTRA_SHORT_COMB,
    FRIC_CORONAL_ALIAS,
    FRIC_CORONAL_COMB,
    FRIC_LABIAL_SUP,
    GLOTTAL_SUP,
    HALF_LONG_CHAR,
    LONG_CHAR,
    NASAL_BASE_TO_PLACE,
    NASAL_COMB,
    NON_SYLLABIC_COMB,
    NonCanonicalSegmentError,
    OBSTRUENT_MANNERS,
    PRE_ASP_CHAR,
    PRE_GLOTTAL_CHAR,
    PRECOMPOSED_NASAL_DECODE,
    ParsedSegment,
    PreModifiers,
    RETRACTED_VARIANT_CHAR,
    REVOICED_CHAR,
    RHOTIC_CHAR,
    SECONDARY_RANK,
    SHIFT_AXIS_ORDER,
    SHIFT_SPACING_VARIANTS,
    SHIFT_TO_CHAR,
    SLOT1_ONLY_PRENASAL_CHARS,
    SLOT1_PRE_CHARS,
    SONORANT_CONS_MANNERS,
    SYLLABIC_ABOVE,
    SYLLABIC_BELOW,
    ShiftModifiers,
    TIEBAR_CHARS,
    UNSUPPORTED_BASE_SET,
    VOWEL_BASES,
    find_unsupported_ipa_symbols,
    render_canonical,
    validate_segment,
)

NORM_PROFILES: Tuple[str, ...] = (
    "NARROW_EXACT",
    "CANONICAL_SINOSPHERE",
    "BROAD_PHONEMIC",
)

# R0-B versioned profile contract. Legacy behaviour remains the default so
# frozen v3/v4 callers keep byte-identical semantics; R0-B strict callers opt in
# via SourceProfile.r0b_profile(...) or profile_contract_version="r0b-v1".
PROFILE_CONTRACT_VERSIONS: Tuple[str, ...] = ("legacy-v4", "r0b-v1")
FINAL_ALIGNMENT_MODES: Tuple[str, ...] = ("unresolved", "medial_first", "nucleus_first")
RETROFLEX_MODES: Tuple[str, ...] = (
    "legacy_merge",
    "apical_postalveolar",
    "retroflex",
)
GLIDE_INITIAL_MODES: Tuple[str, ...] = ("onset", "medial")
SEGMENT_SLASH_DATASET_PROFILES: FrozenSet[str] = frozenset(
    {"beidazihui", "beidasinitic", "houchinese"}
)

# Status priority for exclusive bucketing: REJECTED > UNKNOWN > AMBIGUOUS > OK
STATUS_PRIORITY: Dict[str, int] = {
    "OK": 0,
    "AMBIGUOUS": 1,
    "UNKNOWN": 2,
    "REJECTED": 3,
}

# Tone symbol conversion tables
CHAO_LETTER_TO_DIGIT: Dict[str, str] = {
    "˩": "1",
    "˨": "2",
    "˧": "3",
    "˦": "4",
    "˥": "5",
}
SUPERSCRIPT_TO_DIGIT: Dict[str, str] = {
    "⁰": "0",
    "¹": "1",
    "²": "2",
    "³": "3",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
}
SUBSCRIPT_TO_DIGIT: Dict[str, str] = {
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
}
CHAO_LETTER_RE = re.compile(r"[˥˦˧˨˩]")
TRAILING_CHAO_LETTERS_RE = re.compile(r"[˥˦˧˨˩]+(?:[ʔˀ]+[˥˦˧˨˩]*)*$")
TRAILING_SUP_DIGITS_RE = re.compile(r"[⁰¹²³⁴⁵]+$")
_TRAILING_EXTENDED_DIGIT_TONE_RE = re.compile(
    r"(?:[0-5](?:[ʔˀ]*[0-5]){0,2}|[⁰¹²³⁴⁵](?:[ʔˀ]*[⁰¹²³⁴⁵]){0,2}|"
    r"[₀₁₂₃₄₅](?:[ʔˀ]*[₀₁₂₃₄₅]){0,2})[ʔˀ]*$"
)
TRAILING_ASCII_TONE_RE = re.compile(r"[0-5]{1,3}$")
VALID_CHAO_RE = re.compile(r"^[1-5]{1,3}$")
RAW_TONE_DIGITS_RE = re.compile(r"^[0-5]{1,3}$")
ZYYY_CLASS_RE = re.compile(r"^[PQRS][¹²³0-9]?$")
ASCII_DIGIT_RE = re.compile(r"[0-9]")
HMONG_RPA_TONE_FINALS = frozenset({"b", "j", "v", "s", "g", "m", "d"})
EXPLICIT_NEUTRAL_LABELS = frozenset({"輕聲", "轻声", "neutral", "NEUTRAL"})

# Single-codepoint unambiguous glyph aliases applied BEFORE longest-match (`ɡb -> gb`)
_SINGLE_CHAR_BASE_ALIASES: Dict[str, str] = {
    "\u0261": "g",  # ɡ -> g
    "\u0277": "ʊ",  # ɷ -> ʊ
    "\u0269": "ɪ",  # ɩ -> ɪ
    "\u029a": "ɞ",  # ʚ -> ɞ
    "\u0131": "i",  # ı -> i
    "\u0237": "j",  # ȷ -> j
    "\u0241": "ʔ",  # Ɂ -> ʔ
    "\u1d1c": "ʊ",  # ᴜ -> ʊ
}

# Opt-in superscript weak glide vowels -> canonical non-syllabic vowels (`u̯`, `i̯`)
SUPERSCRIPT_GLIDE_VOWEL_MAP: Dict[str, str] = {
    "\u1d58": "u\u032f",  # ᵘ -> u̯
    "\u2071": "i\u032f",  # ⁱ -> i̯
}

# Opt-in Sinological ASCII uppercase vowel shorthands (e.g. dialect tables typing A/E for ᴀ/ᴇ)
SINOLOGICAL_UPPERCASE_VOWEL_MAP: Dict[str, str] = {
    "A": "ᴀ",
    "E": "ᴇ",
    "Y": "ʏ",
    "I": "ɪ",
    "\u00c3": "ᴀ\u0303",  # Ã -> ᴀ̃
    "\u1ebc": "ᴇ\u0303",  # Ẽ -> ᴇ̃
    "\u0114": "ᴇ\u0306",  # Ĕ -> ᴇ̆
    "\u0102": "ᴀ\u0306",  # Ă -> ᴀ̆
}

# Opt-in legacy Sinological/Chao aspiration marks (excludes IPA ejective U+02BC `ʼ`!)
LEGACY_ASPIRATION_CHARS: Tuple[str, ...] = (
    "\u02bb",  # ʻ modifier letter turned comma
    "\u02bd",  # ʽ modifier letter reversed comma
    "\u2018",  # ‘ left single quotation mark
    "'",       # ' ASCII apostrophe
)
_LEGACY_ASPIRATION_SET = frozenset(LEGACY_ASPIRATION_CHARS)

# Opt-in chunk-initial preglottalized voiced digraph targets (`ʔC -> ˀC`).
# Derived dynamically from `BASE_SPECS`: all voiced consonants EXCEPT:
#   - implosives (`manner == "implosive"`: ɓ, ɗ, ᶑ, ʄ, ɠ, ʛ) — already glottalic ingressive
#   - glottal fricative (`"glottal" in places`: ɦ) — laryngeal transition, not supraglottal `ˀC`
PREGLOTTAL_DIGRAPH_EXCLUDED_VOICED: FrozenSet[str] = frozenset(
    sym
    for sym, sp in BASE_SPECS.items()
    if sp.kind == "consonant"
    and sp.voiced
    and (sp.manner == "implosive" or "glottal" in sp.places)
)
PREGLOTTAL_DIGRAPH_BASES: FrozenSet[str] = frozenset(
    sym
    for sym, sp in BASE_SPECS.items()
    if sp.kind == "consonant"
    and sp.voiced
    and sp.manner != "implosive"
    and "glottal" not in sp.places
)
_PREGLOTTAL_DIGRAPH_BASES_ORDERED: Tuple[str, ...] = tuple(
    sorted(PREGLOTTAL_DIGRAPH_BASES, key=lambda s: (-len(s), s))
)
_PREGLOTTAL_DIGRAPH_RE = re.compile(
    rf"^ʔ(?=({'|'.join(re.escape(s) for s in _PREGLOTTAL_DIGRAPH_BASES_ORDERED)}))"
)

# Cross-combining-mark tiebar regex: C + Mn* + (U+0361|U+035C) + C
_CROSS_TIEBAR_RE = re.compile(
    r"([^\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\s.])"
    r"([\u0300-\u035b\u035d-\u0360\u0362-\u036f]*)"
    r"[\u0361\u035c]"
    r"([^\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\s.])"
)

_MAX_AMBIG_CANDIDATES = 64
_ALIASES_LONGEST_FIRST: Tuple[str, ...] = tuple(
    sorted(BASE_ALIASES.keys(), key=lambda x: (-len(x), x))
)


def _worst_status(statuses: Sequence[str]) -> str:
    if not statuses:
        return "OK"
    return max(statuses, key=lambda s: STATUS_PRIORITY.get(s, 0))


def _is_modifier_codepoint(ch: str) -> bool:
    """True for combining marks (`Mn`/`Mc`) or spacing modifier letters (`Lm`) not in bases."""
    if ch in BASE_SPECS or ch in PRECOMPOSED_NASAL_DECODE or ch in COMPOUND_ALIASES:
        return False
    if ch in SLOT1_PRE_CHARS or ch in ALL_KNOWN_POST_MOD_CHARS or ch == DOT_ABOVE_RIGHT:
        return True
    cat = unicodedata.category(ch)
    return cat in ("Mn", "Lm")


def _has_forbidden_control_or_punct(text: str, profile: Optional[SourceProfile] = None) -> bool:
    """Check for ASCII/Unicode control chars or non-IPA punctuation inside a sequence body."""
    allow_legacy_asp = bool(profile and profile.legacy_aspiration_marks)
    for ch in text:
        if ch in (" ", "\t", "."):
            continue
        if allow_legacy_asp and ch in _LEGACY_ASPIRATION_SET:
            continue
        if ch in BASE_SPECS or ch in PRECOMPOSED_NASAL_DECODE or ch in ALL_KNOWN_POST_MOD_CHARS:
            continue
        if ch in SLOT1_PRE_CHARS or ch in TIEBAR_CHARS or ch == DOT_ABOVE_RIGHT:
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("C", "P"):
            return True
    return False


# ---------------------------------------------------------------------------
# Configuration & result dataclasses
# ---------------------------------------------------------------------------
def _parse_profile_bool(val: Any, field_name: str) -> bool:
    """Strictly parse boolean profile switches (`bool` or `'true'/'false'`; never `bool('false')==True`)."""
    if type(val) is bool:
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ValueError(
        f"SourceProfile boolean field {field_name!r} requires bool or 'true'/'false', got {val!r}"
    )


@dataclass(frozen=True)
class SourceProfile:
    """Dataset / transcription source normalization profile."""

    name: str = "default"
    norm_profile: str = "CANONICAL_SINOSPHERE"
    dataset_profile: Optional[str] = None
    variety: Optional[str] = None
    wu_breathy_digraph: bool = False
    homorganic_prenasal: bool = False
    legacy_aspiration_marks: bool = False
    preglottal_digraph: bool = False
    poj_vowel_nasal_sup_n: bool = False
    superscript_glide_vowels: bool = False
    sinological_uppercase_vowels: bool = False
    zero_initial_digit_zero: bool = False
    script_hint: Optional[str] = None
    custom_char_map: Tuple[Tuple[str, str], ...] = ()
    broad_strip_shift: bool = True
    broad_strip_unreleased: bool = True
    broad_strip_non_syllabic: bool = True
    # --- R0-B versioned profile fields (defaults preserve legacy-v4) ---
    profile_contract_version: str = "legacy-v4"
    final_alignment: str = "unresolved"
    apical_medials: bool = False
    sinological_retroflex_mode: str = "legacy_merge"
    glide_initial_mode: str = "onset"

    def __post_init__(self) -> None:
        if self.norm_profile not in NORM_PROFILES:
            raise ValueError(f"Unsupported norm_profile={self.norm_profile!r}")
        if self.profile_contract_version not in PROFILE_CONTRACT_VERSIONS:
            raise ValueError(
                f"Unsupported profile_contract_version={self.profile_contract_version!r}"
            )
        if self.final_alignment not in FINAL_ALIGNMENT_MODES:
            raise ValueError(f"Unsupported final_alignment={self.final_alignment!r}")
        if self.sinological_retroflex_mode not in RETROFLEX_MODES:
            raise ValueError(
                f"Unsupported sinological_retroflex_mode={self.sinological_retroflex_mode!r}"
            )
        if self.glide_initial_mode not in GLIDE_INITIAL_MODES:
            raise ValueError(f"Unsupported glide_initial_mode={self.glide_initial_mode!r}")
        if type(self.apical_medials) is not bool:
            raise ValueError("SourceProfile.apical_medials requires strict bool")

    @classmethod
    def r0b_profile(
        cls,
        *,
        name: str = "r0b_v1",
        variety: Optional[str] = None,
        dataset_profile: Optional[str] = None,
        zero_initial_digit_zero: bool = False,
        apical_medials: bool = False,
        final_alignment: str = "unresolved",
        sinological_retroflex_mode: str = "apical_postalveolar",
        glide_initial_mode: str = "onset",
        script_hint: Optional[str] = None,
        norm_profile: str = "CANONICAL_SINOSPHERE",
        **kwargs: Any,
    ) -> "SourceProfile":
        """Create an explicit, traceable R0-B strict profile snapshot."""
        return cls(
            name=name,
            norm_profile=norm_profile,
            dataset_profile=dataset_profile,
            variety=variety,
            zero_initial_digit_zero=zero_initial_digit_zero,
            script_hint=script_hint,
            profile_contract_version="r0b-v1",
            final_alignment=final_alignment,
            apical_medials=apical_medials,
            sinological_retroflex_mode=sinological_retroflex_mode,
            glide_initial_mode=glide_initial_mode,
            **kwargs,
        )

    @classmethod
    def sinological_legacy_preset(
        cls,
        *,
        name: str = "sinological_legacy",
        norm_profile: str = "CANONICAL_SINOSPHERE",
        custom_char_map: Tuple[Tuple[str, str], ...] = (),
        homorganic_prenasal: bool = False,
        superscript_glide_vowels: bool = False,
        sinological_uppercase_vowels: bool = False,
        zero_initial_digit_zero: bool = False,
    ) -> "SourceProfile":
        """Opt-in preset enabling standard public Sinological transcription conventions.

        Enables `wu_breathy_digraph`, `legacy_aspiration_marks` (`ʻ/ʽ/‘/' -> ʰ`,
        never ejective `ʼ`), `preglottal_digraph` (`ʔC -> ˀC` on chunk-initial
        non-implosive, non-glottal voiced consonants in `PREGLOTTAL_DIGRAPH_BASES`;
        excludes `ɓ, ɗ, ᶑ, ʄ, ɠ, ʛ, ɦ`), and `poj_vowel_nasal_sup_n` (`Vⁿ -> Ṽ`).
        """
        return cls(
            name=name,
            norm_profile=norm_profile,
            wu_breathy_digraph=True,
            homorganic_prenasal=homorganic_prenasal,
            legacy_aspiration_marks=True,
            preglottal_digraph=True,
            poj_vowel_nasal_sup_n=True,
            superscript_glide_vowels=superscript_glide_vowels,
            sinological_uppercase_vowels=sinological_uppercase_vowels,
            zero_initial_digit_zero=zero_initial_digit_zero,
            custom_char_map=custom_char_map,
        )

    @classmethod
    def sinological_split_table_preset(
        cls,
        *,
        name: str = "sinological_split_table",
        norm_profile: str = "CANONICAL_SINOSPHERE",
        custom_char_map: Tuple[Tuple[str, str], ...] = (),
        homorganic_prenasal: bool = False,
    ) -> "SourceProfile":
        """Opt-in preset for pre-split Sinological dialect tables (legacy marks + `ᵘ/ⁱ`, `A/E/Y/I`, initial `'0'`)."""
        return cls.sinological_legacy_preset(
            name=name,
            norm_profile=norm_profile,
            custom_char_map=custom_char_map,
            homorganic_prenasal=homorganic_prenasal,
            superscript_glide_vowels=True,
            sinological_uppercase_vowels=True,
            zero_initial_digit_zero=True,
        )

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "SourceProfile":
        if not data:
            return cls()
        cmap_raw = data.get("custom_char_map", ())
        if isinstance(cmap_raw, Mapping):
            cmap = tuple((str(k), str(v)) for k, v in cmap_raw.items())
        else:
            cmap = tuple((str(k), str(v)) for k, v in cmap_raw)
        return cls(
            name=str(data.get("name", "custom")),
            norm_profile=str(data.get("norm_profile", "CANONICAL_SINOSPHERE")),
            dataset_profile=data.get("dataset_profile"),
            variety=data.get("variety"),
            wu_breathy_digraph=_parse_profile_bool(data.get("wu_breathy_digraph", False), "wu_breathy_digraph"),
            homorganic_prenasal=_parse_profile_bool(data.get("homorganic_prenasal", False), "homorganic_prenasal"),
            legacy_aspiration_marks=_parse_profile_bool(data.get("legacy_aspiration_marks", False), "legacy_aspiration_marks"),
            preglottal_digraph=_parse_profile_bool(data.get("preglottal_digraph", False), "preglottal_digraph"),
            poj_vowel_nasal_sup_n=_parse_profile_bool(data.get("poj_vowel_nasal_sup_n", False), "poj_vowel_nasal_sup_n"),
            superscript_glide_vowels=_parse_profile_bool(data.get("superscript_glide_vowels", False), "superscript_glide_vowels"),
            sinological_uppercase_vowels=_parse_profile_bool(data.get("sinological_uppercase_vowels", False), "sinological_uppercase_vowels"),
            zero_initial_digit_zero=_parse_profile_bool(data.get("zero_initial_digit_zero", False), "zero_initial_digit_zero"),
            script_hint=data.get("script_hint"),
            custom_char_map=cmap,
            broad_strip_shift=_parse_profile_bool(data.get("broad_strip_shift", True), "broad_strip_shift"),
            broad_strip_unreleased=_parse_profile_bool(data.get("broad_strip_unreleased", True), "broad_strip_unreleased"),
            broad_strip_non_syllabic=_parse_profile_bool(data.get("broad_strip_non_syllabic", True), "broad_strip_non_syllabic"),
            profile_contract_version=str(data.get("profile_contract_version", "legacy-v4")),
            final_alignment=str(data.get("final_alignment", "unresolved")),
            apical_medials=_parse_profile_bool(data.get("apical_medials", False), "apical_medials"),
            sinological_retroflex_mode=str(
                data.get(
                    "sinological_retroflex_mode",
                    data.get("retroflex_mode", "legacy_merge"),
                )
            ),
            glide_initial_mode=str(data.get("glide_initial_mode", "onset")),
        )


DEFAULT_PROFILE = SourceProfile()


@dataclass(frozen=True)
class NormOp:
    """Single logged normalization rewrite."""

    rule: str
    before: str
    after: str
    detail: str = ""


@dataclass(frozen=True)
class SegmentIngestResult:
    """Return contract for single-segment `ingest_segment`."""

    raw_str: str
    canonical_str: Optional[str]
    parsed: Optional[ParsedSegment]
    ops: Tuple[NormOp, ...]
    status: str  # OK | UNKNOWN | REJECTED
    failure_code: Optional[str]
    boundary_source: str  # PRE_SPLIT | TIEBAR | EXPLICIT_DOT | LONGEST_MATCH | AMBIGUOUS
    slash_confidence: str  # NONE | EXACT_RULE | VARIANT_PAIR | PLACEHOLDER_CLASS | UNMAPPED


@dataclass(frozen=True)
class SequenceIngestResult:
    """Return contract for multi-segment `ingest_sequence`."""

    raw_str: str
    primary_tokens: Tuple[str, ...]
    primary_parsed: Tuple[Optional[ParsedSegment], ...]
    ambiguity_candidates: Tuple[Tuple[str, ...], ...]
    ops: Tuple[NormOp, ...]
    status: str  # OK | AMBIGUOUS | UNKNOWN | REJECTED
    failure_code: Optional[str]
    boundary_source: str
    slash_confidence: str
    token_statuses: Tuple[str, ...] = field(default_factory=tuple)
    token_failure_codes: Tuple[Optional[str], ...] = field(default_factory=tuple)
    candidates_truncated: bool = False


@dataclass(frozen=True)
class TonePhonationEvent:
    """Temporal phonation event attached to a syllable tone."""

    quality: str
    locus: str


@dataclass(frozen=True)
class ToneIngestResult:
    """Normalized tone / slash token with explicit 5-way denominator classification."""

    raw_token: str
    status: str  # OK | REJECTED | UNKNOWN
    failure_code: Optional[str]
    denominator: str  # comparable_chao|explicit_neutral|confirmed_toneless|unknown_unmarked|class_only
    slash_confidence: str  # NONE|EXACT_RULE|VARIANT_PAIR|PLACEHOLDER_CLASS|UNMAPPED
    citation_tone: Optional[str] = None
    surface_tone: Optional[str] = None
    raw_tone: Optional[str] = None
    raw_tone_class: Optional[str] = None
    placeholder_chao: Optional[str] = None
    variant_tones: Tuple[str, ...] = ()
    is_neutral: bool = False
    sandhi_unchanged_neutral: bool = False
    phonation_events: Tuple[TonePhonationEvent, ...] = ()
    ops: Tuple[NormOp, ...] = ()


# ---------------------------------------------------------------------------
# Internal single-pass profile & rewrite helpers
# ---------------------------------------------------------------------------
def _apply_custom_map(text: str, profile: SourceProfile, ops: List[NormOp]) -> str:
    """Apply `profile.custom_char_map` in a single sequential pass (never twice)."""
    out = text
    for src, dst in profile.custom_char_map:
        if src and src in out:
            ops.append(NormOp("custom_char_map", src, dst))
            out = out.replace(src, dst)
    return out


def _apply_single_char_aliases(text: str, ops: List[NormOp]) -> str:
    """Normalize unambiguous single-char glyph aliases (`ɡ->g`, `ɷ->ʊ`, `ɩ->ɪ`, `ʚ->ɞ`, `ı->i`, `ᴜ->ʊ`)."""
    out = text
    for src, dst in _SINGLE_CHAR_BASE_ALIASES.items():
        if src in out:
            ops.append(NormOp("base_alias", src, dst))
            out = out.replace(src, dst)
    return out


def _apply_profile_pre_rewrites(text: str, profile: SourceProfile, ops: List[NormOp]) -> str:
    """Apply opt-in profile pre-rewrites once before Stage 1 matching."""
    out = text
    if profile.legacy_aspiration_marks:
        for ch in LEGACY_ASPIRATION_CHARS:
            if ch in out:
                ops.append(NormOp("legacy_aspiration_mark", ch, ASP_SUP))
                out = out.replace(ch, ASP_SUP)
    if profile.superscript_glide_vowels:
        for ch, dst in SUPERSCRIPT_GLIDE_VOWEL_MAP.items():
            if ch in out:
                ops.append(NormOp("superscript_glide_vowel", ch, dst))
                out = out.replace(ch, dst)
    if profile.sinological_uppercase_vowels:
        for ch, dst in SINOLOGICAL_UPPERCASE_VOWEL_MAP.items():
            if ch in out:
                ops.append(NormOp("sinological_uppercase_vowel", ch, dst))
                out = out.replace(ch, dst)
    if profile.preglottal_digraph and out.startswith("ʔ"):
        m_pg = _PREGLOTTAL_DIGRAPH_RE.match(out)
        if m_pg is not None:
            matched_base = m_pg.group(1)
            new_out = PRE_GLOTTAL_CHAR + out[1:]
            ops.append(
                NormOp("preglottal_digraph", "ʔ" + matched_base, PRE_GLOTTAL_CHAR + matched_base)
            )
            out = new_out
    if profile.sinological_retroflex_mode == "apical_postalveolar":
        # 翘舌 (apical/postalveolar) is kept distinct from 卷舌 ʈʂ/ɖʐ by
        # attaching the canonical apical shift U+033A to the retroflex base.
        for src, dst in (
            ("tṣ", "ʈʂ\u033a"),
            ("dẓ", "ɖʐ\u033a"),
            ("tʂ", "ʈʂ\u033a"),
            ("dʐ", "ɖʐ\u033a"),
            ("ṣ", "ʂ\u033a"),
            ("ẓ", "ʐ\u033a"),
            ("ṇ", "ɳ\u033a"),
        ):
            if src in out:
                out = out.replace(src, dst)
                ops.append(
                    NormOp(
                        "sinological_retroflex_apical",
                        src,
                        dst,
                        detail=f"mode={profile.sinological_retroflex_mode}",
                    )
                )
    return out


def _fold_tiebars(text: str, ops: List[NormOp]) -> Tuple[str, bool]:
    """Fold `C + Mn* + tiebar + C` into `CC + Mn*` when `CC` is a valid base or alias."""
    had_tiebar = any(tb in text for tb in TIEBAR_CHARS)
    if not had_tiebar:
        return text, False

    def _repl(match: re.Match[str]) -> str:
        c1, mids, c2 = match.group(1), match.group(2), match.group(3)
        pair = c1 + c2
        if pair in BASE_SPECS or pair in BASE_ALIASES:
            folded = BASE_ALIASES.get(pair, pair) + mids
            ops.append(NormOp("fold_tiebar", match.group(0), folded))
            return folded
        stripped = c1 + mids + c2
        ops.append(NormOp("strip_tiebar_non_base", match.group(0), stripped))
        return stripped

    out = _CROSS_TIEBAR_RE.sub(_repl, text)
    for tb in TIEBAR_CHARS:
        if tb in out:
            ops.append(NormOp("strip_orphan_tiebar", tb, ""))
            out = out.replace(tb, "")
    return out, True


def _apply_broad_profile(parsed: ParsedSegment, profile: SourceProfile, ops: List[NormOp]) -> ParsedSegment:
    if profile.norm_profile != "BROAD_PHONEMIC":
        return parsed
    shift = parsed.shift
    release = parsed.release
    syllabicity = parsed.syllabicity
    changed = False
    if profile.broad_strip_shift and not shift.is_default:
        ops.append(NormOp("broad_strip_shift", str(shift), "default"))
        shift = ShiftModifiers()
        changed = True
    if profile.broad_strip_unreleased and release == "unreleased":
        ops.append(NormOp("broad_strip_unreleased", "̚", ""))
        release = "default"
        changed = True
    if profile.broad_strip_non_syllabic and syllabicity == "non_syllabic":
        ops.append(NormOp("broad_strip_non_syllabic", "̯", ""))
        syllabicity = "default"
        changed = True
    if not changed:
        return parsed
    return ParsedSegment(
        base=parsed.base,
        pre=parsed.pre,
        voice_mod=parsed.voice_mod,
        laryngeal_ipa=parsed.laryngeal_ipa,
        secondary=parsed.secondary,
        nasal=parsed.nasal,
        rhotic=parsed.rhotic,
        friction=parsed.friction,
        shift=shift,
        duration=parsed.duration,
        syllabicity=syllabicity,
        release=release,
        phonation_style=parsed.phonation_style,
    )


def _check_hmong_rpa(raw_str: str, profile: SourceProfile) -> bool:
    if profile.script_hint != "hmong_rpa":
        return False
    s = raw_str.strip().lower()
    return bool(s) and s.isascii() and s.isalpha() and (s[-1] in HMONG_RPA_TONE_FINALS)


def _parse_single_cluster_lossy(
    raw_cluster: str,
    profile: SourceProfile,
    ops: List[NormOp],
    *,
    boundary_source: str = "PRE_SPLIT",
    slash_confidence: str = "NONE",
    already_normalized: bool = False,
    custom_map_applied: bool = False,
) -> SegmentIngestResult:
    """Lossy logged parse + canonical render of a single segment cluster.

    Scans the entire cluster before deciding status so `REJECTED`
    (`CONTRADICTORY_MODIFIER_SLOT` / `MODIFIER_INAPPLICABLE_TO_BASE`) always
    outranks `UNKNOWN` (`UNKNOWN_MODIFIER`), e.g. `p͘ʰʰ -> REJECTED`.
    """
    if already_normalized:
        text = raw_cluster
        bsrc = boundary_source
    else:
        text = raw_cluster if custom_map_applied else _apply_custom_map(raw_cluster, profile, ops)
        text = _apply_single_char_aliases(text, ops)
        text, had_tiebar = _fold_tiebars(text, ops)
        text = _apply_profile_pre_rewrites(text, profile, ops)
        bsrc = "TIEBAR" if had_tiebar else boundary_source

    if not text:
        return SegmentIngestResult(
            raw_str=raw_cluster,
            canonical_str=None,
            parsed=None,
            ops=tuple(ops),
            status="UNKNOWN",
            failure_code="UNKNOWN_BASE_SYMBOL",
            boundary_source=bsrc,
            slash_confidence=slash_confidence,
        )

    # 1. Scan Slot 1 pre-modifiers (collect contradiction without hiding later checks)
    i = 0
    n = len(text)
    pre_glottal = False
    pre_asp = False
    prenasal_place = "none"
    contradiction_found = False

    while i < n and text[i] in SLOT1_PRE_CHARS:
        ch = text[i]
        if ch == PRE_GLOTTAL_CHAR:
            if pre_glottal:
                contradiction_found = True
            pre_glottal = True
        elif ch in CHAR_TO_PRENASAL:
            if prenasal_place != "none":
                contradiction_found = True
            else:
                prenasal_place = CHAR_TO_PRENASAL[ch]
        elif ch == PRE_ASP_CHAR:
            if pre_asp:
                contradiction_found = True
            pre_asp = True
        i += 1

    if pre_asp and (pre_glottal or prenasal_place != "none"):
        contradiction_found = True

    if i >= n:
        if contradiction_found:
            return SegmentIngestResult(
                raw_cluster, None, None, tuple(ops), "REJECTED",
                "CONTRADICTORY_MODIFIER_SLOT", bsrc, slash_confidence,
            )
        return SegmentIngestResult(
            raw_cluster, None, None, tuple(ops), "UNKNOWN",
            "UNKNOWN_BASE_SYMBOL", bsrc, slash_confidence,
        )

    # 2. Match base
    rest = text[i:]
    base: Optional[str] = None
    injected_mods = ""
    nasal = False

    if rest[0] in COMPOUND_ALIASES:
        base, injected_mods = COMPOUND_ALIASES[rest[0]]
        ops.append(NormOp("compound_alias", rest[0], base + injected_mods))
        i += 1
    else:
        matched_alias: Optional[str] = None
        for alias in _ALIASES_LONGEST_FIRST:
            if rest.startswith(alias):
                matched_alias = alias
                break
        matched_base: Optional[str] = None
        for cand in BASES_LONGEST_FIRST:
            if rest.startswith(cand):
                matched_base = cand
                break

        if matched_alias is not None and (
            matched_base is None or len(matched_alias) >= len(matched_base)
        ):
            base = BASE_ALIASES[matched_alias]
            ops.append(NormOp("base_alias", matched_alias, base))
            if matched_alias in ("tʂ", "dʐ"):
                ops.append(
                    NormOp(
                        "lossy_alias",
                        matched_alias,
                        base,
                        detail=f"sinological_retroflex_mode={profile.sinological_retroflex_mode}",
                    )
                )
            i += len(matched_alias)
        elif matched_base is not None:
            base = matched_base
            i += len(matched_base)
        elif rest[0] in PRECOMPOSED_NASAL_DECODE:
            base = PRECOMPOSED_NASAL_DECODE[rest[0]]
            nasal = True
            i += 1
        else:
            nfd = unicodedata.normalize("NFD", rest[0])
            if len(nfd) >= 2 and nfd[0] in BASE_SPECS:
                if all(c in ALL_KNOWN_POST_MOD_CHARS for c in nfd[1:]):
                    base = nfd[0]
                    injected_mods = nfd[1:]
                    ops.append(
                        NormOp(
                            "decompose_precomposed_vowel",
                            rest[0],
                            nfd,
                            detail="unicode_nfd_equivalence",
                        )
                    )
                    i += 1
                else:
                    # NFC and NFD of an unsupported modifier (e.g. ā / ā) must
                    # fail with the same code and preserve both raw + op.
                    if contradiction_found:
                        return SegmentIngestResult(
                            raw_cluster, None, None, tuple(ops), "REJECTED",
                            "CONTRADICTORY_MODIFIER_SLOT", bsrc, slash_confidence,
                        )
                    nfd_tail = " ".join(f"U+{ord(c):04X}" for c in nfd[1:])
                    ops.append(
                        NormOp(
                            "unicode_nfd_unsupported_modifier",
                            rest[0],
                            nfd_tail,
                            detail=f"raw={raw_cluster!r};nfd={unicodedata.normalize('NFD', raw_cluster)!r}",
                        )
                    )
                    return SegmentIngestResult(
                        raw_cluster, None, None, tuple(ops), "UNKNOWN",
                        "UNKNOWN_MODIFIER", bsrc, slash_confidence,
                    )

    if base is None:
        if contradiction_found:
            return SegmentIngestResult(
                raw_cluster, None, None, tuple(ops), "REJECTED",
                "CONTRADICTORY_MODIFIER_SLOT", bsrc, slash_confidence,
            )
        if unicodedata.normalize("NFD", rest[0])[:1] in BASE_SPECS and len(unicodedata.normalize("NFD", rest[0])) > 1:
            nfd = unicodedata.normalize("NFD", rest[0])
            ops.append(
                NormOp(
                    "unicode_nfd_unsupported_modifier",
                    rest[0],
                    " ".join(f"U+{ord(c):04X}" for c in nfd[1:]),
                    detail=f"raw={raw_cluster!r};nfd={unicodedata.normalize('NFD', raw_cluster)!r}",
                )
            )
            return SegmentIngestResult(
                raw_cluster, None, None, tuple(ops), "UNKNOWN",
                "UNKNOWN_MODIFIER", bsrc, slash_confidence,
            )
        return SegmentIngestResult(
            raw_cluster, None, None, tuple(ops), "UNKNOWN",
            "UNKNOWN_BASE_SYMBOL", bsrc, slash_confidence,
        )

    spec = BASE_SPECS[base]
    tail = injected_mods + text[i:]

    if (not already_normalized) and profile.wu_breathy_digraph and spec.is_consonant and "ɦ" in tail:
        # Mirror `_scan_chunk_stage1` Mn guard: only rewrite bare `ɦ` (not `ɦ̥` carrying combining Mn)
        new_tail_chars: List[str] = []
        rewrote_wu = False
        for t_idx, tch in enumerate(tail):
            if (
                tch == "ɦ"
                and not (t_idx + 1 < len(tail) and unicodedata.category(tail[t_idx + 1]) == "Mn")
            ):
                new_tail_chars.append(BREATHY_CONS_SUP)
                rewrote_wu = True
            else:
                new_tail_chars.append(tch)
        if rewrote_wu:
            ops.append(NormOp("wu_breathy_digraph", "ɦ", BREATHY_CONS_SUP))
            tail = "".join(new_tail_chars)

    # 3. Scan ALL post-base modifiers without early-return on unknown modifier
    voice_mod = "none"
    laryngeal_ipa = "none"
    sec_set: set[str] = set()
    rhotic = False
    friction = "none"
    shift_vals: Dict[str, str] = {ax: "none" for ax in SHIFT_AXIS_ORDER}
    duration = "normal"
    syllabicity = "default"
    release = "default"
    phonation_style = "default"
    inapplicable_laryngeal = False
    unknown_mod_found = False

    for ch in tail:
        if ch == NASAL_COMB:
            if nasal:
                contradiction_found = True
            nasal = True
        elif ch in (SYLLABIC_BELOW, SYLLABIC_ABOVE):
            if syllabicity != "default":
                contradiction_found = True
            else:
                syllabicity = "syllabic"
        elif ch == NON_SYLLABIC_COMB:
            if syllabicity != "default":
                contradiction_found = True
            else:
                syllabicity = "non_syllabic"
        elif ch in (DEVOICED_BELOW, DEVOICED_ABOVE):
            if voice_mod != "none":
                contradiction_found = True
            else:
                voice_mod = "devoiced"
        elif ch == REVOICED_CHAR:
            if voice_mod != "none":
                contradiction_found = True
            else:
                voice_mod = "revoiced"
        elif ch == BREATHY_VOWEL_COMB:
            if laryngeal_ipa != "none":
                contradiction_found = True
            else:
                laryngeal_ipa = "breathy"
                if spec.is_consonant:
                    phonation_style = "slack"
        elif ch == BREATHY_CONS_SUP:
            if laryngeal_ipa != "none":
                contradiction_found = True
            else:
                if spec.is_consonant and spec.manner not in SONORANT_CONS_MANNERS:
                    laryngeal_ipa = "breathy"
                else:
                    # R0-P1-11: aʱ / mʱ / voiceless-obstruent ʱ are unattested or
                    # inapplicable by default; never silently rewrite to a̤.
                    inapplicable_laryngeal = True
        elif ch == CREAKY_COMB:
            if laryngeal_ipa != "none":
                contradiction_found = True
            else:
                laryngeal_ipa = "creaky"
        elif ch == ASP_SUP:
            if laryngeal_ipa != "none":
                contradiction_found = True
            else:
                laryngeal_ipa = "aspirated"
        elif ch == GLOTTAL_SUP:
            if laryngeal_ipa != "none":
                contradiction_found = True
            else:
                laryngeal_ipa = "glottalized"
        elif ch == EJECTIVE_SUP:
            if laryngeal_ipa != "none":
                contradiction_found = True
            else:
                laryngeal_ipa = "ejective"
        elif ch in (FRIC_CORONAL_COMB, FRIC_CORONAL_ALIAS):
            if friction != "none":
                contradiction_found = True
            else:
                if ch == FRIC_CORONAL_ALIAS:
                    ops.append(NormOp("diacritic_alias", ch, FRIC_CORONAL_COMB))
                friction = "coronal_fric"
        elif ch == FRIC_LABIAL_SUP:
            if friction != "none":
                contradiction_found = True
            else:
                friction = "labial_fric"
        elif ch == EXTRA_SHORT_COMB:
            if duration != "normal":
                contradiction_found = True
            else:
                duration = "extra_short"
        elif ch in (LONG_CHAR, HALF_LONG_CHAR):
            if duration != "normal":
                contradiction_found = True
            else:
                duration = "long" if ch == LONG_CHAR else "half_long"
        elif ch in CHAR_TO_SHIFT:
            axis, val = CHAR_TO_SHIFT[ch]
            if shift_vals[axis] != "none":
                contradiction_found = True
            else:
                shift_vals[axis] = val
        elif ch == RETRACTED_VARIANT_CHAR:
            if shift_vals["fb"] != "none":
                contradiction_found = True
            else:
                ops.append(NormOp("diacritic_variant", ch, "\u0320"))
                shift_vals["fb"] = "retracted"
        elif ch in SHIFT_SPACING_VARIANTS:
            axis, val = SHIFT_SPACING_VARIANTS[ch]
            if shift_vals[axis] != "none":
                contradiction_found = True
            else:
                ops.append(NormOp("diacritic_variant", ch, SHIFT_TO_CHAR[(axis, val)]))
                shift_vals[axis] = val
        elif ch in CHAR_TO_SECONDARY:
            sec = CHAR_TO_SECONDARY[ch]
            if sec in sec_set:
                contradiction_found = True
            else:
                sec_set.add(sec)
        elif ch == RHOTIC_CHAR:
            if rhotic:
                contradiction_found = True
            else:
                rhotic = True
        elif ch in CHAR_TO_RELEASE:
            if ch == "\u207f" and spec.is_vowel and profile.poj_vowel_nasal_sup_n:
                if nasal:
                    contradiction_found = True
                else:
                    ops.append(NormOp("poj_vowel_nasal_sup_n", ch, NASAL_COMB))
                    nasal = True
            elif release != "default":
                contradiction_found = True
            else:
                release = CHAR_TO_RELEASE[ch]
        else:
            unknown_mod_found = True
            if unicodedata.category(ch) == "Mn":
                ops.append(
                    NormOp(
                        "unicode_nfd_unsupported_modifier",
                        ch,
                        f"U+{ord(ch):04X}",
                        detail=f"raw={raw_cluster!r}",
                    )
                )

    # 4. Resolve errors by strict §4.2 priority: REJECTED > UNKNOWN > OK
    if contradiction_found:
        return SegmentIngestResult(
            raw_cluster, None, None, tuple(ops), "REJECTED",
            "CONTRADICTORY_MODIFIER_SLOT", bsrc, slash_confidence,
        )
    if inapplicable_laryngeal:
        return SegmentIngestResult(
            raw_cluster, None, None, tuple(ops), "REJECTED",
            "MODIFIER_INAPPLICABLE_TO_BASE", bsrc, slash_confidence,
        )

    parsed = ParsedSegment(
        base=base,
        pre=PreModifiers(
            pre_glottal=pre_glottal,
            pre_asp=pre_asp,
            prenasal_place=prenasal_place,
        ),
        voice_mod=voice_mod,
        laryngeal_ipa=laryngeal_ipa,
        secondary=tuple(sorted(sec_set, key=lambda x: SECONDARY_RANK[x])),
        nasal=nasal,
        rhotic=rhotic,
        friction=friction,
        shift=ShiftModifiers(**shift_vals),
        duration=duration,
        syllabicity=syllabicity,
        release=release,
        phonation_style=phonation_style,
    )

    try:
        validate_segment(parsed, raw=raw_cluster)
    except NonCanonicalSegmentError as exc:
        st = "UNKNOWN" if exc.code in ("UNKNOWN_BASE_SYMBOL", "UNKNOWN_MODIFIER") else "REJECTED"
        return SegmentIngestResult(
            raw_cluster, None, None, tuple(ops), st, exc.code, bsrc, slash_confidence
        )

    if unknown_mod_found:
        return SegmentIngestResult(
            raw_cluster, None, None, tuple(ops), "UNKNOWN",
            "UNKNOWN_MODIFIER", bsrc, slash_confidence,
        )

    parsed = _apply_broad_profile(parsed, profile, ops)
    canon = render_canonical(parsed)
    if canon != raw_cluster and not ops:
        ops.append(NormOp("canonical_reorder_or_form", raw_cluster, canon))

    return SegmentIngestResult(
        raw_str=raw_cluster,
        canonical_str=canon,
        parsed=parsed,
        ops=tuple(ops),
        status="OK",
        failure_code=None,
        boundary_source=bsrc,
        slash_confidence=slash_confidence,
    )


# ---------------------------------------------------------------------------
# Public interface 1a: single-segment ingestion
# ---------------------------------------------------------------------------
def resolve_cldf_segment_slash(
    raw_token: str,
    dataset_profile: Optional[str] = None,
) -> Tuple[Optional[str], str, Optional[str], Optional[NormOp]]:
    """Resolve `raw_glyph / bipa_seg` slash tokens in CLDF segment columns.

    R0-P1-12/13: a slash is accepted only under an explicitly declared dataset
    profile that uses this convention, and only with both sides non-empty.
    Default/undeclared profiles never silently select either side.
    """
    if "/" not in raw_token:
        return raw_token, "NONE", None, None
    if dataset_profile not in SEGMENT_SLASH_DATASET_PROFILES:
        return None, "UNMAPPED", "SEGMENT_SLASH_PROFILE_REQUIRED", None
    if any(ch.isspace() for ch in raw_token):
        return None, "UNMAPPED", "INVALID_SEGMENT_SLASH", None
    left, right = raw_token.split("/", 1)
    left_s = left.strip()
    right_s = right.strip()
    if not left_s or not right_s or "/" in right_s or len(left_s) != 1:
        # Slash gate precedes slot overflow: raw_glyph must be a single glyph and
        # both sides non-empty; `kstr/pa` / `pa/kstra` can never bypass overflow.
        return None, "UNMAPPED", "INVALID_SEGMENT_SLASH", None
    op = NormOp("cldf_segment_slash_rhs", raw_token, right.strip(), detail=f"profile={dataset_profile}")
    return right.strip(), "EXACT_RULE", None, op


def ingest_segment(
    raw_str: str,
    source_profile: Optional[Union[SourceProfile, Mapping[str, Any]]] = None,
) -> SegmentIngestResult:
    """Lossy logged ingestion for a single segment token."""
    profile = (
        source_profile
        if isinstance(source_profile, SourceProfile)
        else SourceProfile.from_dict(source_profile)
    )
    ops: List[NormOp] = []
    if _check_hmong_rpa(raw_str, profile):
        return SegmentIngestResult(
            raw_str, None, None, (), "REJECTED",
            "NON_IPA_ORTHOGRAPHIC_TONE_LETTER", "PRE_SPLIT", "NONE",
        )

    target = raw_str.strip()
    slash_conf = "NONE"
    if "/" in target:
        rhs, slash_conf, fail, op = resolve_cldf_segment_slash(target, profile.dataset_profile)
        if fail is not None or rhs is None:
            return SegmentIngestResult(
                raw_str, None, None, (), "REJECTED", fail, "PRE_SPLIT", slash_conf
            )
        if op is not None:
            ops.append(op)
        target = rhs
    for usym, ustart, uend in find_unsupported_ipa_symbols(target):
        ops.append(
            NormOp(
                "unsupported_ipa_base",
                usym,
                "",
                detail=f"offset={ustart}-{uend};list=UNSUPPORTED_BASE_IPA;version=r0b-v1",
            )
        )

    target_mapped = _apply_custom_map(target, profile, ops)

    if ASCII_DIGIT_RE.search(target_mapped):
        code = (
            "ANOMALOUS_DIGIT_MIXED_WITH_TONE_LETTER"
            if CHAO_LETTER_RE.search(target_mapped)
            else "ANOMALOUS_DIGIT_IN_IPA"
        )
        return SegmentIngestResult(
            raw_str, None, None, tuple(ops), "REJECTED", code, "PRE_SPLIT", slash_conf
        )

    if _has_forbidden_control_or_punct(target_mapped, profile):
        if target_mapped == "?":
            return SegmentIngestResult(
                raw_str, None, None, tuple(ops), "UNKNOWN",
                "UNKNOWN_BASE_SYMBOL", "PRE_SPLIT", slash_conf,
            )
        return SegmentIngestResult(
            raw_str, None, None, tuple(ops), "REJECTED",
            "INVALID_NON_IPA_CHARACTER", "PRE_SPLIT", slash_conf,
        )

    res = _parse_single_cluster_lossy(
        target_mapped,
        profile,
        ops,
        boundary_source="PRE_SPLIT",
        slash_confidence=slash_conf,
        already_normalized=False,
        custom_map_applied=True,
    )
    if res.raw_str != target:
        return replace(res, raw_str=target)
    return res


# ---------------------------------------------------------------------------
# Stage 1 + Stage 2 chunk splitter for `ingest_sequence`
# ---------------------------------------------------------------------------
@dataclass
class _Stage1Item:
    kind: str  # "base" | "unknown"
    text: str
    post_mods: str = ""
    pre_mods: str = ""
    failure_code: Optional[str] = None


def _scan_chunk_stage1(
    chunk: str,
    profile: SourceProfile,
    ops: List[NormOp],
    *,
    custom_map_applied: bool = False,
) -> Tuple[List[_Stage1Item], bool]:
    """Single-pass pre-normalization followed by greedy longest-match over 132 bases."""
    text = chunk if custom_map_applied else _apply_custom_map(chunk, profile, ops)
    text = _apply_single_char_aliases(text, ops)
    text, had_tiebar = _fold_tiebars(text, ops)
    text = _apply_profile_pre_rewrites(text, profile, ops)

    items: List[_Stage1Item] = []
    i = 0
    n = len(text)
    pending_pre = ""

    while i < n:
        if not items or items[-1].kind == "unknown":
            pre_start = i
            while i < n and text[i] in SLOT1_PRE_CHARS:
                i += 1
            if i > pre_start:
                if i < n:
                    pending_pre += text[pre_start:i]
                    continue
                for ch in text[pre_start:i]:
                    items.append(_Stage1Item("unknown", ch))
                break

        rest = text[i:]

        # Wu breathy digraph: C + bare ɦ attaches ʱ to preceding consonant base when enabled.
        # Guard: if ɦ carries a combining diacritic (Mn, e.g. devoiced ɦ̥ U+0325), keep ɦ as its
        # own segment instead of stranding the combining mark as an orphan UNKNOWN token.
        if (
            profile.wu_breathy_digraph
            and rest[0] == "ɦ"
            and items
            and items[-1].kind == "base"
            and items[-1].text in BASE_SPECS
            and BASE_SPECS[items[-1].text].is_consonant
            and not pending_pre
            and not (i + 1 < n and unicodedata.category(text[i + 1]) == "Mn")
        ):
            ops.append(NormOp("wu_breathy_digraph", "ɦ", BREATHY_CONS_SUP))
            items[-1].post_mods += BREATHY_CONS_SUP
            i += 1
            while i < n and _is_modifier_codepoint(text[i]):
                items[-1].post_mods += text[i]
                i += 1
            continue

        if rest[0] in COMPOUND_ALIASES:
            b, inj = COMPOUND_ALIASES[rest[0]]
            ops.append(NormOp("compound_alias", rest[0], b + inj))
            i += 1
            mods = inj
            while i < n and _is_modifier_codepoint(text[i]):
                mods += text[i]
                i += 1
            items.append(_Stage1Item("base", b, post_mods=mods, pre_mods=pending_pre))
            pending_pre = ""
            continue

        matched_alias: Optional[str] = None
        for alias in _ALIASES_LONGEST_FIRST:
            if rest.startswith(alias):
                matched_alias = alias
                break
        matched_base: Optional[str] = None
        for cand in BASES_LONGEST_FIRST:
            if rest.startswith(cand):
                matched_base = cand
                break

        b_sym: Optional[str] = None
        inj_mods = ""
        if matched_alias is not None and (
            matched_base is None or len(matched_alias) >= len(matched_base)
        ):
            b_sym = BASE_ALIASES[matched_alias]
            ops.append(NormOp("base_alias", matched_alias, b_sym))
            if matched_alias in ("tʂ", "dʐ"):
                ops.append(
                    NormOp(
                        "lossy_alias",
                        matched_alias,
                        b_sym,
                        detail=f"sinological_retroflex_mode={profile.sinological_retroflex_mode}",
                    )
                )
            i += len(matched_alias)
        elif matched_base is not None:
            b_sym = matched_base
            i += len(matched_base)
        elif rest[0] in PRECOMPOSED_NASAL_DECODE:
            b_sym = PRECOMPOSED_NASAL_DECODE[rest[0]]
            inj_mods = NASAL_COMB
            i += 1
        else:
            nfd = unicodedata.normalize("NFD", rest[0])
            if len(nfd) >= 2 and nfd[0] in BASE_SPECS and all(
                c in ALL_KNOWN_POST_MOD_CHARS for c in nfd[1:]
            ):
                b_sym = nfd[0]
                inj_mods = nfd[1:]
                ops.append(
                    NormOp(
                        "decompose_precomposed_vowel",
                        rest[0],
                        nfd,
                        detail="unicode_nfd_equivalence",
                    )
                )
                i += 1

        if b_sym is not None:
            mods = inj_mods
            while i < n and _is_modifier_codepoint(text[i]):
                mods += text[i]
                i += 1
            items.append(_Stage1Item("base", b_sym, post_mods=mods, pre_mods=pending_pre))
            pending_pre = ""
        else:
            if pending_pre:
                for pch in pending_pre:
                    items.append(_Stage1Item("unknown", pch))
                pending_pre = ""
            start = i
            cat0 = unicodedata.category(text[i])
            i += 1
            if cat0 != "Lm":
                while i < n and unicodedata.category(text[i]) in ("Mn", "Mc"):
                    i += 1
            unknown_text = text[start:i]
            unknown_code: Optional[str] = None
            nfd = unicodedata.normalize("NFD", unknown_text)
            if len(nfd) >= 2 and nfd[0] in BASE_SPECS:
                unknown_code = "UNKNOWN_MODIFIER"
                ops.append(
                    NormOp(
                        "unicode_nfd_unsupported_modifier",
                        unknown_text,
                        " ".join(f"U+{ord(c):04X}" for c in nfd[1:]),
                        detail=f"raw={unknown_text!r};nfd={nfd!r}",
                    )
                )
            items.append(_Stage1Item("unknown", unknown_text, failure_code=unknown_code))

    return items, had_tiebar


def _can_parse_valid_normalized(cluster_str: str, profile: SourceProfile) -> Optional[SegmentIngestResult]:
    res = _parse_single_cluster_lossy(cluster_str, profile, [], already_normalized=True)
    return res if res.status == "OK" else None


def _fallback_split_index(mods: str, right_base: str) -> int:
    """Canonical fallback `s*` when 0 valid splits exist: peel only trailing Slot-1-only prenasals to consonant."""
    if right_base not in BASE_SPECS or not BASE_SPECS[right_base].is_consonant:
        return len(mods)
    s = len(mods)
    while s > 0 and mods[s - 1] in SLOT1_ONLY_PRENASAL_CHARS:
        s -= 1
    return s


def _resolve_chunk_stage2(
    items: List[_Stage1Item],
    profile: SourceProfile,
    ops: List[NormOp],
) -> Tuple[
    List[str],
    List[Optional[ParsedSegment]],
    List[str],
    List[Optional[str]],
    List[Tuple[str, ...]],
    bool,
    bool,
]:
    """Enumerate inter-base modifier split points `0 <= s <= len(M)` per independent boundary."""
    if not items:
        return [], [], [], [], [()], False, False

    m_count = len(items)
    boundary_valid_splits: List[List[int]] = []
    boundary_ambiguous: List[bool] = []
    chosen_primary_split: List[int] = []

    for idx in range(m_count - 1):
        left_item = items[idx]
        right_item = items[idx + 1]
        if left_item.kind != "base" or right_item.kind != "base":
            boundary_valid_splits.append([len(left_item.post_mods)])
            boundary_ambiguous.append(False)
            chosen_primary_split.append(len(left_item.post_mods))
            continue

        mods = left_item.post_mods
        if not mods:
            boundary_valid_splits.append([0])
            boundary_ambiguous.append(False)
            chosen_primary_split.append(0)
            continue

        r_own_post = right_item.post_mods
        if idx + 2 < m_count and items[idx + 2].kind == "base":
            r_post_for_check = r_own_post[: _fallback_split_index(r_own_post, items[idx + 2].text)]
            while r_post_for_check and r_post_for_check[-1] in DUAL_ATTACH_CHARS:
                r_post_for_check = r_post_for_check[:-1]
        else:
            r_post_for_check = r_own_post

        # Iterate reversed so largest `s` (attach-left greedy) comes first
        valid_s: List[int] = []
        l_pre = left_item.pre_mods
        for s in range(len(mods), -1, -1):
            l_part = mods[:s]
            r_part = mods[s:]
            if r_part and not all(ch in SLOT1_PRE_CHARS for ch in r_part):
                continue
            if _can_parse_valid_normalized(l_pre + left_item.text + l_part, profile) is None:
                continue
            r_ok = _can_parse_valid_normalized(r_part + right_item.text + r_post_for_check, profile) is not None
            if not r_ok and r_post_for_check:
                # Right segment has an unmapped/invalid trailing modifier (e.g. ɤ͘);
                # verify r_part against base + own syllabic marker only
                r_syl = "".join(
                    c for c in r_post_for_check if c in (SYLLABIC_BELOW, SYLLABIC_ABOVE, NON_SYLLABIC_COMB)
                )
                r_ok = _can_parse_valid_normalized(r_part + right_item.text + r_syl, profile) is not None
            if r_ok:
                valid_s.append(s)

        if len(valid_s) >= 2:
            boundary_valid_splits.append(valid_s)
            boundary_ambiguous.append(True)
            chosen_primary_split.append(valid_s[0])
        elif len(valid_s) == 1:
            boundary_valid_splits.append(valid_s)
            boundary_ambiguous.append(False)
            chosen_primary_split.append(valid_s[0])
        else:
            fb = _fallback_split_index(mods, right_item.text)
            boundary_valid_splits.append([fb])
            boundary_ambiguous.append(False)
            chosen_primary_split.append(fb)

    def _eval_token(idx: int, splits: Sequence[int], log_ops: bool) -> Tuple[str, Optional[ParsedSegment], str, Optional[str]]:
        item = items[idx]
        if item.kind == "unknown":
            return item.text, None, "UNKNOWN", item.failure_code or "UNKNOWN_BASE_SYMBOL"
        pre_m = item.pre_mods if idx == 0 or items[idx - 1].kind != "base" else (
            items[idx - 1].post_mods[splits[idx - 1] :]
        )
        post_m = item.post_mods if idx == m_count - 1 else (
            item.post_mods[: splits[idx]]
        )
        raw_seg = pre_m + item.text + post_m
        seg_ops: List[NormOp] = []
        res = _parse_single_cluster_lossy(raw_seg, profile, seg_ops, already_normalized=True)
        if log_ops:
            ops.extend(seg_ops)
        if res.status == "OK" and res.canonical_str is not None:
            return res.canonical_str, res.parsed, "OK", None
        return raw_seg, None, res.status, res.failure_code

    # Verify each connected component of adjacent ambiguous boundaries independently
    # so an unrelated UNKNOWN/REJECTED token elsewhere (e.g. `pʰⁿtɤ͘`) never clears `pʰⁿt` ambiguity!
    comp_valid_assignments: List[Tuple[int, int, List[Tuple[int, ...]]]] = []
    truncated = False
    b_idx = 0
    while b_idx < m_count - 1:
        if not boundary_ambiguous[b_idx]:
            b_idx += 1
            continue
        lo = b_idx
        while b_idx + 1 < m_count - 1 and boundary_ambiguous[b_idx + 1]:
            b_idx += 1
        hi = b_idx
        b_idx += 1

        # Baseline status of endpoints (lo..hi+1) under chosen_primary_split
        base_ok = [
            _eval_token(ti, chosen_primary_split, log_ops=False)[2] == "OK"
            for ti in range(lo, hi + 2)
        ]
        good_subcombos: List[Tuple[int, ...]] = []
        for sub in itertools.product(*(boundary_valid_splits[k] for k in range(lo, hi + 1))):
            trial = list(chosen_primary_split)
            for offset, sval in enumerate(sub):
                trial[lo + offset] = sval
            ok_here = True
            for off, ti in enumerate(range(lo, hi + 2)):
                st_ti = _eval_token(ti, trial, log_ops=False)[2]
                if base_ok[off] and st_ti != "OK":
                    ok_here = False
                    break
            if ok_here:
                good_subcombos.append(sub)
                if len(good_subcombos) > _MAX_AMBIG_CANDIDATES:
                    truncated = True
                    good_subcombos = good_subcombos[:_MAX_AMBIG_CANDIDATES]
                    break

        if len(good_subcombos) <= 1:
            for k in range(lo, hi + 1):
                boundary_ambiguous[k] = False
                if good_subcombos:
                    chosen_primary_split[k] = good_subcombos[0][k - lo]
                    boundary_valid_splits[k] = [good_subcombos[0][k - lo]]
        else:
            # Check per boundary k in lo..hi whether k actually takes >= 2 distinct values
            for offset, k in enumerate(range(lo, hi + 1)):
                distinct_vals = {sub[offset] for sub in good_subcombos}
                boundary_ambiguous[k] = len(distinct_vals) >= 2
                chosen_primary_split[k] = good_subcombos[0][offset]
            comp_valid_assignments.append((lo, hi, good_subcombos))

    # Build primary result with exclusive per-token status (REJECTED > UNKNOWN > AMBIGUOUS > OK)
    p_toks: List[str] = []
    p_parseds: List[Optional[ParsedSegment]] = []
    p_statuses: List[str] = []
    p_failures: List[Optional[str]] = []
    for idx in range(m_count):
        tok_s, tok_p, tok_st, tok_fc = _eval_token(idx, chosen_primary_split, log_ops=True)
        p_toks.append(tok_s)
        p_parseds.append(tok_p)
        if tok_st == "OK" and idx < m_count - 1 and boundary_ambiguous[idx]:
            p_statuses.append("AMBIGUOUS")
            p_failures.append("AMBIGUOUS_BOUNDARY")
        else:
            p_statuses.append(tok_st)
            p_failures.append(tok_fc)

    any_ambig = any(boundary_ambiguous)
    candidates: List[Tuple[str, ...]] = []
    seen_cands: set[Tuple[str, ...]] = set()
    if any_ambig and comp_valid_assignments:
        for combo in itertools.product(*(c[2] for c in comp_valid_assignments)):
            trial = list(chosen_primary_split)
            for (lo, hi, _), sub in zip(comp_valid_assignments, combo):
                for off, sval in enumerate(sub):
                    trial[lo + off] = sval
            tup = tuple(_eval_token(ti, trial, log_ops=False)[0] for ti in range(m_count))
            if tup not in seen_cands:
                if len(candidates) >= _MAX_AMBIG_CANDIDATES:
                    truncated = True
                    break
                seen_cands.add(tup)
                candidates.append(tup)
    if not candidates:
        candidates = [tuple(p_toks)]

    return p_toks, p_parseds, p_statuses, p_failures, candidates, any_ambig, truncated


def _merge_homorganic_prenasals(
    tokens: List[str],
    parseds: List[Optional[ParsedSegment]],
    statuses: List[str],
    failures: List[Optional[str]],
    ops: List[NormOp],
) -> Tuple[List[str], List[Optional[ParsedSegment]], List[str], List[Optional[str]]]:
    """Merge bare nasal + homorganic obstruent (`mb -> ᵐb`, `ɴq -> ᶰq`; `nq` stays `['n','q']`)."""
    out_t: List[str] = []
    out_p: List[Optional[ParsedSegment]] = []
    out_s: List[str] = []
    out_f: List[Optional[str]] = []
    i = 0
    n = len(tokens)
    while i < n:
        if i + 1 < n and statuses[i] == "OK" and statuses[i + 1] == "OK":
            p0 = parseds[i]
            p1 = parseds[i + 1]
            if (
                p0 is not None
                and p1 is not None
                and p0.base in NASAL_BASE_TO_PLACE
                and p0 == ParsedSegment(base=p0.base)
                and p1.is_obstruent
                and p1.pre.prenasal_place == "none"
                and not p1.pre.pre_asp
            ):
                place = NASAL_BASE_TO_PLACE[p0.base]
                if place in p1.base_spec.prenasal_groups:
                    merged = ParsedSegment(
                        base=p1.base,
                        pre=PreModifiers(
                            pre_glottal=p1.pre.pre_glottal,
                            pre_asp=False,
                            prenasal_place=place,
                        ),
                        voice_mod=p1.voice_mod,
                        laryngeal_ipa=p1.laryngeal_ipa,
                        secondary=p1.secondary,
                        nasal=p1.nasal,
                        rhotic=p1.rhotic,
                        friction=p1.friction,
                        shift=p1.shift,
                        duration=p1.duration,
                        syllabicity=p1.syllabicity,
                        release=p1.release,
                        phonation_style=p1.phonation_style,
                    )
                    m_str = render_canonical(merged)
                    ops.append(NormOp("homorganic_prenasal_merge", tokens[i] + tokens[i + 1], m_str))
                    out_t.append(m_str)
                    out_p.append(merged)
                    out_s.append("OK")
                    out_f.append(None)
                    i += 2
                    continue
        out_t.append(tokens[i])
        out_p.append(parseds[i])
        out_s.append(statuses[i])
        out_f.append(failures[i])
        i += 1
    return out_t, out_p, out_s, out_f


# ---------------------------------------------------------------------------
# Public interface 1b: multi-segment ingestion
# ---------------------------------------------------------------------------
def ingest_sequence(
    raw_input: Union[str, Sequence[str]],
    source_profile: Optional[Union[SourceProfile, Mapping[str, Any]]] = None,
) -> SequenceIngestResult:
    """Two-stage logged ingestion for unsegmented IPA strings or pre-split token lists."""
    profile = (
        source_profile
        if isinstance(source_profile, SourceProfile)
        else SourceProfile.from_dict(source_profile)
    )
    ops: List[NormOp] = []

    if not isinstance(raw_input, str):
        raw_joined = " ".join(raw_input)
        toks: List[str] = []
        parseds: List[Optional[ParsedSegment]] = []
        statuses: List[str] = []
        failures: List[Optional[str]] = []
        slash_confs: List[str] = []
        for piece in raw_input:
            if not piece:
                continue
            res = ingest_segment(piece, profile)
            ops.extend(res.ops)
            toks.append(res.canonical_str if res.canonical_str is not None else piece)
            parseds.append(res.parsed)
            statuses.append(res.status)
            failures.append(res.failure_code)
            if res.slash_confidence != "NONE":
                slash_confs.append(res.slash_confidence)
        overall = _worst_status(statuses)
        first_fail = next(
            (f for s, f in zip(statuses, failures) if s == overall and f is not None),
            None,
        )
        sconf = slash_confs[0] if slash_confs else "NONE"
        return SequenceIngestResult(
            raw_str=raw_joined,
            primary_tokens=tuple(toks),
            primary_parsed=tuple(parseds),
            ambiguity_candidates=(tuple(toks),),
            ops=tuple(ops),
            status=overall,
            failure_code=first_fail,
            boundary_source="PRE_SPLIT",
            slash_confidence=sconf,
            token_statuses=tuple(statuses),
            token_failure_codes=tuple(failures),
            candidates_truncated=False,
        )

    raw_str = raw_input
    stripped = raw_str.strip()

    if _check_hmong_rpa(stripped, profile):
        return SequenceIngestResult(
            raw_str=raw_str,
            primary_tokens=(stripped,),
            primary_parsed=(None,),
            ambiguity_candidates=(),
            ops=(),
            status="REJECTED",
            failure_code="NON_IPA_ORTHOGRAPHIC_TONE_LETTER",
            boundary_source="LONGEST_MATCH",
            slash_confidence="NONE",
            token_statuses=("REJECTED",),
            token_failure_codes=("NON_IPA_ORTHOGRAPHIC_TONE_LETTER",),
            candidates_truncated=False,
        )

    for usym, ustart, uend in find_unsupported_ipa_symbols(stripped):
        ops.append(
            NormOp(
                "unsupported_ipa_base",
                usym,
                "",
                detail=f"offset={ustart}-{uend};list=UNSUPPORTED_BASE_IPA;version=r0b-v1",
            )
        )

    slash_conf = "NONE"
    body = stripped
    if "/" in body:
        rhs, slash_conf, fail, op = resolve_cldf_segment_slash(body, profile.dataset_profile)
        if fail is not None or rhs is None:
            return SequenceIngestResult(
                raw_str, (stripped,), (None,), (), tuple(ops), "REJECTED", fail,
                "PRE_SPLIT", slash_conf, ("REJECTED",), (fail,), False,
            )
        if op is not None:
            ops.append(op)
        body = rhs

    had_chao_tone = bool(CHAO_LETTER_RE.search(body))
    body_no_tone = TRAILING_CHAO_LETTERS_RE.sub("", body).strip()

    # Empty reading body -> strictly 1 REJECTED token (`EMPTY_SEGMENT_BODY`) per §4.2 L47 rule ①
    if not body_no_tone:
        return SequenceIngestResult(
            raw_str,
            (stripped,),
            (None,),
            (),
            tuple(ops),
            "REJECTED",
            "EMPTY_SEGMENT_BODY",
            "LONGEST_MATCH",
            slash_conf,
            ("REJECTED",),
            ("EMPTY_SEGMENT_BODY",),
            False,
        )

    body_mapped = _apply_custom_map(body_no_tone, profile, ops).strip()
    if not body_mapped:
        return SequenceIngestResult(
            raw_str,
            (stripped,),
            (None,),
            (),
            tuple(ops),
            "REJECTED",
            "EMPTY_SEGMENT_BODY",
            "LONGEST_MATCH",
            slash_conf,
            ("REJECTED",),
            ("EMPTY_SEGMENT_BODY",),
            False,
        )

    if ASCII_DIGIT_RE.search(body_mapped):
        code = (
            "ANOMALOUS_DIGIT_MIXED_WITH_TONE_LETTER"
            if had_chao_tone
            else "ANOMALOUS_DIGIT_IN_IPA"
        )
        return SequenceIngestResult(
            raw_str, (stripped,), (None,), (), tuple(ops), "REJECTED", code,
            "LONGEST_MATCH", slash_conf, ("REJECTED",), (code,), False,
        )

    if CHAO_LETTER_RE.search(body_mapped):
        return SequenceIngestResult(
            raw_str, (stripped,), (None,), (), tuple(ops), "REJECTED",
            "INLINE_TONE_LETTER", "LONGEST_MATCH", slash_conf,
            ("REJECTED",), ("INLINE_TONE_LETTER",), False,
        )

    if _has_forbidden_control_or_punct(body_mapped, profile):
        if body_mapped == "?":
            return SequenceIngestResult(
                raw_str, ("?",), (None,), (("?",),), tuple(ops), "UNKNOWN",
                "UNKNOWN_BASE_SYMBOL", "LONGEST_MATCH", slash_conf,
                ("UNKNOWN",), ("UNKNOWN_BASE_SYMBOL",), False,
            )
        return SequenceIngestResult(
            raw_str, (stripped,), (None,), (), tuple(ops), "REJECTED",
            "INVALID_NON_IPA_CHARACTER", "LONGEST_MATCH", slash_conf,
            ("REJECTED",), ("INVALID_NON_IPA_CHARACTER",), False,
        )

    has_dot = "." in body_mapped
    chunks = [c for c in re.split(r"[\s.]+", body_mapped) if c]

    all_toks: List[str] = []
    all_parseds: List[Optional[ParsedSegment]] = []
    all_statuses: List[str] = []
    all_failures: List[Optional[str]] = []
    chunk_cands: List[List[Tuple[str, ...]]] = []
    any_tiebar = False
    any_ambig = False
    any_truncated = False

    for chunk in chunks:
        s1_items, chunk_tiebar = _scan_chunk_stage1(chunk, profile, ops, custom_map_applied=True)
        if chunk_tiebar:
            any_tiebar = True
        c_toks, c_parseds, c_statuses, c_failures, c_cands, c_ambig, c_trunc = _resolve_chunk_stage2(
            s1_items, profile, ops
        )
        if c_trunc:
            any_truncated = True
        if profile.homorganic_prenasal and not c_ambig:
            c_toks, c_parseds, c_statuses, c_failures = _merge_homorganic_prenasals(
                c_toks, c_parseds, c_statuses, c_failures, ops
            )
            c_cands = [tuple(c_toks)]
        all_toks.extend(c_toks)
        all_parseds.extend(c_parseds)
        all_statuses.extend(c_statuses)
        all_failures.extend(c_failures)
        chunk_cands.append(c_cands)
        if c_ambig:
            any_ambig = True

    combined_cands: List[Tuple[str, ...]] = []
    for combo in itertools.product(*chunk_cands):
        if len(combined_cands) >= _MAX_AMBIG_CANDIDATES:
            any_truncated = True
            break
        combined_cands.append(tuple(t for part in combo for t in part))

    overall = _worst_status(all_statuses)
    first_fail = next(
        (f for s, f in zip(all_statuses, all_failures) if s == overall and f is not None),
        None,
    )

    if any_ambig:
        bsrc = "AMBIGUOUS"
    elif has_dot:
        bsrc = "EXPLICIT_DOT"
    elif any_tiebar:
        bsrc = "TIEBAR"
    else:
        bsrc = "LONGEST_MATCH"

    return SequenceIngestResult(
        raw_str=raw_str,
        primary_tokens=tuple(all_toks),
        primary_parsed=tuple(all_parseds),
        ambiguity_candidates=tuple(combined_cands),
        ops=tuple(ops),
        status=overall,
        failure_code=first_fail,
        boundary_source=bsrc,
        slash_confidence=slash_conf,
        token_statuses=tuple(all_statuses),
        token_failure_codes=tuple(all_failures),
        candidates_truncated=any_truncated,
    )


# ---------------------------------------------------------------------------
# Tone & slash token normalization (5 explicit denominators, profile-scoped)
# ---------------------------------------------------------------------------
def to_ascii_chao(raw_tone: str) -> str:
    """Convert superscript digits and Chao tone letters to ASCII digits."""
    out: list[str] = []
    for ch in raw_tone:
        if ch in CHAO_LETTER_TO_DIGIT:
            out.append(CHAO_LETTER_TO_DIGIT[ch])
        elif ch in SUPERSCRIPT_TO_DIGIT:
            out.append(SUPERSCRIPT_TO_DIGIT[ch])
        elif ch in SUBSCRIPT_TO_DIGIT:
            out.append(SUBSCRIPT_TO_DIGIT[ch])
        else:
            out.append(ch)
    return "".join(out)


def _allows_zyyy_class(dataset_profile: Optional[str]) -> bool:
    return dataset_profile in (None, "beidazihui")


def is_cldf_tone_token(raw_token: str, dataset_profile: Optional[str] = None) -> bool:
    """Return True if a whitespace-separated CLDF `Segments` token is a tone token."""
    tok = raw_token.strip()
    if not tok:
        return False
    if "/" in tok:
        left, right = tok.split("/", 1)
        if not right:
            return _is_simple_tone_piece(left, dataset_profile)
        return _is_simple_tone_piece(right, dataset_profile) and (
            _is_simple_tone_piece(left, dataset_profile)
            or (_allows_zyyy_class(dataset_profile) and bool(ZYYY_CLASS_RE.match(left)))
            or left in ("*", "")
        )
    return _is_simple_tone_piece(tok, dataset_profile)


def _is_simple_tone_piece(piece: str, dataset_profile: Optional[str] = None) -> bool:
    if not piece:
        return False
    if _allows_zyyy_class(dataset_profile) and ZYYY_CLASS_RE.match(piece):
        return True
    has_tone_char = False
    for ch in piece:
        if ch in CHAO_LETTER_TO_DIGIT or ch in SUPERSCRIPT_TO_DIGIT or ch in SUBSCRIPT_TO_DIGIT:
            has_tone_char = True
        elif ch in "012345":
            has_tone_char = True
        elif ch in ("ʔ", "ˀ", "-", "⁻", "⁺", "*"):
            continue
        else:
            return False
    return has_tone_char


def _extract_glottal_events(tone_ascii: str) -> Tuple[str, Tuple[TonePhonationEvent, ...]]:
    """Extract temporal glottal closure events from e.g. Vietnamese `3ʔ5` / `31ʔ`."""
    if "ʔ" not in tone_ascii and "ˀ" not in tone_ascii:
        return tone_ascii, ()
    norm = tone_ascii.replace("ˀ", "ʔ")
    digits_only = norm.replace("ʔ", "")
    events: List[TonePhonationEvent] = []
    if not digits_only:
        return "", (TonePhonationEvent("glottal_closure", "whole"),)
    if norm.startswith("ʔ"):
        events.append(TonePhonationEvent("glottal_closure", "onset"))
    inner = norm.strip("ʔ")
    if "ʔ" in inner:
        events.append(TonePhonationEvent("glottal_closure", "medial"))
    if norm.endswith("ʔ"):
        events.append(TonePhonationEvent("glottal_closure", "offset"))
    return digits_only, tuple(events)


def normalize_tone_token(
    raw_token: Optional[str],
    dataset_profile: Optional[str] = None,
    variety: Optional[str] = None,
    tone_denominator_hint: Optional[str] = None,
) -> ToneIngestResult:
    """Normalize a single tone token (incl. CLDF slash tokens) into 5 explicit denominators."""
    raw_clean = "" if raw_token is None else unicodedata.normalize("NFC", str(raw_token)).strip()

    if tone_denominator_hint == "confirmed_toneless":
        if not raw_clean:
            return ToneIngestResult(
                raw_token="",
                status="OK",
                failure_code=None,
                denominator="confirmed_toneless",
                slash_confidence="NONE",
            )
        return ToneIngestResult(
            raw_token=raw_clean,
            status="REJECTED",
            failure_code="CONFLICTING_TONE_DENOMINATOR_HINT",
            denominator="confirmed_toneless",
            slash_confidence="NONE",
        )

    if tone_denominator_hint == "explicit_neutral" and not raw_clean:
        return ToneIngestResult(
            raw_token="",
            status="OK",
            failure_code=None,
            denominator="explicit_neutral",
            slash_confidence="NONE",
            is_neutral=True,
        )

    if not raw_clean:
        return ToneIngestResult(
            raw_token="" if raw_token is None else raw_token,
            status="OK",
            failure_code=None,
            denominator="unknown_unmarked",
            slash_confidence="NONE",
        )

    tok = raw_clean
    if tok in EXPLICIT_NEUTRAL_LABELS:
        return ToneIngestResult(
            raw_token=tok,
            status="OK",
            failure_code=None,
            denominator="explicit_neutral",
            slash_confidence="NONE",
            raw_tone=tok,
            is_neutral=True,
        )
    ops: List[NormOp] = []

    if "/" in tok:
        left, right = tok.split("/", 1)
        if not right:
            return ToneIngestResult(
                raw_token=tok,
                status="REJECTED",
                failure_code="EMPTY_SLASH_TARGET",
                denominator="unknown_unmarked",
                slash_confidence="UNMAPPED",
                raw_tone=to_ascii_chao(left) if left else None,
            )

        # LiuSinitic has no slash tone convention
        if dataset_profile == "liusinitic":
            return ToneIngestResult(
                raw_token=tok,
                status="UNKNOWN",
                failure_code="UNMAPPED_SLASH_TONE",
                denominator="unknown_unmarked",
                slash_confidence="UNMAPPED",
                raw_tone=to_ascii_chao(left),
            )

        r_asc_raw = to_ascii_chao(right)
        r_asc, r_ev = _extract_glottal_events(r_asc_raw)
        l_asc_raw = to_ascii_chao(left)
        l_asc, _ = _extract_glottal_events(l_asc_raw)

        # Zhongyuan Yinyun placeholders strictly scoped to `beidazihui` (or unspecified generic profile)
        if _allows_zyyy_class(dataset_profile) and (
            ZYYY_CLASS_RE.match(left)
            or (dataset_profile == "beidazihui" and variety and "zhongyuan" in variety.lower())
        ):
            ops.append(NormOp("tone_slash_class_placeholder", tok, f"class={left},chao={r_asc}"))
            return ToneIngestResult(
                raw_token=tok,
                status="OK",
                failure_code=None,
                denominator="class_only",
                slash_confidence="PLACEHOLDER_CLASS",
                raw_tone_class=left,
                placeholder_chao=r_asc if VALID_CHAO_RE.match(r_asc) else None,
                ops=tuple(ops),
            )

        # Unchanged neutral tone ⁰/⁰ (e.g. BeidaSinitic Hefei-414)
        if l_asc == "0" and r_asc == "0" and dataset_profile in (None, "beidasinitic", "houchinese"):
            ops.append(NormOp("tone_slash_unchanged_neutral", tok, "0"))
            return ToneIngestResult(
                raw_token=tok,
                status="OK",
                failure_code=None,
                denominator="explicit_neutral",
                slash_confidence="EXACT_RULE",
                citation_tone="0",
                surface_tone="0",
                is_neutral=True,
                sandhi_unchanged_neutral=True,
                ops=tuple(ops),
            )

        # BeidaZihui synchronic variant pairs vs checked ²²/² norm
        if dataset_profile == "beidazihui":
            if len(l_asc) == 2 and len(r_asc) == 1 and l_asc == r_asc * 2 and VALID_CHAO_RE.match(r_asc):
                ops.append(NormOp("tone_slash_checked_norm", tok, r_asc))
                return ToneIngestResult(
                    raw_token=tok,
                    status="OK",
                    failure_code=None,
                    denominator="comparable_chao",
                    slash_confidence="EXACT_RULE",
                    raw_tone=l_asc,
                    citation_tone=r_asc,
                    phonation_events=r_ev,
                    ops=tuple(ops),
                )
            if VALID_CHAO_RE.match(l_asc) and VALID_CHAO_RE.match(r_asc):
                ops.append(NormOp("tone_slash_variant_pair", tok, f"{l_asc}|{r_asc}"))
                return ToneIngestResult(
                    raw_token=tok,
                    status="OK",
                    failure_code=None,
                    denominator="comparable_chao",
                    slash_confidence="VARIANT_PAIR",
                    citation_tone=r_asc,
                    variant_tones=(l_asc, r_asc),
                    phonation_events=r_ev,
                    ops=tuple(ops),
                )
            return ToneIngestResult(
                raw_token=tok,
                status="UNKNOWN",
                failure_code="UNMAPPED_SLASH_TONE",
                denominator="unknown_unmarked",
                slash_confidence="UNMAPPED",
                raw_tone=l_asc,
            )

        # Require numeric tone LHS (or `*`) for sandhi / non-Chao normalization so `Q/⁵¹` is NOT accepted in houchinese!
        lhs_is_digits = bool(RAW_TONE_DIGITS_RE.match(l_asc))
        if not lhs_is_digits and left not in ("*", ""):
            # Allow multi-digit raw sandhi tokens with hyphen/chao digits only if all digits are 0..5
            cleaned_l = l_asc.replace("-", "").replace("⁻", "").replace("⁺", "")
            if not (cleaned_l and all(c in "012345" for c in cleaned_l)):
                return ToneIngestResult(
                    raw_token=tok,
                    status="UNKNOWN",
                    failure_code="UNMAPPED_SLASH_TONE",
                    denominator="unknown_unmarked",
                    slash_confidence="UNMAPPED",
                    raw_tone=l_asc,
                )

        # Non-Chao zero level e.g. HouChinese `⁰⁴/¹⁴` (NOT neutral tone!)
        if len(l_asc) >= 2 and "0" in l_asc and lhs_is_digits and VALID_CHAO_RE.match(r_asc):
            ops.append(NormOp("tone_slash_non_chao_level", tok, r_asc))
            return ToneIngestResult(
                raw_token=tok,
                status="OK",
                failure_code=None,
                denominator="comparable_chao",
                slash_confidence="EXACT_RULE",
                raw_tone=l_asc,
                citation_tone=r_asc,
                is_neutral=False,
                phonation_events=r_ev,
                ops=tuple(ops),
            )

        if r_asc == "0":
            return ToneIngestResult(
                raw_token=tok,
                status="OK",
                failure_code=None,
                denominator="explicit_neutral",
                slash_confidence="EXACT_RULE",
                surface_tone=l_asc if (VALID_CHAO_RE.match(l_asc) or l_asc == "0") else None,
                citation_tone="0",
                is_neutral=True,
                ops=(NormOp("tone_slash_sandhi_neutral", tok, "0"),),
            )

        if VALID_CHAO_RE.match(r_asc):
            ops.append(NormOp("tone_slash_surface_citation", tok, f"surf={l_asc},cit={r_asc}"))
            return ToneIngestResult(
                raw_token=tok,
                status="OK",
                failure_code=None,
                denominator="comparable_chao",
                slash_confidence="EXACT_RULE",
                surface_tone=l_asc if (VALID_CHAO_RE.match(l_asc) or l_asc == "0") else None,
                raw_tone=l_asc,
                citation_tone=r_asc,
                is_neutral=False,
                phonation_events=r_ev,
                ops=tuple(ops),
            )

        return ToneIngestResult(
            raw_token=tok,
            status="UNKNOWN",
            failure_code="UNMAPPED_SLASH_TONE",
            denominator="unknown_unmarked",
            slash_confidence="UNMAPPED",
            raw_tone=l_asc,
        )

    # Bare (no slash) token
    if _allows_zyyy_class(dataset_profile) and ZYYY_CLASS_RE.match(tok):
        return ToneIngestResult(
            raw_token=tok,
            status="OK",
            failure_code=None,
            denominator="class_only",
            slash_confidence="NONE",
            raw_tone_class=tok,
        )

    asc_raw = to_ascii_chao(tok)
    asc, events = _extract_glottal_events(asc_raw)
    if asc == "0":
        return ToneIngestResult(
            raw_token=tok,
            status="OK",
            failure_code=None,
            denominator="explicit_neutral",
            slash_confidence="NONE",
            citation_tone="0",
            is_neutral=True,
            phonation_events=events,
        )

    if VALID_CHAO_RE.match(asc):
        return ToneIngestResult(
            raw_token=tok,
            status="OK",
            failure_code=None,
            denominator="comparable_chao",
            slash_confidence="NONE",
            citation_tone=asc,
            is_neutral=False,
            phonation_events=events,
        )

    return ToneIngestResult(
        raw_token=tok,
        status="REJECTED" if ASCII_DIGIT_RE.search(asc) else "UNKNOWN",
        failure_code="INVALID_TONE_SYNTAX",
        denominator="unknown_unmarked",
        slash_confidence="NONE",
        raw_tone=asc,
        phonation_events=events,
    )


def split_trailing_tone(raw_syllable: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Split a whole-syllable string into `(segment_body, raw_tone_or_none, error_code_or_none)`."""
    s = raw_syllable.strip()
    if not s:
        return "", None, None

    m_chao = TRAILING_CHAO_LETTERS_RE.search(s)
    if m_chao:
        body = s[: m_chao.start()].strip()
        tone_raw = m_chao.group(0)
        if ASCII_DIGIT_RE.search(body):
            return body, tone_raw, "ANOMALOUS_DIGIT_MIXED_WITH_TONE_LETTER"
        return body, to_ascii_chao(tone_raw), None

    m_extended = _TRAILING_EXTENDED_DIGIT_TONE_RE.search(s)
    if m_extended:
        token = m_extended.group(0)
        if any(ch in SUBSCRIPT_TO_DIGIT or ch in "ʔˀ" for ch in token):
            body = s[: m_extended.start()].strip()
            if body and CHAO_LETTER_RE.search(body):
                return body, token, "ANOMALOUS_DIGIT_MIXED_WITH_TONE_LETTER"
            if body and (body[-1].isdigit() or ASCII_DIGIT_RE.search(body)):
                return body, token, "ANOMALOUS_DIGIT_IN_IPA"
            return body, to_ascii_chao(token), None

    m_sup = TRAILING_SUP_DIGITS_RE.search(s)
    if m_sup:
        body = s[: m_sup.start()].strip()
        if CHAO_LETTER_RE.search(body):
            return body, m_sup.group(0), "ANOMALOUS_DIGIT_MIXED_WITH_TONE_LETTER"
        if ASCII_DIGIT_RE.search(body):
            return body, m_sup.group(0), "ANOMALOUS_DIGIT_IN_IPA"
        return body, to_ascii_chao(m_sup.group(0)), None

    m_dig = TRAILING_ASCII_TONE_RE.search(s)
    if m_dig:
        body = s[: m_dig.start()].strip()
        if CHAO_LETTER_RE.search(body):
            return body, m_dig.group(0), "ANOMALOUS_DIGIT_MIXED_WITH_TONE_LETTER"
        if ASCII_DIGIT_RE.search(body):
            return body, m_dig.group(0), "ANOMALOUS_DIGIT_IN_IPA"
        return body, m_dig.group(0), None

    if ASCII_DIGIT_RE.search(s):
        return s, None, "ANOMALOUS_DIGIT_IN_IPA"

    return s, None, None


__all__ = [
    "CHAO_LETTER_TO_DIGIT",
    "DEFAULT_PROFILE",
    "FINAL_ALIGNMENT_MODES",
    "GLIDE_INITIAL_MODES",
    "PROFILE_CONTRACT_VERSIONS",
    "RETROFLEX_MODES",
    "SEGMENT_SLASH_DATASET_PROFILES",
    "LEGACY_ASPIRATION_CHARS",
    "NORM_PROFILES",
    "NormOp",
    "PREGLOTTAL_DIGRAPH_BASES",
    "PREGLOTTAL_DIGRAPH_EXCLUDED_VOICED",
    "SINOLOGICAL_UPPERCASE_VOWEL_MAP",
    "STATUS_PRIORITY",
    "SUPERSCRIPT_GLIDE_VOWEL_MAP",
    "SUPERSCRIPT_TO_DIGIT",
    "SegmentIngestResult",
    "SequenceIngestResult",
    "SourceProfile",
    "ToneIngestResult",
    "TonePhonationEvent",
    "ingest_segment",
    "ingest_sequence",
    "is_cldf_tone_token",
    "normalize_tone_token",
    "resolve_cldf_segment_slash",
    "split_trailing_tone",
    "to_ascii_chao",
]
