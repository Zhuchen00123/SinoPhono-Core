"""Pure-MIT native compositional Sinitic + MSEA phonological inventory (`sinophono` v4.0).

Zero runtime external file dependencies (`sounds.tsv` is NOT read here).
Implements:
  - 132 independently compiled base segments (98 consonants + 34 vowels)
  - 10 orthogonal modifier slots with explicit canonical codepoint ordering
  - Strict bijective `parse_canonical(canon_str) <-> render_canonical(parsed)`
  - Derived read-only `@property` attributes that do not alter equality/hashing
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Literal, Mapping, Optional, Sequence, Tuple

SPEC_VERSION = "v4.0-r7"
R0B_INVENTORY_EXTENSION_VERSION = "sinophono.inventory.r0b-v1"

# ---------------------------------------------------------------------------
# Reserved token IDs & strings (compatible with v3/v4 bundle layout)
# ---------------------------------------------------------------------------
SEG_PAD_ID = 0
SEG_MASK_ID = 1
SEG_UNK_ID = 2
SEG_ZERO_ID = 3
RESERVED_SEG_TOKENS: Tuple[str, ...] = ("<PAD>", "<MASK>", "<UNK>", "<ZERO>")

TONE_PAD_ID = 0
TONE_MASK_ID = 1
TONE_UNK_ID = 2
RESERVED_TONE_TOKENS: Tuple[str, ...] = ("<PAD>", "<MASK>", "<UNK>")

# ---------------------------------------------------------------------------
# Modifier slot enums & exact Unicode codepoint tables
# ---------------------------------------------------------------------------
PRENASAL_PLACES: Tuple[str, ...] = (
    "none",
    "labial",
    "coronal",
    "palatal",
    "velar",
    "uvular",
)
PRENASAL_TO_CHAR: Dict[str, str] = {
    "labial": "\u1d50",   # ᵐ
    "coronal": "\u207f",  # ⁿ
    "palatal": "\u1dae",  # ᶮ
    "velar": "\u1d51",    # ᵑ
    "uvular": "\u1db0",   # ᶰ
}
CHAR_TO_PRENASAL: Dict[str, str] = {v: k for k, v in PRENASAL_TO_CHAR.items()}
SLOT1_ONLY_PRENASAL_CHARS: FrozenSet[str] = frozenset(
    {"\u1d50", "\u1dae", "\u1d51", "\u1db0"}  # ᵐ, ᶮ, ᵑ, ᶰ (not ⁿ which is also Slot 10)
)

PRE_GLOTTAL_CHAR = "\u02c0"  # ˀ
PRE_ASP_CHAR = "\u02b0"      # ʰ
SLOT1_PRE_CHARS: FrozenSet[str] = frozenset(
    {PRE_GLOTTAL_CHAR, PRE_ASP_CHAR, *PRENASAL_TO_CHAR.values()}
)

VOICE_MODS: Tuple[str, ...] = ("none", "devoiced", "revoiced")
DEVOICED_BELOW = "\u0325"  # ̥
DEVOICED_ABOVE = "\u030a"  # ̊
REVOICED_CHAR = "\u032c"   # ̬

LARYNGEAL_IPAS: Tuple[str, ...] = (
    "none",
    "aspirated",
    "breathy",
    "creaky",
    "glottalized",
    "ejective",
)
BREATHY_VOWEL_COMB = "\u0324"  # ̤
BREATHY_CONS_SUP = "\u02b1"    # ʱ
CREAKY_COMB = "\u0330"         # ̰
ASP_SUP = "\u02b0"             # ʰ
GLOTTAL_SUP = "\u02c0"         # ˀ
EJECTIVE_SUP = "\u02bc"        # ʼ
SLOT3_POST_CHARS: FrozenSet[str] = frozenset(
    {BREATHY_VOWEL_COMB, BREATHY_CONS_SUP, CREAKY_COMB, ASP_SUP, GLOTTAL_SUP, EJECTIVE_SUP}
)

SECONDARY_ORDER: Tuple[str, ...] = (
    "labial",
    "palatal",
    "lab_pal",
    "velar",
    "pharyng",
)
SECONDARY_RANK: Dict[str, int] = {k: i for i, k in enumerate(SECONDARY_ORDER)}
SECONDARY_TO_CHAR: Dict[str, str] = {
    "labial": "\u02b7",   # ʷ
    "palatal": "\u02b2",  # ʲ
    "lab_pal": "\u1da3",  # ᶣ
    "velar": "\u02e0",    # ˠ
    "pharyng": "\u02e4",  # ˤ
}
CHAR_TO_SECONDARY: Dict[str, str] = {v: k for k, v in SECONDARY_TO_CHAR.items()}
ORDINARY_VOWEL_SECONDARY: FrozenSet[str] = frozenset({"velar", "pharyng"})

NASAL_COMB = "\u0303"  # ̃
PRECOMPOSED_NASAL_ENCODE: Dict[str, str] = {
    "a": "\u00e3",  # ã
    "e": "\u1ebd",  # ẽ
    "i": "\u0129",  # ĩ
    "o": "\u00f5",  # õ
    "u": "\u0169",  # ũ
    "y": "\u1ef9",  # ỹ
}
PRECOMPOSED_NASAL_DECODE: Dict[str, str] = {
    v: k for k, v in PRECOMPOSED_NASAL_ENCODE.items()
}

RHOTIC_CHAR = "\u02de"  # ˞

FRICTIONS: Tuple[str, ...] = ("none", "coronal_fric", "labial_fric")
FRIC_CORONAL_COMB = "\u0353"  # ͓
FRIC_CORONAL_ALIAS = "\u1dbb"  # ᶻ (alias mapped by ingest_segment)
FRIC_LABIAL_SUP = "\u1d5d"     # ᵝ

SHIFT_FB_VALS: Tuple[str, ...] = ("none", "advanced", "retracted")
SHIFT_HT_VALS: Tuple[str, ...] = ("none", "raised", "lowered")
SHIFT_CENT_VALS: Tuple[str, ...] = ("none", "centralized", "mid_centralized")
SHIFT_RND_VALS: Tuple[str, ...] = ("none", "more_rounded", "less_rounded")
SHIFT_TR_VALS: Tuple[str, ...] = ("none", "atr", "rtr")
SHIFT_COR_VALS: Tuple[str, ...] = ("none", "dental", "apical", "laminal")

SHIFT_TO_CHAR: Dict[Tuple[str, str], str] = {
    ("cor", "dental"): "\u032a",           # ̪
    ("cor", "apical"): "\u033a",           # ̺
    ("cor", "laminal"): "\u033b",          # ̻
    ("tr", "atr"): "\u0318",               # ̘
    ("tr", "rtr"): "\u0319",               # ̙
    ("ht", "raised"): "\u031d",            # ̝
    ("ht", "lowered"): "\u031e",           # ̞
    ("fb", "advanced"): "\u031f",          # ̟
    ("fb", "retracted"): "\u0320",         # ̠
    ("rnd", "more_rounded"): "\u0339",     # ̹
    ("rnd", "less_rounded"): "\u031c",     # ̜
    ("cent", "centralized"): "\u0308",     # ̈
    ("cent", "mid_centralized"): "\u033d", # ̽
}
CHAR_TO_SHIFT: Dict[str, Tuple[str, str]] = {v: k for k, v in SHIFT_TO_CHAR.items()}
RETRACTED_VARIANT_CHAR = "\u0331"  # ̱ (macron below -> retracted U+0320)
# Spacing modifier variants of Shift axes (normalized to canonical combining marks by ingest)
SHIFT_SPACING_VARIANTS: Dict[str, Tuple[str, str]] = {
    "\u02d6": ("fb", "advanced"),   # ˖ -> ̟ (U+031F)
    "\u02d7": ("fb", "retracted"),  # ˗ -> ̠ (U+0320)
    "\u02d4": ("ht", "raised"),     # ˔ -> ̝ (U+031D)
    "\u02d5": ("ht", "lowered"),    # ˕ -> ̞ (U+031E)
}
SHIFT_AXIS_ORDER: Tuple[str, ...] = ("cor", "tr", "ht", "fb", "rnd", "cent")

DURATIONS: Tuple[str, ...] = ("normal", "long", "half_long", "extra_short")
LONG_CHAR = "\u02d0"        # ː
HALF_LONG_CHAR = "\u02d1"   # ˑ
EXTRA_SHORT_COMB = "\u0306" # ̆

SYLLABICITIES: Tuple[str, ...] = ("default", "syllabic", "non_syllabic")
SYLLABIC_BELOW = "\u0329"     # ̩
SYLLABIC_ABOVE = "\u030d"     # ̍
NON_SYLLABIC_COMB = "\u032f"  # ̯

RELEASES: Tuple[str, ...] = ("default", "unreleased", "lateral", "nasal")
RELEASE_TO_CHAR: Dict[str, str] = {
    "unreleased": "\u031a",  # ̚
    "lateral": "\u02e1",     # ˡ
    "nasal": "\u207f",       # ⁿ
}
CHAR_TO_RELEASE: Dict[str, str] = {v: k for k, v in RELEASE_TO_CHAR.items()}
SLOT10_RELEASE_CHARS: FrozenSet[str] = frozenset(RELEASE_TO_CHAR.values())

# Exact intersection Slot 1 ∩ (Slot 3 ∪ Slot 10) = {ʰ, ˀ, ⁿ}
DUAL_ATTACH_CHARS: FrozenSet[str] = SLOT1_PRE_CHARS & (SLOT3_POST_CHARS | SLOT10_RELEASE_CHARS)
assert DUAL_ATTACH_CHARS == frozenset({"\u02b0", "\u02c0", "\u207f"})

TIEBAR_CHARS: FrozenSet[str] = frozenset({"\u0361", "\u035c"})  # ͡ , ͜
DOT_ABOVE_RIGHT = "\u0358"  # ͘ (o͘ -> ɔ alias; unmapped on other bases like ɤ͘)

# Descender base set (uses U+030A ring above and U+030D vertical line above)
DESCENDERS: FrozenSet[str] = frozenset(
    {
        "g", "j", "p", "q", "y",
        "ŋ", "ɳ", "ɲ", "ȵ",
        "ɖ", "ʈ", "ɭ", "ɽ",
        "ɟ", "ʄ", "ʝ", "ɰ",
        "ɣ", "ʐ", "ʒ", "ʁ",
        "ʕ", "χ", "ɱ",
        "ɓ", "ɗ", "ᶑ", "ɠ", "ʛ",
    }
)

# Frozen stop coda bases (has_checked_coda = True iff E.base in STOP_CODA_BASES)
STOP_CODA_BASES: FrozenSet[str] = frozenset({"p", "t", "c", "k", "q", "kp", "ʔ"})
NASAL_CODA_BASES: FrozenSet[str] = frozenset({"m", "n", "ȵ", "ɳ", "ɲ", "ŋ", "ɴ", "ŋm", "mŋ", "nɲ"})
SINITIC_CODA_BASES: FrozenSet[str] = STOP_CODA_BASES | NASAL_CODA_BASES
MSEA_CODA_BASES: FrozenSet[str] = SINITIC_CODA_BASES | frozenset({"l", "r", "s", "h", "j", "w", "ɥ", "ɰ", "ɹ", "ɻ"})

# Known non-canonical base/digraph aliases (checked by parse_canonical and expanded by ingest)
BASE_ALIASES: Dict[str, str] = {
    "\u0261": "g",   # ɡ -> g
    "\u0277": "ʊ",   # ɷ -> ʊ
    "\u0269": "ɪ",   # ɩ -> ɪ
    "\u029a": "ɞ",   # ʚ (retired closed reversed epsilon) -> ɞ
    "\u0131": "i",   # ı (dotless i) -> i
    "\u0237": "j",   # ȷ (dotless j) -> j
    "\u0241": "ʔ",   # Ɂ (capital glottal stop homoglyph) -> ʔ
    "\u1d1c": "ʊ",   # ᴜ (Sinological small-cap U) -> ʊ
    "\u02a6": "ts",  # ʦ -> ts
    "\u02a3": "dz",  # ʣ -> dz
    "\u02a7": "tʃ",  # ʧ -> tʃ
    "\u02a4": "dʒ",  # ʤ -> dʒ
    "\u02a8": "tɕ",  # ʨ -> tɕ
    "\u02a5": "dʑ",  # ʥ -> dʑ
    "tʂ": "ʈʂ",      # Sinological retroflex affricate
    "dʐ": "ɖʐ",
    "o\u0358": "ɔ",  # POJ/Hokkien open-o
}
# Compound precomposed aliases: rhotacized vowels & retired 1993 IPA voiceless implosives
COMPOUND_ALIASES: Dict[str, Tuple[str, str]] = {
    "\u025a": ("ə", RHOTIC_CHAR),     # ɚ -> ə˞
    "\u025d": ("ɜ", RHOTIC_CHAR),     # ɝ -> ɜ˞
    "\u01a5": ("ɓ", DEVOICED_ABOVE),  # ƥ -> ɓ̊ (descender ring above)
    "\u01ad": ("ɗ", DEVOICED_ABOVE),  # ƭ -> ɗ̊
    "\u0188": ("ʄ", DEVOICED_ABOVE),  # ƈ -> ʄ̊
    "\u0199": ("ɠ", DEVOICED_ABOVE),  # ƙ -> ɠ̊
    "\u02a0": ("ʛ", DEVOICED_ABOVE),  # ʠ -> ʛ̊
}

# All known post-base modifier characters (canonical + recognized variant/alias diacritics)
ALL_KNOWN_POST_MOD_CHARS: FrozenSet[str] = frozenset(
    {
        NASAL_COMB,
        SYLLABIC_BELOW,
        SYLLABIC_ABOVE,
        NON_SYLLABIC_COMB,
        DEVOICED_BELOW,
        DEVOICED_ABOVE,
        REVOICED_CHAR,
        BREATHY_VOWEL_COMB,
        BREATHY_CONS_SUP,
        CREAKY_COMB,
        ASP_SUP,
        GLOTTAL_SUP,
        EJECTIVE_SUP,
        FRIC_CORONAL_COMB,
        FRIC_CORONAL_ALIAS,
        FRIC_LABIAL_SUP,
        EXTRA_SHORT_COMB,
        RETRACTED_VARIANT_CHAR,
        RHOTIC_CHAR,
        LONG_CHAR,
        HALF_LONG_CHAR,
        *SECONDARY_TO_CHAR.values(),
        *SHIFT_TO_CHAR.values(),
        *SHIFT_SPACING_VARIANTS.keys(),
        *RELEASE_TO_CHAR.values(),
    }
)

# Canonical post-base render rank (strictly increasing for canonical segments)
_POST_RANK_NASAL = 10
_POST_RANK_SYL = 20
_POST_RANK_VOICE = 30
_POST_RANK_LAR_COMB = 40
_POST_RANK_FRIC_COMB = 50
_POST_RANK_EXTRA_SHORT = 60
_POST_RANK_SHIFT: Dict[str, int] = {
    "cor": 70,
    "tr": 71,
    "ht": 72,
    "fb": 73,
    "rnd": 74,
    "cent": 75,
}
_POST_RANK_SEC_BASE = 80  # 80..84
_POST_RANK_LAR_SUP = 90
_POST_RANK_RHOTIC = 100
_POST_RANK_FRIC_SUP = 110
_POST_RANK_DUR_SPACING = 120
_POST_RANK_RELEASE = 130

# Homorganic prenasal place groups
_PLACE_TO_PRENASAL_GROUP: Dict[str, str] = {
    "bilabial": "labial",
    "labiodental": "labial",
    "dental": "coronal",
    "alveolar": "coronal",
    "postalveolar": "coronal",
    "retroflex": "coronal",
    "alveolopalatal": "palatal",
    "palatal": "palatal",
    "velar": "velar",
    "uvular": "uvular",
}

OBSTRUENT_MANNERS: FrozenSet[str] = frozenset(
    {"plosive", "implosive", "affricate", "fricative", "lateral_fricative", "double_artic_stop"}
)
SONORANT_CONS_MANNERS: FrozenSet[str] = frozenset(
    {"nasal", "trill", "tap", "approximant", "lateral_approximant", "double_artic_nasal"}
)

PHONATION_EXTRA_VALS: Tuple[str, ...] = (
    "unspecified",
    "slack",
    "stiff_tense",
    "falsetto",
    "harsh",
    "whisper",
)
VOICELESS_SONORANT_TIMINGS: Tuple[str, ...] = (
    "unspecified",
    "full",
    "partial",
    "aspirated_offset",
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class NonCanonicalSegmentError(ValueError):
    """Raised by strict `parse_canonical` / `render_canonical` on invalid input."""

    def __init__(self, code: str, message: str, raw: Optional[str] = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.raw = raw


# ---------------------------------------------------------------------------
# Base segment specifications (exact 98 consonants + 34 vowels = 132)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BaseSpec:
    symbol: str
    kind: Literal["consonant", "vowel"]
    manner: str
    places: Tuple[str, ...] = ()
    voiced: bool = True
    sonority: int = 1
    is_affricate: bool = False
    double_articulated: bool = False
    is_apical_vowel: bool = False
    is_sinological: bool = False
    vowel_height: Optional[str] = None
    vowel_backness: Optional[str] = None
    vowel_rounded: Optional[bool] = None

    @property
    def is_vowel(self) -> bool:
        return self.kind == "vowel"

    @property
    def is_consonant(self) -> bool:
        return self.kind == "consonant"

    @property
    def prenasal_groups(self) -> FrozenSet[str]:
        return frozenset(
            _PLACE_TO_PRENASAL_GROUP[p]
            for p in self.places
            if p in _PLACE_TO_PRENASAL_GROUP
        )


def _c(
    sym: str,
    manner: str,
    places: Tuple[str, ...],
    voiced: bool,
    son: int,
    *,
    aff: bool = False,
    dbl: bool = False,
    sino: bool = False,
) -> BaseSpec:
    return BaseSpec(
        symbol=sym,
        kind="consonant",
        manner=manner,
        places=places,
        voiced=voiced,
        sonority=son,
        is_affricate=aff,
        double_articulated=dbl,
        is_sinological=sino,
    )


def _v(
    sym: str,
    height: str,
    backness: str,
    rounded: bool,
    son: int,
    *,
    apical: bool = False,
    sino: bool = False,
) -> BaseSpec:
    return BaseSpec(
        symbol=sym,
        kind="vowel",
        manner="vowel",
        places=(),
        voiced=True,
        sonority=son,
        is_apical_vowel=apical,
        is_sinological=sino,
        vowel_height=height,
        vowel_backness=backness,
        vowel_rounded=rounded,
    )


_CONSONANT_SPECS: Tuple[BaseSpec, ...] = (
    # 1. Plosives (15)
    _c("p", "plosive", ("bilabial",), False, 1),
    _c("b", "plosive", ("bilabial",), True, 1),
    _c("t", "plosive", ("alveolar",), False, 1),
    _c("d", "plosive", ("alveolar",), True, 1),
    _c("ȶ", "plosive", ("alveolopalatal",), False, 1, sino=True),
    _c("ȡ", "plosive", ("alveolopalatal",), True, 1, sino=True),
    _c("ʈ", "plosive", ("retroflex",), False, 1),
    _c("ɖ", "plosive", ("retroflex",), True, 1),
    _c("c", "plosive", ("palatal",), False, 1),
    _c("ɟ", "plosive", ("palatal",), True, 1),
    _c("k", "plosive", ("velar",), False, 1),
    _c("g", "plosive", ("velar",), True, 1),
    _c("q", "plosive", ("uvular",), False, 1),
    _c("ɢ", "plosive", ("uvular",), True, 1),
    _c("ʔ", "plosive", ("glottal",), False, 1),
    # 2. Implosives (6)
    _c("ɓ", "implosive", ("bilabial",), True, 1),
    _c("ɗ", "implosive", ("alveolar",), True, 1),
    _c("ᶑ", "implosive", ("retroflex",), True, 1),
    _c("ʄ", "implosive", ("palatal",), True, 1),
    _c("ɠ", "implosive", ("velar",), True, 1),
    _c("ʛ", "implosive", ("uvular",), True, 1),
    # 3. Single-root affricates (20)
    _c("pf", "affricate", ("labiodental",), False, 1, aff=True),
    _c("bv", "affricate", ("labiodental",), True, 1, aff=True),
    _c("tθ", "affricate", ("dental",), False, 1, aff=True),
    _c("dð", "affricate", ("dental",), True, 1, aff=True),
    _c("ts", "affricate", ("alveolar",), False, 1, aff=True),
    _c("dz", "affricate", ("alveolar",), True, 1, aff=True),
    _c("tʃ", "affricate", ("postalveolar",), False, 1, aff=True),
    _c("dʒ", "affricate", ("postalveolar",), True, 1, aff=True),
    _c("ʈʂ", "affricate", ("retroflex",), False, 1, aff=True),
    _c("ɖʐ", "affricate", ("retroflex",), True, 1, aff=True),
    _c("tɕ", "affricate", ("alveolopalatal",), False, 1, aff=True),
    _c("dʑ", "affricate", ("alveolopalatal",), True, 1, aff=True),
    _c("tɬ", "affricate", ("alveolar",), False, 1, aff=True),
    _c("dɮ", "affricate", ("alveolar",), True, 1, aff=True),
    _c("cç", "affricate", ("palatal",), False, 1, aff=True),
    _c("ɟʝ", "affricate", ("palatal",), True, 1, aff=True),
    _c("kx", "affricate", ("velar",), False, 1, aff=True),
    _c("gɣ", "affricate", ("velar",), True, 1, aff=True),
    _c("qχ", "affricate", ("uvular",), False, 1, aff=True),
    _c("ɢʁ", "affricate", ("uvular",), True, 1, aff=True),
    # 4. Fricatives (24)
    _c("ɸ", "fricative", ("bilabial",), False, 2),
    _c("β", "fricative", ("bilabial",), True, 2),
    _c("f", "fricative", ("labiodental",), False, 2),
    _c("v", "fricative", ("labiodental",), True, 2),
    _c("θ", "fricative", ("dental",), False, 2),
    _c("ð", "fricative", ("dental",), True, 2),
    _c("s", "fricative", ("alveolar",), False, 2),
    _c("z", "fricative", ("alveolar",), True, 2),
    _c("ʃ", "fricative", ("postalveolar",), False, 2),
    _c("ʒ", "fricative", ("postalveolar",), True, 2),
    _c("ʂ", "fricative", ("retroflex",), False, 2),
    _c("ʐ", "fricative", ("retroflex",), True, 2),
    _c("ɕ", "fricative", ("alveolopalatal",), False, 2),
    _c("ʑ", "fricative", ("alveolopalatal",), True, 2),
    _c("ç", "fricative", ("palatal",), False, 2),
    _c("ʝ", "fricative", ("palatal",), True, 2),
    _c("x", "fricative", ("velar",), False, 2),
    _c("ɣ", "fricative", ("velar",), True, 2),
    _c("χ", "fricative", ("uvular",), False, 2),
    _c("ʁ", "fricative", ("uvular",), True, 2),
    _c("ħ", "fricative", ("pharyngeal",), False, 2),
    _c("ʕ", "fricative", ("pharyngeal",), True, 2),
    _c("h", "fricative", ("glottal",), False, 2),
    _c("ɦ", "fricative", ("glottal",), True, 2),
    # 5. Lateral fricatives (2)
    _c("ɬ", "lateral_fricative", ("alveolar",), False, 2),
    _c("ɮ", "lateral_fricative", ("alveolar",), True, 2),
    # 6. Nasals (8)
    _c("m", "nasal", ("bilabial",), True, 3),
    _c("ɱ", "nasal", ("labiodental",), True, 3),
    _c("n", "nasal", ("alveolar",), True, 3),
    _c("ȵ", "nasal", ("alveolopalatal",), True, 3, sino=True),
    _c("ɳ", "nasal", ("retroflex",), True, 3),
    _c("ɲ", "nasal", ("palatal",), True, 3),
    _c("ŋ", "nasal", ("velar",), True, 3),
    _c("ɴ", "nasal", ("uvular",), True, 3),
    # 7. Trills, taps, approximants, laterals (18)
    _c("ʙ", "trill", ("bilabial",), True, 4),
    _c("r", "trill", ("alveolar",), True, 4),
    _c("ʀ", "trill", ("uvular",), True, 4),
    _c("ⱱ", "tap", ("labiodental",), True, 4),
    _c("ɾ", "tap", ("alveolar",), True, 4),
    _c("ɽ", "tap", ("retroflex",), True, 4),
    _c("ʋ", "approximant", ("labiodental",), True, 5),
    _c("ɹ", "approximant", ("alveolar",), True, 5),
    _c("ɻ", "approximant", ("retroflex",), True, 5),
    _c("j", "approximant", ("palatal",), True, 5),
    _c("ɰ", "approximant", ("velar",), True, 5),
    _c("w", "approximant", ("bilabial", "velar"), True, 5),
    _c("ɥ", "approximant", ("bilabial", "palatal"), True, 5),
    _c("l", "lateral_approximant", ("alveolar",), True, 4),
    _c("ȴ", "lateral_approximant", ("alveolopalatal",), True, 4, sino=True),
    _c("ɭ", "lateral_approximant", ("retroflex",), True, 4),
    _c("ʎ", "lateral_approximant", ("palatal",), True, 4),
    _c("ʟ", "lateral_approximant", ("velar",), True, 4),
    # 8. Double-articulated consonants (5)
    _c("kp", "double_artic_stop", ("bilabial", "velar"), False, 1, dbl=True),
    _c("gb", "double_artic_stop", ("bilabial", "velar"), True, 1, dbl=True),
    _c("ŋm", "double_artic_nasal", ("bilabial", "velar"), True, 3, dbl=True),
    _c("mŋ", "double_artic_nasal", ("bilabial", "velar"), True, 3, dbl=True),
    _c("nɲ", "double_artic_nasal", ("alveolar", "palatal"), True, 3, dbl=True),
)

_VOWEL_SPECS: Tuple[BaseSpec, ...] = (
    # Standard IPA vowels (28)
    _v("i", "close", "front", False, 6),
    _v("y", "close", "front", True, 6),
    _v("ɨ", "close", "central", False, 6),
    _v("ʉ", "close", "central", True, 6),
    _v("ɯ", "close", "back", False, 6),
    _v("u", "close", "back", True, 6),
    _v("ɪ", "near_close", "near_front", False, 6),
    _v("ʏ", "near_close", "near_front", True, 6),
    _v("ʊ", "near_close", "near_back", True, 6),
    _v("e", "close_mid", "front", False, 7),
    _v("ø", "close_mid", "front", True, 7),
    _v("ɘ", "close_mid", "central", False, 7),
    _v("ɵ", "close_mid", "central", True, 7),
    _v("ɤ", "close_mid", "back", False, 7),
    _v("o", "close_mid", "back", True, 7),
    _v("ə", "mid", "central", False, 7),
    _v("ɛ", "open_mid", "front", False, 7),
    _v("œ", "open_mid", "front", True, 7),
    _v("ɜ", "open_mid", "central", False, 7),
    _v("ɞ", "open_mid", "central", True, 7),
    _v("ʌ", "open_mid", "back", False, 7),
    _v("ɔ", "open_mid", "back", True, 7),
    _v("æ", "near_open", "front", False, 8),
    _v("ɐ", "near_open", "central", False, 8),
    _v("a", "open", "front", False, 8),
    _v("ɶ", "open", "front", True, 8),
    _v("ɑ", "open", "back", False, 8),
    _v("ɒ", "open", "back", True, 8),
    # Sinological vowels (6)
    _v("ɿ", "close", "front", False, 6, apical=True, sino=True),
    _v("ʅ", "close", "central", False, 6, apical=True, sino=True),
    _v("ʮ", "close", "front", True, 6, apical=True, sino=True),
    _v("ʯ", "close", "central", True, 6, apical=True, sino=True),
    _v("ᴀ", "open", "central", False, 8, sino=True),
    _v("ᴇ", "mid", "front", False, 7, sino=True),
)

assert len(_CONSONANT_SPECS) == 98
assert len(_VOWEL_SPECS) == 34

BASE_SPECS: Dict[str, BaseSpec] = {
    s.symbol: s for s in (*_CONSONANT_SPECS, *_VOWEL_SPECS)
}
assert len(BASE_SPECS) == 132

CONSONANT_BASES: FrozenSet[str] = frozenset(s.symbol for s in _CONSONANT_SPECS)
VOWEL_BASES: FrozenSet[str] = frozenset(s.symbol for s in _VOWEL_SPECS)
APICAL_VOWEL_BASES: FrozenSet[str] = frozenset({"ɿ", "ʅ", "ʮ", "ʯ"})

# R0-P1-09: explicit curated list of IPA base symbols intentionally outside the
# native 132-base inventory. They stay UNKNOWN/UNKNOWN_BASE_SYMBOL in legacy
# ingestion and are additionally surfaced as a machine-readable quarantine
# reason (`UNSUPPORTED_IPA`) by the R0-B strict adjudicator. The list is frozen
# for r0b-v1 and never implies a claim of complete general-IPA coverage.
UNSUPPORTED_BASE_IPA: Tuple[str, ...] = (
    "ʍ", "ɧ", "ʜ", "ʢ", "ʡ", "ɺ",
    "ʘ", "ǀ", "ǁ", "ǂ", "ǃ",
)
UNSUPPORTED_BASE_SET: FrozenSet[str] = frozenset(UNSUPPORTED_BASE_IPA)
assert UNSUPPORTED_BASE_SET.isdisjoint(BASE_SPECS)


def find_unsupported_ipa_symbols(text: str) -> Tuple[Tuple[str, int, int], ...]:
    """Return `(symbol, start, end)` spans for known-unsupported IPA base symbols."""
    out: list[Tuple[str, int, int]] = []
    for idx, ch in enumerate(text):
        if ch in UNSUPPORTED_BASE_SET:
            out.append((ch, idx, idx + 1))
    return tuple(out)
BASES_LONGEST_FIRST: Tuple[str, ...] = tuple(
    sorted(BASE_SPECS.keys(), key=lambda x: (-len(x), x))
)
NASAL_BASE_TO_PLACE: Dict[str, str] = {
    "m": "labial",
    "ɱ": "labial",
    "n": "coronal",
    "ɳ": "coronal",
    "ȵ": "palatal",
    "ɲ": "palatal",
    "ŋ": "velar",
    "ɴ": "uvular",
}


def uses_above_diacritic(base: str) -> bool:
    """Return True iff combining ring/syllabic line goes above `base`."""
    return bool(base) and (base in DESCENDERS or base[-1] in DESCENDERS)


# ---------------------------------------------------------------------------
# 10-slot canonical structures & external sourced annotation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreModifiers:
    """Slot 1 pre-base modifiers (consonants only)."""

    pre_glottal: bool = False
    pre_asp: bool = False
    prenasal_place: str = "none"

    @property
    def is_default(self) -> bool:
        return (not self.pre_glottal) and (not self.pre_asp) and (self.prenasal_place == "none")


@dataclass(frozen=True)
class ShiftModifiers:
    """Slot 8 articulatory shift axes (each axis mutually exclusive)."""

    fb: str = "none"
    ht: str = "none"
    cent: str = "none"
    rnd: str = "none"
    tr: str = "none"
    cor: str = "none"

    @property
    def is_default(self) -> bool:
        return (
            self.fb == "none"
            and self.ht == "none"
            and self.cent == "none"
            and self.rnd == "none"
            and self.tr == "none"
            and self.cor == "none"
        )


@dataclass(frozen=True)
class SegmentAnnotation:
    """External sourced-only phonation / timing metadata (zero pseudo-IPA glyphs)."""

    phonation_extra: str = "unspecified"
    voiceless_sonorant_timing: str = "unspecified"
    source_ref: str = ""

    def __post_init__(self) -> None:
        if self.phonation_extra not in PHONATION_EXTRA_VALS:
            raise ValueError(f"Invalid phonation_extra={self.phonation_extra!r}")
        if self.voiceless_sonorant_timing not in VOICELESS_SONORANT_TIMINGS:
            raise ValueError(
                f"Invalid voiceless_sonorant_timing={self.voiceless_sonorant_timing!r}"
            )


def _require_bool(val: Any, field_name: str, *, raw: Optional[str] = None) -> bool:
    if type(val) is not bool:
        raise NonCanonicalSegmentError(
            "INVALID_SLOT_TYPE",
            f"Field {field_name!r} requires strict bool, got {type(val).__name__} ({val!r})",
            raw=raw,
        )
    return val


def _require_str(val: Any, field_name: str, *, raw: Optional[str] = None) -> str:
    if type(val) is not str:
        raise NonCanonicalSegmentError(
            "INVALID_SLOT_TYPE",
            f"Field {field_name!r} requires strict str, got {type(val).__name__} ({val!r})",
            raw=raw,
        )
    return val


@dataclass(frozen=True)
class ParsedSegment:
    """Exact 10-slot canonical segment representation.

    Equality (`__eq__`) and hashing (`__hash__`) compare ONLY `base` and the
    10 canonical stored slot fields. All linguistic convenience flags
    (`homorganic`, `is_affricate`, `double_articulated`, etc.) are read-only
    derived `@property` accessors.
    """

    base: str
    pre: PreModifiers = field(default_factory=PreModifiers)          # Slot 1
    voice_mod: str = "none"                                          # Slot 2
    laryngeal_ipa: str = "none"                                      # Slot 3
    secondary: Tuple[str, ...] = ()                                  # Slot 4
    nasal: bool = False                                              # Slot 5
    rhotic: bool = False                                             # Slot 6
    friction: str = "none"                                           # Slot 7
    shift: ShiftModifiers = field(default_factory=ShiftModifiers)    # Slot 8
    duration: str = "normal"                                         # Slot 9
    syllabicity: str = "default"                                     # Slot 10a
    release: str = "default"                                         # Slot 10b
    phonation_style: str = "default"                                 # R0-B: default (murmured) | slack

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ParsedSegment":
        """Construct a `ParsedSegment` from a JSON/dict spec with strict slot types.

        Does NOT pre-filter semantic validity (`validate_segment` checks slot
        contradictions and base applicability), while rejecting non-bool /
        wrong-type values so strict bijection cannot be bypassed via truthy ints
        or strings (e.g. `nasal=2`, `pre_asp="unset"`).
        """
        if not isinstance(data, Mapping):
            raise NonCanonicalSegmentError(
                "INVALID_SLOT_TYPE",
                f"Expected mapping for ParsedSegment.from_dict, got {type(data).__name__}",
            )
        if "base" not in data:
            raise NonCanonicalSegmentError("UNKNOWN_BASE_SYMBOL", "Missing required 'base' key")
        base_val = _require_str(data["base"], "base")

        pre_raw = data.get("pre")
        if pre_raw is None:
            pre = PreModifiers()
        elif isinstance(pre_raw, PreModifiers):
            _require_bool(pre_raw.pre_glottal, "pre.pre_glottal")
            _require_bool(pre_raw.pre_asp, "pre.pre_asp")
            _require_str(pre_raw.prenasal_place, "pre.prenasal_place")
            pre = pre_raw
        elif isinstance(pre_raw, Mapping):
            pre = PreModifiers(
                pre_glottal=_require_bool(pre_raw.get("pre_glottal", False), "pre.pre_glottal"),
                pre_asp=_require_bool(pre_raw.get("pre_asp", False), "pre.pre_asp"),
                prenasal_place=_require_str(pre_raw.get("prenasal_place", "none"), "pre.prenasal_place"),
            )
        else:
            raise NonCanonicalSegmentError(
                "INVALID_SLOT_TYPE",
                f"Field 'pre' requires PreModifiers or mapping, got {type(pre_raw).__name__}",
            )

        shift_raw = data.get("shift")
        if shift_raw is None:
            shift = ShiftModifiers()
        elif isinstance(shift_raw, ShiftModifiers):
            for ax in SHIFT_AXIS_ORDER:
                _require_str(getattr(shift_raw, ax), f"shift.{ax}")
            shift = shift_raw
        elif isinstance(shift_raw, Mapping):
            shift = ShiftModifiers(
                fb=_require_str(shift_raw.get("fb", "none"), "shift.fb"),
                ht=_require_str(shift_raw.get("ht", "none"), "shift.ht"),
                cent=_require_str(shift_raw.get("cent", "none"), "shift.cent"),
                rnd=_require_str(shift_raw.get("rnd", "none"), "shift.rnd"),
                tr=_require_str(shift_raw.get("tr", "none"), "shift.tr"),
                cor=_require_str(shift_raw.get("cor", "none"), "shift.cor"),
            )
        else:
            raise NonCanonicalSegmentError(
                "INVALID_SLOT_TYPE",
                f"Field 'shift' requires ShiftModifiers or mapping, got {type(shift_raw).__name__}",
            )

        sec_raw = data.get("secondary", ())
        if sec_raw is None:
            secondary: Tuple[str, ...] = ()
        elif isinstance(sec_raw, (list, tuple)):
            secondary = tuple(_require_str(x, "secondary[]") for x in sec_raw)
        else:
            raise NonCanonicalSegmentError(
                "INVALID_SLOT_TYPE",
                f"Field 'secondary' requires list/tuple of str, got {type(sec_raw).__name__}",
            )

        return cls(
            base=base_val,
            pre=pre,
            voice_mod=_require_str(data.get("voice_mod", "none"), "voice_mod"),
            laryngeal_ipa=_require_str(data.get("laryngeal_ipa", "none"), "laryngeal_ipa"),
            phonation_style=_require_str(data.get("phonation_style", "default"), "phonation_style"),
            secondary=secondary,
            nasal=_require_bool(data.get("nasal", False), "nasal"),
            rhotic=_require_bool(data.get("rhotic", False), "rhotic"),
            friction=_require_str(data.get("friction", "none"), "friction"),
            shift=shift,
            duration=_require_str(data.get("duration", "normal"), "duration"),
            syllabicity=_require_str(data.get("syllabicity", "default"), "syllabicity"),
            release=_require_str(data.get("release", "default"), "release"),
        )

    @property
    def base_spec(self) -> BaseSpec:
        return BASE_SPECS[self.base]

    @property
    def is_vowel(self) -> bool:
        spec = BASE_SPECS.get(self.base)
        return bool(spec and spec.kind == "vowel")

    @property
    def is_consonant(self) -> bool:
        spec = BASE_SPECS.get(self.base)
        return bool(spec and spec.kind == "consonant")

    @property
    def is_affricate(self) -> bool:
        spec = BASE_SPECS.get(self.base)
        return bool(spec and spec.is_affricate)

    @property
    def double_articulated(self) -> bool:
        spec = BASE_SPECS.get(self.base)
        return bool(spec and spec.double_articulated)

    @property
    def is_apical_vowel(self) -> bool:
        spec = BASE_SPECS.get(self.base)
        return bool(spec and spec.is_apical_vowel)

    @property
    def is_syllabic_consonant(self) -> bool:
        return self.is_consonant and self.syllabicity == "syllabic"

    @property
    def is_non_syllabic_vowel(self) -> bool:
        return self.is_vowel and self.syllabicity == "non_syllabic"

    @property
    def is_stop_coda(self) -> bool:
        return self.base in STOP_CODA_BASES

    @property
    def is_sonorant_consonant(self) -> bool:
        spec = BASE_SPECS.get(self.base)
        return bool(spec and spec.manner in SONORANT_CONS_MANNERS)

    @property
    def is_obstruent(self) -> bool:
        spec = BASE_SPECS.get(self.base)
        return bool(spec and spec.manner in OBSTRUENT_MANNERS)

    @property
    def homorganic(self) -> Optional[bool]:
        """Read-only derived flag: True iff prenasal_place matches base primary place group."""
        if self.pre.prenasal_place == "none":
            return None
        spec = BASE_SPECS.get(self.base)
        if spec is None or not spec.is_consonant:
            return None
        return self.pre.prenasal_place in spec.prenasal_groups

    @property
    def effective_sonority(self) -> int:
        spec = BASE_SPECS[self.base]
        if self.is_non_syllabic_vowel:
            return 5  # glide-like
        if self.is_syllabic_consonant:
            return 6  # nucleus-capable
        return spec.sonority


# ---------------------------------------------------------------------------
# Strict validation, render_canonical, and parse_canonical (exact bijection)
# ---------------------------------------------------------------------------
def validate_segment(parsed: ParsedSegment, *, raw: Optional[str] = None) -> None:
    """Validate `parsed ∈ P_valid`; raises `NonCanonicalSegmentError` on any violation."""
    if not isinstance(parsed, ParsedSegment):
        raise NonCanonicalSegmentError(
            "INVALID_SLOT_TYPE",
            f"Expected ParsedSegment, got {type(parsed).__name__}",
            raw=raw,
        )
    _require_str(parsed.base, "base", raw=raw)
    if not isinstance(parsed.pre, PreModifiers):
        raise NonCanonicalSegmentError(
            "INVALID_SLOT_TYPE",
            f"Field 'pre' requires PreModifiers, got {type(parsed.pre).__name__}",
            raw=raw,
        )
    _require_bool(parsed.pre.pre_glottal, "pre.pre_glottal", raw=raw)
    _require_bool(parsed.pre.pre_asp, "pre.pre_asp", raw=raw)
    _require_str(parsed.pre.prenasal_place, "pre.prenasal_place", raw=raw)
    _require_str(parsed.voice_mod, "voice_mod", raw=raw)
    _require_str(parsed.laryngeal_ipa, "laryngeal_ipa", raw=raw)
    if type(parsed.secondary) is not tuple:
        raise NonCanonicalSegmentError(
            "INVALID_SLOT_TYPE",
            f"Field 'secondary' requires strict tuple, got {type(parsed.secondary).__name__}",
            raw=raw,
        )
    for sec in parsed.secondary:
        _require_str(sec, "secondary[]", raw=raw)
    _require_bool(parsed.nasal, "nasal", raw=raw)
    _require_bool(parsed.rhotic, "rhotic", raw=raw)
    _require_str(parsed.friction, "friction", raw=raw)
    if not isinstance(parsed.shift, ShiftModifiers):
        raise NonCanonicalSegmentError(
            "INVALID_SLOT_TYPE",
            f"Field 'shift' requires ShiftModifiers, got {type(parsed.shift).__name__}",
            raw=raw,
        )
    for ax in SHIFT_AXIS_ORDER:
        _require_str(getattr(parsed.shift, ax), f"shift.{ax}", raw=raw)
    _require_str(parsed.duration, "duration", raw=raw)
    _require_str(parsed.syllabicity, "syllabicity", raw=raw)
    _require_str(parsed.release, "release", raw=raw)

    spec = BASE_SPECS.get(parsed.base)
    if spec is None:
        raise NonCanonicalSegmentError(
            "UNKNOWN_BASE_SYMBOL", f"Unknown base symbol {parsed.base!r}", raw=raw
        )

    # Enum membership checks
    if parsed.pre.prenasal_place not in PRENASAL_PLACES:
        raise NonCanonicalSegmentError(
            "UNKNOWN_MODIFIER", f"Invalid prenasal_place {parsed.pre.prenasal_place!r}", raw=raw
        )
    if parsed.voice_mod not in VOICE_MODS:
        raise NonCanonicalSegmentError(
            "UNKNOWN_MODIFIER", f"Invalid voice_mod {parsed.voice_mod!r}", raw=raw
        )
    if parsed.laryngeal_ipa not in LARYNGEAL_IPAS:
        raise NonCanonicalSegmentError(
            "UNKNOWN_MODIFIER", f"Invalid laryngeal_ipa {parsed.laryngeal_ipa!r}", raw=raw
        )
    if parsed.phonation_style not in ("default", "slack"):
        raise NonCanonicalSegmentError(
            "UNKNOWN_MODIFIER", f"Invalid phonation_style {parsed.phonation_style!r}", raw=raw
        )
    if parsed.phonation_style == "slack" and parsed.laryngeal_ipa != "breathy":
        raise NonCanonicalSegmentError(
            "CONTRADICTORY_MODIFIER_SLOT",
            "phonation_style=slack requires laryngeal_ipa=breathy",
            raw=raw,
        )
    for sec in parsed.secondary:
        if sec not in SECONDARY_RANK:
            raise NonCanonicalSegmentError(
                "UNKNOWN_MODIFIER", f"Invalid secondary articulation {sec!r}", raw=raw
            )
    if len(set(parsed.secondary)) != len(parsed.secondary):
        raise NonCanonicalSegmentError(
            "CONTRADICTORY_MODIFIER_SLOT",
            f"Duplicate secondary articulation in {parsed.secondary!r}",
            raw=raw,
        )
    if tuple(sorted(parsed.secondary, key=lambda x: SECONDARY_RANK[x])) != parsed.secondary:
        raise NonCanonicalSegmentError(
            "NON_CANONICAL_MODIFIER_ORDER",
            f"Secondary articulation out of canonical order: {parsed.secondary!r}",
            raw=raw,
        )
    if parsed.friction not in FRICTIONS:
        raise NonCanonicalSegmentError(
            "UNKNOWN_MODIFIER", f"Invalid friction {parsed.friction!r}", raw=raw
        )
    if parsed.shift.fb not in SHIFT_FB_VALS:
        raise NonCanonicalSegmentError("UNKNOWN_MODIFIER", f"Invalid shift.fb {parsed.shift.fb!r}", raw=raw)
    if parsed.shift.ht not in SHIFT_HT_VALS:
        raise NonCanonicalSegmentError("UNKNOWN_MODIFIER", f"Invalid shift.ht {parsed.shift.ht!r}", raw=raw)
    if parsed.shift.cent not in SHIFT_CENT_VALS:
        raise NonCanonicalSegmentError("UNKNOWN_MODIFIER", f"Invalid shift.cent {parsed.shift.cent!r}", raw=raw)
    if parsed.shift.rnd not in SHIFT_RND_VALS:
        raise NonCanonicalSegmentError("UNKNOWN_MODIFIER", f"Invalid shift.rnd {parsed.shift.rnd!r}", raw=raw)
    if parsed.shift.tr not in SHIFT_TR_VALS:
        raise NonCanonicalSegmentError("UNKNOWN_MODIFIER", f"Invalid shift.tr {parsed.shift.tr!r}", raw=raw)
    if parsed.shift.cor not in SHIFT_COR_VALS:
        raise NonCanonicalSegmentError("UNKNOWN_MODIFIER", f"Invalid shift.cor {parsed.shift.cor!r}", raw=raw)
    if parsed.duration not in DURATIONS:
        raise NonCanonicalSegmentError(
            "UNKNOWN_MODIFIER", f"Invalid duration {parsed.duration!r}", raw=raw
        )
    if parsed.syllabicity not in SYLLABICITIES:
        raise NonCanonicalSegmentError(
            "UNKNOWN_MODIFIER", f"Invalid syllabicity {parsed.syllabicity!r}", raw=raw
        )
    if parsed.release not in RELEASES:
        raise NonCanonicalSegmentError(
            "UNKNOWN_MODIFIER", f"Invalid release {parsed.release!r}", raw=raw
        )

    # Mutual exclusions (checked BEFORE base applicability so contradiction wins)
    if parsed.pre.pre_asp and (parsed.pre.pre_glottal or parsed.pre.prenasal_place != "none"):
        raise NonCanonicalSegmentError(
            "CONTRADICTORY_MODIFIER_SLOT",
            "Slot 1 pre_asp is mutually exclusive with pre_glottal and prenasal_place",
            raw=raw,
        )
    if parsed.pre.pre_asp and parsed.syllabicity == "syllabic":
        raise NonCanonicalSegmentError(
            "CONTRADICTORY_MODIFIER_SLOT",
            "Slot 1 pre_asp is mutually exclusive with Slot 10 syllabic consonant",
            raw=raw,
        )

    # Base applicability rules (Slots 1..10)
    if spec.is_vowel:
        if not parsed.pre.is_default:
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"Slot 1 pre-modifiers are consonant-only (got vowel {parsed.base!r})",
                raw=raw,
            )
        if parsed.voice_mod == "revoiced":
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"revoiced is consonant-only (got vowel {parsed.base!r})",
                raw=raw,
            )
        if parsed.laryngeal_ipa in ("aspirated", "ejective"):
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"laryngeal_ipa={parsed.laryngeal_ipa!r} is consonant-only (got vowel {parsed.base!r})",
                raw=raw,
            )
        if not spec.is_apical_vowel:
            for sec in parsed.secondary:
                if sec not in ORDINARY_VOWEL_SECONDARY:
                    raise NonCanonicalSegmentError(
                        "MODIFIER_INAPPLICABLE_TO_BASE",
                        f"secondary={sec!r} not allowed on ordinary vowel {parsed.base!r}",
                        raw=raw,
                    )
        if parsed.shift.cor != "none":
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"shift.cor={parsed.shift.cor!r} is consonant-only (got vowel {parsed.base!r})",
                raw=raw,
            )
        if parsed.syllabicity == "syllabic":
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"syllabic marker is consonant-only (got vowel {parsed.base!r})",
                raw=raw,
            )
        if parsed.release != "default":
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"release={parsed.release!r} is consonant-only (got vowel {parsed.base!r})",
                raw=raw,
            )
    else:
        if parsed.rhotic:
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"rhotic is vowel-only (got consonant {parsed.base!r})",
                raw=raw,
            )
        if parsed.friction != "none":
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"friction={parsed.friction!r} is vowel-only (got consonant {parsed.base!r})",
                raw=raw,
            )
        if parsed.shift.cent != "none" or parsed.shift.rnd != "none" or parsed.shift.tr != "none":
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"shift cent/rnd/tr are vowel-only (got consonant {parsed.base!r})",
                raw=raw,
            )
        if parsed.syllabicity == "non_syllabic":
            raise NonCanonicalSegmentError(
                "MODIFIER_INAPPLICABLE_TO_BASE",
                f"non_syllabic is vowel-only (got consonant {parsed.base!r})",
                raw=raw,
            )


def render_canonical(parsed: ParsedSegment) -> str:
    """Strict bijection right inverse: render validated `ParsedSegment` to unique canonical string."""
    validate_segment(parsed)
    spec = BASE_SPECS[parsed.base]
    above = uses_above_diacritic(parsed.base)

    out: list[str] = []

    # Slot 1: pre (`ˀ` -> prenasal -> `ʰ`)
    if parsed.pre.pre_glottal:
        out.append(PRE_GLOTTAL_CHAR)
    if parsed.pre.prenasal_place != "none":
        out.append(PRENASAL_TO_CHAR[parsed.pre.prenasal_place])
    if parsed.pre.pre_asp:
        out.append(PRE_ASP_CHAR)

    # Base + Slot 5 nasal precomposition (no other CCC=230 mark ever precedes nasal)
    nasal_emitted = False
    if parsed.nasal and parsed.base in PRECOMPOSED_NASAL_ENCODE:
        out.append(PRECOMPOSED_NASAL_ENCODE[parsed.base])
        nasal_emitted = True
    else:
        out.append(parsed.base)

    # Combining layer:
    # (nasal, syllabicity, voice_mod, laryngeal_comb, friction_comb, extra_short, shift)
    if parsed.nasal and not nasal_emitted:
        out.append(NASAL_COMB)

    if parsed.syllabicity == "syllabic":
        out.append(SYLLABIC_ABOVE if above else SYLLABIC_BELOW)
    elif parsed.syllabicity == "non_syllabic":
        out.append(NON_SYLLABIC_COMB)

    if parsed.voice_mod == "devoiced":
        out.append(DEVOICED_ABOVE if above else DEVOICED_BELOW)
    elif parsed.voice_mod == "revoiced":
        out.append(REVOICED_CHAR)

    if parsed.laryngeal_ipa == "breathy" and (
        spec.is_vowel
        or parsed.phonation_style == "slack"
        or (spec.is_consonant and spec.manner in SONORANT_CONS_MANNERS)
    ):
        # Combining U+0324 = slack/breathy (b̤, a̤); superscript U+02B1 = murmured (bʱ).
        out.append(BREATHY_VOWEL_COMB)
    elif parsed.laryngeal_ipa == "creaky":
        out.append(CREAKY_COMB)

    if parsed.friction == "coronal_fric":
        out.append(FRIC_CORONAL_COMB)

    if parsed.duration == "extra_short":
        out.append(EXTRA_SHORT_COMB)

    for axis in SHIFT_AXIS_ORDER:
        val = getattr(parsed.shift, axis)
        if val != "none":
            out.append(SHIFT_TO_CHAR[(axis, val)])

    # Spacing/superscript layer:
    # secondary -> laryngeal_sup -> rhotic -> friction_sup -> duration_spacing -> release
    for sec in parsed.secondary:
        out.append(SECONDARY_TO_CHAR[sec])

    if parsed.laryngeal_ipa == "aspirated":
        out.append(ASP_SUP)
    elif (
        parsed.laryngeal_ipa == "breathy"
        and spec.is_consonant
        and parsed.phonation_style != "slack"
        and spec.manner not in SONORANT_CONS_MANNERS
    ):
        out.append(BREATHY_CONS_SUP)
    elif parsed.laryngeal_ipa == "glottalized":
        out.append(GLOTTAL_SUP)
    elif parsed.laryngeal_ipa == "ejective":
        out.append(EJECTIVE_SUP)

    if parsed.rhotic:
        out.append(RHOTIC_CHAR)

    if parsed.friction == "labial_fric":
        out.append(FRIC_LABIAL_SUP)

    if parsed.duration == "long":
        out.append(LONG_CHAR)
    elif parsed.duration == "half_long":
        out.append(HALF_LONG_CHAR)

    if parsed.release != "default":
        out.append(RELEASE_TO_CHAR[parsed.release])

    return "".join(out)


def _check_non_canonical_precomposed_vowel(ch: str) -> Optional[Tuple[str, str]]:
    """Return `(base, comb_tail)` for any precomposed base + known combining marks."""
    if ch in PRECOMPOSED_NASAL_DECODE or ch in BASE_SPECS:
        return None
    nfd = unicodedata.normalize("NFD", ch)
    if len(nfd) >= 2 and nfd[0] in BASE_SPECS and all(c in ALL_KNOWN_POST_MOD_CHARS for c in nfd[1:]):
        return nfd[0], nfd[1:]
    return None


def parse_canonical(canon_str: str) -> ParsedSegment:
    """Strict bijection left inverse: parse a single canonical segment string ∈ L_canon."""
    if not isinstance(canon_str, str) or not canon_str:
        raise NonCanonicalSegmentError(
            "UNKNOWN_BASE_SYMBOL", f"Empty or non-string segment {canon_str!r}", raw=str(canon_str)
        )

    for tb in TIEBAR_CHARS:
        if tb in canon_str:
            raise NonCanonicalSegmentError(
                "TIEBAR_IN_CANONICAL",
                f"Tiebar {tb!r} is forbidden in canonical segment {canon_str!r}",
                raw=canon_str,
            )

    i = 0
    n = len(canon_str)

    # 1. Scan Slot 1 pre-modifiers
    pre_glottal = False
    pre_asp = False
    prenasal_place = "none"
    pre_order_ranks: list[int] = []

    while i < n and canon_str[i] in SLOT1_PRE_CHARS:
        ch = canon_str[i]
        if ch == PRE_GLOTTAL_CHAR:
            if pre_glottal:
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT", "Duplicate pre-glottal ˀ", raw=canon_str
                )
            pre_glottal = True
            pre_order_ranks.append(0)
        elif ch in CHAR_TO_PRENASAL:
            if prenasal_place != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT", "Multiple prenasal prefixes", raw=canon_str
                )
            prenasal_place = CHAR_TO_PRENASAL[ch]
            pre_order_ranks.append(1)
        elif ch == PRE_ASP_CHAR:
            if pre_asp:
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT", "Duplicate pre-aspiration ʰ", raw=canon_str
                )
            pre_asp = True
            pre_order_ranks.append(2)
        i += 1

    if pre_asp and (pre_glottal or prenasal_place != "none"):
        raise NonCanonicalSegmentError(
            "CONTRADICTORY_MODIFIER_SLOT",
            "Slot 1 pre_asp is mutually exclusive with pre_glottal/prenasal",
            raw=canon_str,
        )
    if pre_order_ranks != sorted(pre_order_ranks):
        raise NonCanonicalSegmentError(
            "NON_CANONICAL_MODIFIER_ORDER",
            f"Pre-modifiers out of canonical order in {canon_str!r}",
            raw=canon_str,
        )

    if i >= n:
        raise NonCanonicalSegmentError(
            "UNKNOWN_BASE_SYMBOL", f"Missing base symbol in {canon_str!r}", raw=canon_str
        )

    # 2. Match base (detecting aliases & precomposition violations precisely)
    rest = canon_str[i:]
    for alias in sorted(BASE_ALIASES.keys(), key=len, reverse=True):
        if rest.startswith(alias):
            raise NonCanonicalSegmentError(
                "NON_CANONICAL_ALIAS",
                f"Alias {alias!r} must be normalized via ingest_segment",
                raw=canon_str,
            )
    for calias in COMPOUND_ALIASES:
        if rest.startswith(calias):
            raise NonCanonicalSegmentError(
                "NON_CANONICAL_ALIAS",
                f"Compound alias {calias!r} must be normalized via ingest_segment",
                raw=canon_str,
            )

    nasal = False
    nasal_from_precomp = False
    base: Optional[str] = None
    if rest[0] in PRECOMPOSED_NASAL_DECODE:
        base = PRECOMPOSED_NASAL_DECODE[rest[0]]
        nasal = True
        nasal_from_precomp = True
        i += 1
    elif _check_non_canonical_precomposed_vowel(rest[0]) is not None:
        raise NonCanonicalSegmentError(
            "NON_CANONICAL_PRECOMPOSITION",
            f"Non-canonical precomposed segment {rest[0]!r} in {canon_str!r}",
            raw=canon_str,
        )
    else:
        for cand in BASES_LONGEST_FIRST:
            if rest.startswith(cand):
                base = cand
                i += len(cand)
                break

    if base is None:
        raise NonCanonicalSegmentError(
            "UNKNOWN_BASE_SYMBOL", f"Unknown base at {rest!r} in {canon_str!r}", raw=canon_str
        )

    spec = BASE_SPECS[base]
    above = uses_above_diacritic(base)

    # 3. Scan post-base modifiers, diagnosing contradiction -> variant/alias -> order -> precomp
    voice_mod = "none"
    laryngeal_ipa = "none"
    sec_list: list[str] = []
    rhotic = False
    friction = "none"
    shift_vals: Dict[str, str] = {ax: "none" for ax in SHIFT_AXIS_ORDER}
    duration = "normal"
    syllabicity = "default"
    release = "default"
    phonation_style = "default"

    ranks_seen: list[int] = []
    diacritic_variant_err: Optional[str] = None
    alias_err: Optional[str] = None
    unprecomposed_nasal = False

    while i < n:
        ch = canon_str[i]
        # Wu breathy digraph alias C + ɦ
        if ch == "ɦ" and spec.is_consonant:
            raise NonCanonicalSegmentError(
                "NON_CANONICAL_ALIAS",
                f"Consonant + ɦ digraph {canon_str!r} is not canonical (use ʱ via Wu profile)",
                raw=canon_str,
            )

        if ch == NASAL_COMB:
            if nasal:
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT", "Duplicate nasal tilde", raw=canon_str
                )
            nasal = True
            if base in PRECOMPOSED_NASAL_ENCODE:
                unprecomposed_nasal = True
            ranks_seen.append(_POST_RANK_NASAL)

        elif ch in (SYLLABIC_BELOW, SYLLABIC_ABOVE):
            if syllabicity != "default":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate syllabicity modifier",
                    raw=canon_str,
                )
            syllabicity = "syllabic"
            expected = SYLLABIC_ABOVE if above else SYLLABIC_BELOW
            if ch != expected:
                diacritic_variant_err = f"Expected {expected!r} for base {base!r}, got {ch!r}"
            ranks_seen.append(_POST_RANK_SYL)

        elif ch == NON_SYLLABIC_COMB:
            if syllabicity != "default":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate syllabicity modifier",
                    raw=canon_str,
                )
            syllabicity = "non_syllabic"
            ranks_seen.append(_POST_RANK_SYL)

        elif ch in (DEVOICED_BELOW, DEVOICED_ABOVE):
            if voice_mod != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate voice_mod modifier",
                    raw=canon_str,
                )
            voice_mod = "devoiced"
            expected = DEVOICED_ABOVE if above else DEVOICED_BELOW
            if ch != expected:
                diacritic_variant_err = f"Expected {expected!r} for base {base!r}, got {ch!r}"
            ranks_seen.append(_POST_RANK_VOICE)

        elif ch == REVOICED_CHAR:
            if voice_mod != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate voice_mod modifier",
                    raw=canon_str,
                )
            voice_mod = "revoiced"
            ranks_seen.append(_POST_RANK_VOICE)

        elif ch == BREATHY_VOWEL_COMB:
            if laryngeal_ipa != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate laryngeal_ipa modifier",
                    raw=canon_str,
                )
            laryngeal_ipa = "breathy"
            if spec.is_consonant and spec.manner not in SONORANT_CONS_MANNERS:
                # R0-P1-11: obstruent + U+0324 = slack/breathy (b̤), distinct from bʱ.
                # Sonorant default breathy (canonical fuzz) renders/parses m̤ identically.
                phonation_style = "slack"
            ranks_seen.append(_POST_RANK_LAR_COMB)

        elif ch == BREATHY_CONS_SUP:
            if laryngeal_ipa != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate laryngeal_ipa modifier",
                    raw=canon_str,
                )
            laryngeal_ipa = "breathy"
            if spec.is_vowel:
                diacritic_variant_err = "Breathy vowel must render combining ̤ (U+0324)"
            elif spec.is_consonant and spec.manner in SONORANT_CONS_MANNERS:
                diacritic_variant_err = "Sonorant must not use superscript ʱ (U+02B1)"
            ranks_seen.append(_POST_RANK_LAR_SUP)

        elif ch == CREAKY_COMB:
            if laryngeal_ipa != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate laryngeal_ipa modifier",
                    raw=canon_str,
                )
            laryngeal_ipa = "creaky"
            ranks_seen.append(_POST_RANK_LAR_COMB)

        elif ch == ASP_SUP:
            if laryngeal_ipa != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate laryngeal_ipa modifier",
                    raw=canon_str,
                )
            laryngeal_ipa = "aspirated"
            ranks_seen.append(_POST_RANK_LAR_SUP)

        elif ch == GLOTTAL_SUP:
            if laryngeal_ipa != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate laryngeal_ipa modifier",
                    raw=canon_str,
                )
            laryngeal_ipa = "glottalized"
            ranks_seen.append(_POST_RANK_LAR_SUP)

        elif ch == EJECTIVE_SUP:
            if laryngeal_ipa != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate laryngeal_ipa modifier",
                    raw=canon_str,
                )
            laryngeal_ipa = "ejective"
            ranks_seen.append(_POST_RANK_LAR_SUP)

        elif ch == FRIC_CORONAL_COMB:
            if friction != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate friction modifier",
                    raw=canon_str,
                )
            friction = "coronal_fric"
            ranks_seen.append(_POST_RANK_FRIC_COMB)

        elif ch == FRIC_CORONAL_ALIAS:
            if friction != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate friction modifier",
                    raw=canon_str,
                )
            friction = "coronal_fric"
            alias_err = "Superscript ᶻ (U+1DBB) must be normalized to ͓ (U+0353)"
            ranks_seen.append(_POST_RANK_FRIC_COMB)

        elif ch == FRIC_LABIAL_SUP:
            if friction != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate friction modifier",
                    raw=canon_str,
                )
            friction = "labial_fric"
            ranks_seen.append(_POST_RANK_FRIC_SUP)

        elif ch == EXTRA_SHORT_COMB:
            if duration != "normal":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate duration modifier",
                    raw=canon_str,
                )
            duration = "extra_short"
            ranks_seen.append(_POST_RANK_EXTRA_SHORT)

        elif ch in (LONG_CHAR, HALF_LONG_CHAR):
            if duration != "normal":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate duration modifier",
                    raw=canon_str,
                )
            duration = "long" if ch == LONG_CHAR else "half_long"
            ranks_seen.append(_POST_RANK_DUR_SPACING)

        elif ch in CHAR_TO_SHIFT:
            axis, val = CHAR_TO_SHIFT[ch]
            if shift_vals[axis] != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    f"Conflicting or duplicate shift.{axis} modifier",
                    raw=canon_str,
                )
            shift_vals[axis] = val
            ranks_seen.append(_POST_RANK_SHIFT[axis])

        elif ch == RETRACTED_VARIANT_CHAR:
            if shift_vals["fb"] != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate shift.fb modifier",
                    raw=canon_str,
                )
            shift_vals["fb"] = "retracted"
            diacritic_variant_err = "Macron below ̱ (U+0331) must be canonical ̠ (U+0320)"
            ranks_seen.append(_POST_RANK_SHIFT["fb"])

        elif ch in SHIFT_SPACING_VARIANTS:
            axis, val = SHIFT_SPACING_VARIANTS[ch]
            if shift_vals[axis] != "none":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    f"Conflicting or duplicate shift.{axis} modifier",
                    raw=canon_str,
                )
            shift_vals[axis] = val
            canon_ch = SHIFT_TO_CHAR[(axis, val)]
            diacritic_variant_err = (
                f"Spacing shift {ch!r} (U+{ord(ch):04X}) must be canonical {canon_ch!r}"
            )
            ranks_seen.append(_POST_RANK_SHIFT[axis])

        elif ch in CHAR_TO_SECONDARY:
            sec = CHAR_TO_SECONDARY[ch]
            if sec in sec_list:
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    f"Duplicate secondary modifier {ch!r}",
                    raw=canon_str,
                )
            sec_list.append(sec)
            ranks_seen.append(_POST_RANK_SEC_BASE + SECONDARY_RANK[sec])

        elif ch == RHOTIC_CHAR:
            if rhotic:
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT", "Duplicate rhotic hook ˞", raw=canon_str
                )
            rhotic = True
            ranks_seen.append(_POST_RANK_RHOTIC)

        elif ch in CHAR_TO_RELEASE:
            if release != "default":
                raise NonCanonicalSegmentError(
                    "CONTRADICTORY_MODIFIER_SLOT",
                    "Conflicting or duplicate release modifier",
                    raw=canon_str,
                )
            release = CHAR_TO_RELEASE[ch]
            ranks_seen.append(_POST_RANK_RELEASE)

        else:
            if ch in BASE_SPECS:
                raise NonCanonicalSegmentError(
                    "UNKNOWN_MODIFIER",
                    f"Trailing base {ch!r} in single-segment parse_canonical({canon_str!r}); use ingest_sequence",
                    raw=canon_str,
                )
            raise NonCanonicalSegmentError(
                "UNKNOWN_MODIFIER",
                f"Unknown modifier {ch!r} (U+{ord(ch):04X}) in {canon_str!r}",
                raw=canon_str,
            )

        i += 1

    # Raise non-canonical diagnostics in deterministic priority order:
    # 0. Cross-slot mutual exclusion (contradiction beats alias/variant, e.g. ʰn̍ -> CONTRADICTORY_MODIFIER_SLOT)
    if pre_asp and syllabicity == "syllabic":
        raise NonCanonicalSegmentError(
            "CONTRADICTORY_MODIFIER_SLOT",
            "Slot 1 pre_asp is mutually exclusive with Slot 10 syllabic consonant",
            raw=canon_str,
        )
    # 1. Alias / diacritic variant
    if alias_err is not None:
        raise NonCanonicalSegmentError("NON_CANONICAL_ALIAS", alias_err, raw=canon_str)
    if diacritic_variant_err is not None:
        raise NonCanonicalSegmentError(
            "NON_CANONICAL_DIACRITIC_VARIANT", diacritic_variant_err, raw=canon_str
        )
    # 2. Modifier order (before precomposition so aː̃ -> NON_CANONICAL_MODIFIER_ORDER)
    if ranks_seen != sorted(ranks_seen):
        raise NonCanonicalSegmentError(
            "NON_CANONICAL_MODIFIER_ORDER",
            f"Modifiers out of canonical order in {canon_str!r}",
            raw=canon_str,
        )
    # 3. Precomposition (a + U+0303 + ː -> NON_CANONICAL_PRECOMPOSITION)
    if unprecomposed_nasal and not nasal_from_precomp:
        raise NonCanonicalSegmentError(
            "NON_CANONICAL_PRECOMPOSITION",
            f"Expected precomposed nasal vowel for {base!r} in {canon_str!r}",
            raw=canon_str,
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
        secondary=tuple(sec_list),
        nasal=nasal,
        rhotic=rhotic,
        friction=friction,
        shift=ShiftModifiers(**shift_vals),
        duration=duration,
        syllabicity=syllabicity,
        release=release,
        phonation_style=phonation_style,
    )
    validate_segment(parsed, raw=canon_str)

    # Hard bijection self-check
    rendered = render_canonical(parsed)
    if rendered != canon_str:
        raise NonCanonicalSegmentError(
            "NON_CANONICAL_MODIFIER_ORDER",
            f"Canonical mismatch: rendered {rendered!r} != input {canon_str!r}",
            raw=canon_str,
        )
    return parsed


def compute_native_table_sha256() -> str:
    """Deterministic SHA-256 fingerprint covering all 132 bases, 10 modifier slots, and domains."""
    payload = {
        "spec_version": SPEC_VERSION,
        "consonants": [
            [s.symbol, s.manner, list(s.places), s.voiced, s.sonority, s.is_affricate, s.double_articulated, s.is_sinological]
            for s in _CONSONANT_SPECS
        ],
        "vowels": [
            [s.symbol, s.vowel_height, s.vowel_backness, s.vowel_rounded, s.sonority, s.is_apical_vowel, s.is_sinological]
            for s in _VOWEL_SPECS
        ],
        "descenders": sorted(DESCENDERS),
        "descender_rule": "base in DESCENDERS or base[-1] in DESCENDERS",
        "dual_attach": sorted(DUAL_ATTACH_CHARS),
        "slot1_pre_chars": sorted(SLOT1_PRE_CHARS),
        "slot1_only_prenasal_chars": sorted(SLOT1_ONLY_PRENASAL_CHARS),
        "prenasal_places": list(PRENASAL_PLACES),
        "prenasal_to_char": sorted(PRENASAL_TO_CHAR.items()),
        "voice_mods": [list(VOICE_MODS), DEVOICED_BELOW, DEVOICED_ABOVE, REVOICED_CHAR],
        "laryngeal_ipas": [
            list(LARYNGEAL_IPAS),
            BREATHY_VOWEL_COMB,
            BREATHY_CONS_SUP,
            CREAKY_COMB,
            ASP_SUP,
            GLOTTAL_SUP,
            EJECTIVE_SUP,
        ],
        "secondary_order": list(SECONDARY_ORDER),
        "secondary_to_char": sorted(SECONDARY_TO_CHAR.items()),
        "ordinary_vowel_secondary": sorted(ORDINARY_VOWEL_SECONDARY),
        "nasal_comb": NASAL_COMB,
        "precomposed_nasal": sorted(PRECOMPOSED_NASAL_ENCODE.items()),
        "rhotic_char": RHOTIC_CHAR,
        "frictions": [list(FRICTIONS), FRIC_CORONAL_COMB, FRIC_CORONAL_ALIAS, FRIC_LABIAL_SUP],
        "shift_axis_order": list(SHIFT_AXIS_ORDER),
        "shift_domain_vals": {
            "fb": list(SHIFT_FB_VALS),
            "ht": list(SHIFT_HT_VALS),
            "cent": list(SHIFT_CENT_VALS),
            "rnd": list(SHIFT_RND_VALS),
            "tr": list(SHIFT_TR_VALS),
            "cor": list(SHIFT_COR_VALS),
        },
        "shift_to_char": sorted((f"{ax}.{val}", ch) for (ax, val), ch in SHIFT_TO_CHAR.items()),
        "shift_spacing_variants": sorted(
            (ch, f"{ax}.{val}") for ch, (ax, val) in SHIFT_SPACING_VARIANTS.items()
        ),
        "retracted_variant_char": RETRACTED_VARIANT_CHAR,
        "durations": [list(DURATIONS), LONG_CHAR, HALF_LONG_CHAR, EXTRA_SHORT_COMB],
        "syllabicities": [list(SYLLABICITIES), SYLLABIC_BELOW, SYLLABIC_ABOVE, NON_SYLLABIC_COMB],
        "releases": list(RELEASES),
        "release_to_char": sorted(RELEASE_TO_CHAR.items()),
        "base_aliases": sorted(BASE_ALIASES.items()),
        "compound_aliases": sorted((k, list(v)) for k, v in COMPOUND_ALIASES.items()),
        "tiebar_chars": sorted(TIEBAR_CHARS),
        "dot_above_right": DOT_ABOVE_RIGHT,
        "stop_codas": sorted(STOP_CODA_BASES),
        "sinitic_codas": sorted(SINITIC_CODA_BASES),
        "msea_codas": sorted(MSEA_CODA_BASES),
        "nasal_base_to_place": sorted(NASAL_BASE_TO_PLACE.items()),
        "place_to_prenasal_group": sorted(_PLACE_TO_PRENASAL_GROUP.items()),
        "pre_asp_excludes_syllabic": True,
        "strict_bool_slot_types": True,
    }
    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class NativeInventory:
    """Zero-dependency pure-MIT compositional phonological inventory container."""

    def __init__(self) -> None:
        self.spec_version: str = SPEC_VERSION
        self.base_specs: Mapping[str, BaseSpec] = BASE_SPECS
        self.consonants: FrozenSet[str] = CONSONANT_BASES
        self.vowels: FrozenSet[str] = VOWEL_BASES
        self.apical_vowels: FrozenSet[str] = APICAL_VOWEL_BASES
        self.descenders: FrozenSet[str] = DESCENDERS
        self.dual_attach: FrozenSet[str] = DUAL_ATTACH_CHARS
        self.stop_coda_bases: FrozenSet[str] = STOP_CODA_BASES
        self.table_sha256: str = compute_native_table_sha256()

    def __len__(self) -> int:
        return len(self.base_specs)

    def __contains__(self, symbol: object) -> bool:
        return isinstance(symbol, str) and symbol in self.base_specs

    def get_base(self, symbol: str) -> Optional[BaseSpec]:
        return self.base_specs.get(symbol)

    def parse_canonical(self, canon_str: str) -> ParsedSegment:
        return parse_canonical(canon_str)

    def render_canonical(self, parsed: ParsedSegment) -> str:
        return render_canonical(parsed)

    def validate_segment(self, parsed: ParsedSegment) -> None:
        validate_segment(parsed)

    def is_canonical(self, text: str) -> bool:
        try:
            parse_canonical(text)
            return True
        except NonCanonicalSegmentError:
            return False

    def summary(self) -> Dict[str, Any]:
        return {
            "spec_version": self.spec_version,
            "n_bases": len(self.base_specs),
            "n_consonants": len(self.consonants),
            "n_vowels": len(self.vowels),
            "n_standard_ipa_vowels": sum(
                1 for s in _VOWEL_SPECS if not s.is_sinological
            ),
            "n_sinological_vowels": sum(
                1 for s in _VOWEL_SPECS if s.is_sinological
            ),
            "n_modifier_slots": 10,
            "dual_attach": sorted(self.dual_attach),
            "table_sha256": self.table_sha256,
        }


DEFAULT_INVENTORY = NativeInventory()

__all__ = [
    "ALL_KNOWN_POST_MOD_CHARS",
    "APICAL_VOWEL_BASES",
    "BASE_ALIASES",
    "BASE_SPECS",
    "BASES_LONGEST_FIRST",
    "BaseSpec",
    "CHAR_TO_PRENASAL",
    "CHAR_TO_RELEASE",
    "CHAR_TO_SECONDARY",
    "CHAR_TO_SHIFT",
    "COMPOUND_ALIASES",
    "CONSONANT_BASES",
    "DEFAULT_INVENTORY",
    "DESCENDERS",
    "DOT_ABOVE_RIGHT",
    "DUAL_ATTACH_CHARS",
    "DURATIONS",
    "FRICTIONS",
    "LARYNGEAL_IPAS",
    "MSEA_CODA_BASES",
    "NASAL_BASE_TO_PLACE",
    "NASAL_CODA_BASES",
    "NativeInventory",
    "NonCanonicalSegmentError",
    "OBSTRUENT_MANNERS",
    "PHONATION_EXTRA_VALS",
    "PRECOMPOSED_NASAL_DECODE",
    "PRECOMPOSED_NASAL_ENCODE",
    "PRENASAL_PLACES",
    "PRENASAL_TO_CHAR",
    "R0B_INVENTORY_EXTENSION_VERSION",
    "ParsedSegment",
    "PreModifiers",
    "RELEASES",
    "RESERVED_SEG_TOKENS",
    "RESERVED_TONE_TOKENS",
    "SECONDARY_ORDER",
    "SECONDARY_RANK",
    "SECONDARY_TO_CHAR",
    "SEG_MASK_ID",
    "SEG_PAD_ID",
    "SEG_UNK_ID",
    "SEG_ZERO_ID",
    "SHIFT_AXIS_ORDER",
    "SHIFT_SPACING_VARIANTS",
    "SHIFT_TO_CHAR",
    "SINITIC_CODA_BASES",
    "SLOT1_ONLY_PRENASAL_CHARS",
    "SLOT1_PRE_CHARS",
    "SLOT3_POST_CHARS",
    "SLOT10_RELEASE_CHARS",
    "SONORANT_CONS_MANNERS",
    "SPEC_VERSION",
    "STOP_CODA_BASES",
    "SYLLABICITIES",
    "SegmentAnnotation",
    "ShiftModifiers",
    "TIEBAR_CHARS",
    "TONE_MASK_ID",
    "TONE_PAD_ID",
    "TONE_UNK_ID",
    "UNSUPPORTED_BASE_IPA",
    "UNSUPPORTED_BASE_SET",
    "VOICELESS_SONORANT_TIMINGS",
    "VOICE_MODS",
    "VOWEL_BASES",
    "compute_native_table_sha256",
    "find_unsupported_ipa_symbols",
    "parse_canonical",
    "render_canonical",
    "uses_above_diacritic",
    "validate_segment",
]
