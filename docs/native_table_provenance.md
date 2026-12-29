# SinoPhono Core · Native inventory sources

> **License**: MIT (independently authored for `sinophono-bench`).
> **Clean-Room Declaration**: The built-in base segment table (`132` entries: `98` consonants + `34` vowels), `10`-slot orthogonal modifier syntax, descender diacritic rules, and canonical rendering rules in `sinophono_core/inventory.py` and `sinophono_core/normalize.py` were compiled **independently** from standard International Phonetic Association (IPA) charts, published Chinese phonology / dialectology literature (sources and available page references below), and Unicode Standard character properties — **with zero copying, scraping, or code reuse from** `pyclts`, `lingpy`, `sinopy`, `panphon`, `cddb`, or `cldf-clts/clts` `sounds.tsv`.

---

## 1. Authoring Basis & Literature Traceability

| Component | Exact Count / Scope | Independent Primary Sources |
|---|---:|---|
| Standard IPA pulmonic & non-pulmonic consonants | `98` (incl. `15` plosives, `6` implosives, `20` affricates, `24` fricatives, `2` lateral fricatives, `8` nasals, `18` trills/taps/approximants/laterals, `5` double-articulated `kp, gb, ŋm, mŋ, nɲ`) | IPA Chart (rev. 2015/2020); Bruce Hayes (2009), *Introductory Phonology* (`hayes_introductory_phonology_2009`); 朱晓农 (2010), 《语音学》 (`zhuxiaonong_yuyinxue_2010`, pp. 84, 145, 150, 156, 228–232); Lee & Zee (2019, `lee_zee2019_initial_consonants`, pp. 3–4; 2023, `lee_zee2023_final_consonants`, pp. 2–4) |
| Sinological alveolopalatal series (`ȶ, ȡ, ȵ, ȴ`) | `4` (subset of `98` consonants) | Traditional Chinese dialectology / Sinological IPA (`zhuxiaonong_yuyinxue_2010`, p. 145); preserved distinct from palatal `c, ɟ, ɲ, ʎ` |
| Standard IPA vowels | `28` | IPA Chart (rev. 2015/2020); Zee & Lee (2007, `zee_lee2007_vowel_typology`) |
| Sinological vowels (`ɿ, ʅ, ʮ, ʯ, ᴀ, ᴇ`) | `6` | Bernhard Karlgren / Yuen Ren Chao Sinological transcription; 朱晓农 (2004), 《汉语元音的高顶出位》 (`zhu2004_gaoding_chuwei`, pp. 2, 6, 8); 《汉语方音字汇》 conventions |
| `10`-slot orthogonal modifier system | `10` slots (`pre`, `voice_mod`, `laryngeal_ipa`, `secondary`, `nasal`, `rhotic`, `friction`, `shift`, `duration`, `syl_release`) | IPA diacritic/suprasegmental chart; Unicode Standard `CCC` definitions (explicit codepoint ordering to eliminate `CCC=230` NFC swap ambiguity); `zhuxiaonong_yuyinxue_2010` (pp. 104–114, 150, 156) |
| Explicit-only phonation annotation boundary (`slack, stiff_tense, falsetto, harsh, whisper`) | External `SegmentAnnotation` (zero pseudo-IPA glyphs) | `zhuxiaonong_yuyinxue_2010` (pp. 108, 114, 302–309) |
| Cross-script alias / orthography rules | `ɡ→g`, `tʂ→ʈʂ`, `dʐ→ɖʐ`, `ʦ..ʥ`, `ɚ→ə˞`, `ɷ→ʊ`, `o͘→ɔ`, `iᶻ→i͓`, `U+0331→U+0320`, `Cɦ→Cʱ` (profile-gated) | IPA 1989 Kiel Convention deprecations; Pe̍h-ōe-jī / Sinological usage; `zhu2004_gaoding_chuwei` (p. 2) |
| Syllable schemas (`IMVEV4`, `MSEASyllableSchema`, `GenericAlignedSlotSchema`) | `3` native v4 schemas + frozen `IMVEV3` delegation | Duanmu (2007, `duanmu2007_phonology_standard_chinese`, pp. 50–52, 103); Lee & Zee (2019, 2023); mainland Southeast Asian sesquisyllable typology (`Cə.CV` vs `CCV` vs `CʷV`, Vietnamese `-kp/-ŋm`, Khmer `-c/-ɲ`) |

---

## 2. Scope of the source record

The following entries document the original inventory in the parent project.
The version column identifies its internal specification. SinoPhono Core
starts at release v0.1.0. It uses the native table and does not ship the
legacy v3 adapter, CLTS bridge, raw IPA chart artwork or external data tables.
The declaration and literature references above are the original developers'
provenance record. Inventory changes should include the changed symbols,
source and linguistic rationale.

| Date | Spec Version | Scope | Change Summary | Triggered by CLTS Audit? |
|---|---|---|---|---|
| `2026-12-06` | `v4.0-r7` (Phase 1 `M1a`) | Initial native table compilation | Authored `132` base segments (`98` consonants + `34` vowels), `10`-slot canonical bijection, `DESCENDERS` diacritic rule, `pre_asp × syllabic` mutual exclusion, and two-stage `ingest_sequence` splitter (`DUAL_ATTACH = {ʰ, ˀ, ⁿ}`) | No (independent compilation prior to Phase 4 CLTS bridge) |
| `2026-12-06` | `v4.0-r7` (Tier 1 alias extension) | Ingestion aliases & opt-in `SourceProfile` switches | Added lossless IPA aliases (`˖/˗/˔/˕ → ̟/̠/̝/̞`, `ʚ→ɞ`, `ı→i`, `ᴜ→ʊ`, `ƥ..ʠ→ɓ̊..ʛ̊`, schema-level zero-initial `Ø/○` excluding vowel `ø`) and 3 default-`False` profile switches (`legacy_aspiration_marks` excl. ejective `ʼ`, chunk-initial voiced `preglottal_digraph` per `lee_zee2019_initial_consonants, p.2`, `poj_vowel_nasal_sup_n`) + `SourceProfile.sinological_legacy_preset()`. `132` bases & strict `parse_canonical` bijection unchanged. | No (independent compilation from IPA 1993 deprecations & Lee & Zee 2019) |
| `2026-12-06` | `v4.0-r7` (`step-5` closure) | `PREGLOTTAL_DIGRAPH_BASES` & zero-initial schema boundary | Replaced hand-typed preglottal regex with dynamic derivation from `BASE_SPECS` (`59` voiced consonants with `manner != "implosive"` and `"glottal" not in places`; explicitly excluding the `6` implosives `ɓ, ɗ, ᶑ, ʄ, ɠ, ʛ` and glottal fricative `ɦ`). Unified leading zero-initial sentinel handling (`∅/Ø/○/<ZERO>`, excl. vowel `ø`) across all Schema entrypoints without fabricating a `ParsedSegment`, and aligned single/sequence punctuation checks after single-pass `custom_char_map`. `132` bases & `table_sha256` unchanged. | No (internal code-review contract closure) |
| `2026-12-06` | `v4.0-r7` (Phase 1 closure) | 2 homoglyph aliases, `wu_breathy_digraph` Mn guard & 3 opt-in table switches | Added 2 unambiguous Unicode homoglyph aliases (`Ɂ U+0241 → ʔ`, `ȷ U+0237 → j`), fixed `wu_breathy_digraph` not to strand combining `Mn` on `Cɦ̥` (`U+0325`), and added 3 default-`False` `SourceProfile` switches (`superscript_glide_vowels`: `ᵘ→u̯, ⁱ→i̯`; `sinological_uppercase_vowels`: `A/E/Y/I/Ã/Ẽ/Ĕ/Ă`; `zero_initial_digit_zero` strictly scoped to `encode_split` initial slot) + `SourceProfile.sinological_split_table_preset()`. `132` bases & strict `parse_canonical` bijection unchanged (`BASE_ALIASES` hash updated). | No (independent IPA/Sinological table conventions) |
