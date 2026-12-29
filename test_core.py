"""Handwritten examples only. No corpus, model or network access."""
import unittest
from sinophono_core import SiniticIMVEV4Schema, parse_canonical, render_canonical


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.encode = SiniticIMVEV4Schema().encode_split

    def test_round_trip(self):
        for symbol in ("ŋ", "ɿ", "tɕʰ", "ɕ", "ʅ"):
            with self.subTest(symbol=symbol):
                self.assertEqual(render_canonical(parse_canonical(symbol)), symbol)

    def test_tie_bar_and_pitch(self):
        r = self.encode("t͡sʰ", "ɿ", "˥˩")
        self.assertEqual((r.status, r.slots[0], r.slots[3], r.tone), ("OK", "tsʰ", "ɿ", "51"))

    def test_superscript_pitch(self):
        self.assertEqual(self.encode("tɕʰ", "i", "⁵⁵").tone, "55")

    def test_coda_slot(self):
        self.assertEqual(self.encode("t", "an", "55").slots,
                         ("t", "<PAD>", "<PAD>", "a", "<PAD>", "n"))

    def test_medial(self):
        self.assertEqual(self.encode("t", "ian", "21").slots,
                         ("t", "<PAD>", "i", "a", "<PAD>", "n"))

    def test_ambiguity(self):
        r = self.encode("t", "iuŋ", "35")
        self.assertEqual((r.status, r.failure_code), ("AMBIGUOUS", "AMBIGUOUS_FINAL_ALIGNMENT"))
        self.assertIsNone(r.slots)

    def test_distinct_unambiguous_input(self):
        r = self.encode("t", "iɔŋ", "35")
        self.assertEqual((r.status, r.slots[2], r.slots[3], r.slots[5]), ("OK", "i", "ɔ", "ŋ"))

    def test_missing_pitch(self):
        self.assertIsNone(self.encode("t", "an", None).tone)

    def test_non_ipa(self):
        self.assertEqual(self.encode("!", "an", "55").status, "REJECTED")


    def test_all_base_symbols(self):
        from sinophono_core.inventory import BASE_SPECS, CONSONANT_BASES, VOWEL_BASES
        self.assertEqual((len(CONSONANT_BASES), len(VOWEL_BASES)), (98, 34))
        self.assertEqual(len(BASE_SPECS), 132)
        for symbol in sorted(BASE_SPECS):
            with self.subTest(symbol=symbol):
                self.assertEqual(render_canonical(parse_canonical(symbol)), symbol)

    def test_zero_initial_is_distinct_from_padding(self):
        r = self.encode("Ø", "an", "55")
        self.assertEqual(r.status, "OK")
        self.assertEqual(r.slots[:2], ("<ZERO>", "<PAD>"))

    def test_tone_and_sequence_helpers(self):
        from sinophono_core import ingest_sequence, normalize_tone_token
        self.assertEqual(normalize_tone_token("˨˩").citation_tone, "21")
        self.assertEqual(ingest_sequence("t͡sʰɿ").primary_tokens, ("tsʰ", "ɿ"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
