"""Regression test suite for Micro-Patch V3.2.1 (Meja G & Meja F)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "runner"),
    str(REPO_ROOT / "recipes"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import lab_balaghah_rhetoric as meja_f  # noqa: E402
import lab_nahwu_syntax_profiler as meja_g  # noqa: E402


class TestMicroPatchV321MejaG(unittest.TestCase):
    def test_ism_syart_rejects_post_colon_and_illa_ay_ma_maushulah(self) -> None:
        # 1. Post-colon definition: والضرورة المستقبحة: ما تستوحش منه النفس وتنفر
        sent_colon = [
            {"id": 1, "text": "والضرورة", "lemma": "ضرورة", "upos": "NOUN", "deprel": "nsubj", "head": 4},
            {"id": 2, "text": "المستقبحة", "lemma": "مستقبح", "upos": "ADJ", "deprel": "amod", "head": 1},
            {"id": 3, "text": ":", "lemma": ":", "upos": "PUNCT", "deprel": "punct", "head": 1},
            {"id": 4, "text": "ما", "lemma": "ما", "upos": "DET", "deprel": "root", "head": 0},
            {"id": 5, "text": "تستوحش", "lemma": "استوحش", "upos": "VERB", "deprel": "acl", "head": 4},
            {"id": 6, "text": "منه", "lemma": "من", "upos": "ADP", "deprel": "obl", "head": 5},
            {"id": 7, "text": "النفس", "lemma": "نفس", "upos": "NOUN", "deprel": "nsubj", "head": 5},
            {"id": 8, "text": "تنفر", "lemma": "نفر", "upos": "VERB", "deprel": "conj", "head": 5},
        ]
        hits_colon = meja_g.detect_constructions(sent_colon, enabled=("syart",))
        self.assertFalse(any(h["subtype"] == "ism_syart" for h in hits_colon), msg=f"FP: {hits_colon}")

        # 2. Post-إلا and post-أي: لا آكل من الطعام إلا ما لوّق لي , أي ما خُدِم وجوّد
        sent_illa_ay = [
            {"id": 1, "text": "لا", "lemma": "لا", "upos": "PART", "deprel": "advmod", "head": 2},
            {"id": 2, "text": "آكل", "lemma": "أكل", "upos": "VERB", "deprel": "root", "head": 0},
            {"id": 3, "text": "من", "lemma": "من", "upos": "ADP", "deprel": "case", "head": 4},
            {"id": 4, "text": "الطعام", "lemma": "طعام", "upos": "NOUN", "deprel": "obl", "head": 2},
            {"id": 5, "text": "إلا", "lemma": "إلا", "upos": "PART", "deprel": "mark", "head": 6},
            {"id": 6, "text": "ما", "lemma": "ما", "upos": "DET", "deprel": "obj", "head": 2},
            {"id": 7, "text": "لوّق", "lemma": "لوق", "upos": "VERB", "deprel": "acl", "head": 6},
            {"id": 8, "text": "لي", "lemma": "ل", "upos": "ADP", "deprel": "obl", "head": 7},
            {"id": 9, "text": ",", "lemma": ",", "upos": "PUNCT", "deprel": "punct", "head": 10},
            {"id": 10, "text": "أي", "lemma": "أي", "upos": "CCONJ", "deprel": "cc", "head": 11},
            {"id": 11, "text": "ما", "lemma": "ما", "upos": "DET", "deprel": "appos", "head": 6},
            {"id": 12, "text": "خُدِم", "lemma": "خدم", "upos": "VERB", "deprel": "acl", "head": 11},
            {"id": 13, "text": "يطيب", "lemma": "طاب", "upos": "VERB", "deprel": "conj", "head": 12},
        ]
        hits_illa_ay = meja_g.detect_constructions(sent_illa_ay, enabled=("syart",))
        self.assertFalse(any(h["subtype"] == "ism_syart" for h in hits_illa_ay), msg=f"FP: {hits_illa_ay}")

    def test_ism_syart_catches_man_syarthiyyah_even_when_stanza_mistags_pos(self) -> None:
        # 1. "من عرف أنس ومن جهل استوحش" where Stanza tags من as ADP and أنس as PROPN
        sent_man_anas = [
            {"id": 1, "text": "من", "lemma": "من", "upos": "ADP", "deprel": "case", "head": 2},
            {"id": 2, "text": "عرف", "lemma": "عرف", "upos": "NOUN", "deprel": "obl", "head": 3},
            {"id": 3, "text": "أنس", "lemma": "أنس", "upos": "PROPN", "deprel": "root", "head": 0},
            {"id": 4, "text": "ومن", "lemma": "من", "upos": "ADP", "deprel": "case", "head": 5},
            {"id": 5, "text": "جهل", "lemma": "جهل", "upos": "VERB", "deprel": "conj", "head": 3},
            {"id": 6, "text": "استوحش", "lemma": "استوحش", "upos": "VERB", "deprel": "ccomp", "head": 5},
        ]
        hits1 = meja_g.detect_constructions(sent_man_anas, enabled=("syart",))
        self.assertTrue(any(h["subtype"] == "ism_syart" for h in hits1), msg=f"Missed man syart: {hits1}")

        # 2. "من كفي مئونة لقلقه وقبقبه وذبذبه دخل الجنة" where Stanza mistags كفي as NOUN/obl (NOT VERB)
        sent_man_kufiya = [
            {"id": 1, "text": "من", "lemma": "من", "upos": "ADP", "deprel": "case", "head": 2},
            {"id": 2, "text": "كفي", "lemma": "كفي", "upos": "NOUN", "deprel": "obl", "head": 7},
            {"id": 3, "text": "مئونة", "lemma": "مئونة", "upos": "NOUN", "deprel": "nmod", "head": 2},
            {"id": 4, "text": "لقلقه", "lemma": "لقلق", "upos": "NOUN", "deprel": "nmod", "head": 3},
            {"id": 5, "text": "وقبقبه", "lemma": "قبقب", "upos": "NOUN", "deprel": "conj", "head": 4},
            {"id": 6, "text": "وذبذبه", "lemma": "ذبذب", "upos": "NOUN", "deprel": "conj", "head": 4},
            {"id": 7, "text": "دخل", "lemma": "دخل", "upos": "VERB", "deprel": "root", "head": 0},
            {"id": 8, "text": "الجنة", "lemma": "جنة", "upos": "NOUN", "deprel": "obj", "head": 7},
        ]
        hits2 = meja_g.detect_constructions(sent_man_kufiya, enabled=("syart", "taqdim"))
        self.assertTrue(any(h["type"] == "syart" and h["subtype"] == "ism_syart" for h in hits2), msg=f"Missed: {hits2}")
        self.assertFalse(any(h["type"] == "taqdim" for h in hits2), msg=f"Unexpected taqdim: {hits2}")

        # 3. Even with syart DISABLED, taqdim MUST reject كفي -> دخل when preceded by من
        hits2_taq_only = meja_g.detect_constructions(sent_man_kufiya, enabled=("taqdim",))
        self.assertEqual(hits2_taq_only, [])

    def test_taqdim_obl_requires_jar_or_tanwin_zarf_and_rejects_syart_preceded(self) -> None:
        # Bare passive verb كفي without jar preposition or tanwin -> rejected
        sent_bare = [
            {"id": 1, "text": "كفي", "lemma": "كفي", "upos": "NOUN", "deprel": "obl", "head": 3},
            {"id": 2, "text": "مئونة", "lemma": "مئونة", "upos": "NOUN", "deprel": "nmod", "head": 1},
            {"id": 3, "text": "دخل", "lemma": "دخل", "upos": "VERB", "deprel": "root", "head": 0},
        ]
        self.assertEqual(meja_g.detect_constructions(sent_bare, enabled=("taqdim",)), [])

        # Valid jar-majrur obl_before_verb still passes
        sent_valid_jar = [
            {"id": 1, "text": "في", "lemma": "في", "upos": "ADP", "deprel": "case", "head": 2},
            {"id": 2, "text": "الدار", "lemma": "دار", "upos": "NOUN", "deprel": "obl", "head": 4},
            {"id": 3, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "deprel": "nsubj", "head": 4},
            {"id": 4, "text": "يقيم", "lemma": "أقام", "upos": "VERB", "deprel": "root", "head": 0},
        ]
        hits_jar = meja_g.detect_constructions(sent_valid_jar, enabled=("taqdim",))
        self.assertEqual(len(hits_jar), 1)
        self.assertEqual(hits_jar[0]["subtype"], "obl_before_verb")


class TestMicroPatchV321MejaF(unittest.TestCase):
    def test_jinas_naqis_rejects_mim_prefix_isytiqaq(self) -> None:
        # تأثّر / متأثّر (تاثر / متاثر, root أ-ث-ر) MUST be rejected
        self.assertTrue(meja_f._is_same_root_inflection_or_plural("تاثر", "متاثر"))
        res = meja_f.detect_jinas("إن القلب يتأثر بما يراه، فتأثر الرجل وهو متأثر بشدة.", morph_analyzer=None)
        self.assertEqual(res["jinas_naqis_count"], 0, msg=f"Unexpected jinas_naqis: {res}")

    def test_persian_quote_context_filter_blocks_foreign_markers_but_keeps_al_farisi(self) -> None:
        persian_page = 'وقالوا بالفارسية: "كراز بوستت بارون ببائي نشناسيم" ومعناه معروف عندهم.'
        item_persian = {
            "majaz_type": "tasybih",
            "subtype": "تشبيه بليغ",
            "phrase": "كراز بوستت بارون ببائي نشناسيم",
            "tenor_mushabbah": "الحال",
            "vehicle_mushabbah_bih": "المطر",
            "explanation": "تشبيه بليغ منقول في سياق المقارنة بين اللغات.",
            "confidence": 0.88,
        }
        cleaned, counts = meja_f.postprocess_majaz_items([item_persian], page_text=persian_page)
        self.assertEqual(cleaned, [])
        self.assertGreaterEqual(counts["persian_or_short_filtered_count"], 1)

        # Must NOT falsely block valid Arabic majaz on a page mentioning أبو علي الفارسي
        farisi_page = "قال أبو علي الفارسي رحمه الله: وكان نور اليقين يضيء القلوب."
        item_ar = {
            "majaz_type": "tasybih",
            "subtype": "تشبيه بليغ",
            "phrase": "نور اليقين",
            "tenor_mushabbah": "اليقين",
            "vehicle_mushabbah_bih": "النور",
            "explanation": "تشبيه بليغ لليقين بالنور في الهداية والوضوح.",
            "confidence": 0.91,
        }
        cleaned_ar, _ = meja_f.postprocess_majaz_items([item_ar], page_text=farisi_page)
        self.assertEqual(len(cleaned_ar), 1)

    def test_explicit_tasybih_adat_kaf_kama_and_same_page_substring_dedup(self) -> None:
        self.assertTrue(meja_f._has_explicit_tasybih_adat("تمكو فريصته كشدق الأعلم"))
        self.assertTrue(meja_f._has_explicit_tasybih_adat("كما يضيء البدر في الظلام"))
        self.assertFalse(meja_f._has_explicit_tasybih_adat("كشف لك قناع المعنى"))

        page_text = "تمكو فريصته كشدق الأعلم، وهو كما يضيء البدر في الظلام."
        items = [
            # Full phrase with كشدق -> tasybih / تشبيه مرسل
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "تمكو فريصته كشدق الأعلم",
                "tenor_mushabbah": "فريصته",
                "vehicle_mushabbah_bih": "شدق الأعلم",
                "explanation": "تشبيه لسعة الجرح بشدق البعير الأعلم بأداة التشبيه الكاف.",
                "confidence": 0.92,
            },
            # Substring duplicate on the same page -> MUST be dropped
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه مرسل",
                "phrase": "كشدق الأعلم",
                "tenor_mushabbah": "الجرح",
                "vehicle_mushabbah_bih": "شدق الأعلم",
                "explanation": "تشبيه مرسل باستعمال الكاف للشدق الأعلم.",
                "confidence": 0.85,
            },
            # Phrase with كما and empty subtype -> MUST become تشبيه مرسل
            {
                "majaz_type": "tasybih",
                "subtype": "",
                "phrase": "كما يضيء البدر في الظلام",
                "tenor_mushabbah": "الهدى",
                "vehicle_mushabbah_bih": "البدر",
                "explanation": "تشبيه واضح لظهور الحق بضياء البدر في الظلام.",
                "confidence": 0.89,
            },
        ]
        cleaned, counts = meja_f.postprocess_majaz_items(items, page_text=page_text)
        self.assertEqual(len(cleaned), 2, msg=f"Unexpected items: {cleaned}")
        by_phrase = {it["phrase"]: it for it in cleaned}
        self.assertIn("تمكو فريصته كشدق الأعلم", by_phrase)
        self.assertNotIn("كشدق الأعلم", by_phrase)
        self.assertEqual(by_phrase["تمكو فريصته كشدق الأعلم"]["majaz_type"], "tasybih")
        self.assertEqual(by_phrase["تمكو فريصته كشدق الأعلم"]["subtype"], "تشبيه مرسل")
        self.assertEqual(by_phrase["كما يضيء البدر في الظلام"]["majaz_type"], "tasybih")
        self.assertEqual(by_phrase["كما يضيء البدر في الظلام"]["subtype"], "تشبيه مرسل")
        self.assertGreaterEqual(counts["deduped_phrase_count"], 1)


if __name__ == "__main__":
    unittest.main()
