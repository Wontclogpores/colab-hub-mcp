"""Unit tests for Phase 2 P0 Recipe Fixes (5 Zone 3 Turats recipes)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "runner"), str(_REPO_ROOT / "recipes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from recipes import (
    lab_diachronic_lexicon,
    lab_morphology_semantics,
    lab_nahwu_syntax_profiler,
    lab_tashkil_pipeline,
    lab_turats_network,
)


class TestPhase2P0Fixes(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. lab_nahwu_syntax_profiler
    # ------------------------------------------------------------------
    def test_p0_nahwu_istithna_rejects_hamza_and_fragments(self) -> None:
        # Reject أَلاَ / أَلاَّ, corrupted sub-word fragment عْدا, and adjectival غير بعيد
        words_false = [
            {"id": 1, "text": "أَلاَ", "lemma": "ألا", "upos": "PART", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "َعْدا", "lemma": "عدا", "upos": "NOUN", "head": 0, "deprel": "root"},
            {"id": 3, "text": "غَيْرَ", "lemma": "غير", "upos": "ADJ", "head": 2, "deprel": "amod"},
            {"id": 4, "text": "بَعِيدٍ", "lemma": "بعيد", "upos": "ADJ", "head": 3, "deprel": "nmod"},
        ]
        hits = lab_nahwu_syntax_profiler.detect_constructions(words_false, enabled=("istithna",))
        self.assertEqual(hits, [])

        # Accept genuine إلا exception particle
        words_true = [
            {"id": 1, "text": "ما", "lemma": "ما", "upos": "PART", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "حضر", "lemma": "حضر", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 3, "text": "إلا", "lemma": "إلا", "upos": "PART", "head": 4, "deprel": "advmod"},
            {"id": 4, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 2, "deprel": "nsubj"},
        ]
        hits_true = lab_nahwu_syntax_profiler.detect_constructions(words_true, enabled=("istithna",))
        self.assertEqual(len(hits_true), 1)
        self.assertEqual(hits_true[0]["type"], "istithna")

    def test_p0_nahwu_syart_clitics_and_reject_min_adp(self) -> None:
        # Cliticized وَلَوْ should be captured as syart
        words_walaw = [
            {"id": 1, "text": "ولو", "lemma": "لو", "upos": "SCONJ", "head": 2, "deprel": "mark"},
            {"id": 2, "text": "شاء", "lemma": "شاء", "upos": "VERB", "head": 3, "deprel": "advcl"},
            {"id": 3, "text": "فعل", "lemma": "فعل", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        hits = lab_nahwu_syntax_profiler.detect_constructions(words_walaw, enabled=("syart",))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["subtype"], "adawat_syart")

        # Preposition مِنْ (ADP) must NOT be tagged as ism_syart
        words_min = [
            {"id": 1, "text": "مِنْ", "lemma": "من", "upos": "ADP", "head": 2, "deprel": "case"},
            {"id": 2, "text": "بغداد", "lemma": "بغداد", "upos": "PROPN", "head": 3, "deprel": "advcl"},
            {"id": 3, "text": "خرج", "lemma": "خرج", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(words_min, enabled=("syart",)), [])

    def test_p0_nahwu_hal_and_taqdim_strict_validation(self) -> None:
        # Reject xcomp under governing verb كان or Case=Nom
        words_kana = [
            {"id": 1, "text": "كان", "lemma": "كان", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "قائما", "lemma": "قائم", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "xcomp"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(words_kana, enabled=("hal",)), [])

        # Reject taqdim when head is ليس or dependent is relative pronoun الذي or start_char >= head.start_char
        words_bad_taqdim = [
            {"id": 1, "text": "الذي", "lemma": "الذي", "upos": "DET", "head": 2, "deprel": "obj", "start_char": 0},
            {"id": 2, "text": "رأيت", "lemma": "رأى", "upos": "VERB", "head": 0, "deprel": "root", "start_char": 6},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(words_bad_taqdim, enabled=("taqdim",)), [])

        # Accept genuine obj_before_verb with verified linear order
        words_good_taqdim = [
            {"id": 1, "text": "إياك", "lemma": "إيا", "upos": "PRON", "head": 2, "deprel": "obj", "start_char": 0},
            {"id": 2, "text": "نعبد", "lemma": "عبد", "upos": "VERB", "head": 0, "deprel": "root", "start_char": 5},
        ]
        hits = lab_nahwu_syntax_profiler.detect_constructions(words_good_taqdim, enabled=("taqdim",))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["subtype"], "obj_before_verb")

    # ------------------------------------------------------------------
    # 2. lab_turats_network
    # ------------------------------------------------------------------
    def test_p0_network_noise_filtering_and_entity_resolution(self) -> None:
        for noisy in ("لنا", "لهم", "منه", "تريد", "فناجاني", "أبو إذا", "أبو لك", "الخطب قد طم فبادر إلى النجاة"):
            self.assertEqual(lab_turats_network.normalize_arabic_entity(noisy, "PERSON"), "", msg=f"Should reject {noisy}")

        self.assertEqual(lab_turats_network.normalize_arabic_entity("فأبو زيد", "PERSON"), "أبو زيد")
        self.assertEqual(lab_turats_network.normalize_arabic_entity("أبا زيدنا", "PERSON"), "أبو زيد")
        self.assertEqual(lab_turats_network.normalize_arabic_entity("أبي زيد", "PERSON"), "أبو زيد")

        merged = lab_turats_network.resolve_passage_entities(
            [("أبو زيد", "PERSON"), ("زيد", "PERSON"), ("الحارث بن همام", "PERSON")]
        )
        names = [n for n, _ in merged]
        self.assertIn("أبو زيد", names)
        self.assertIn("الحارث بن همام", names)
        self.assertNotIn("زيد", names)

    def test_p0_network_symmetric_cooccurrence_prevents_sink_pagerank(self) -> None:
        nodes_meta = {
            "الحارث بن همام": {"entity_type": "PERSON", "mentions": 50, "books": {"الحريري"}, "citations": []},
            "أبو زيد": {"entity_type": "PERSON", "mentions": 40, "books": {"الحريري"}, "citations": []},
            "عيسى بن هشام": {"entity_type": "PERSON", "mentions": 20, "books": {"الهمذاني"}, "citations": []},
            "أبو رزين": {"entity_type": "PERSON", "mentions": 2, "books": {"الحريري"}, "citations": []},
        }
        # Directed text-order cooccurrence where أبو رزين is always the last target (a sink in naive DiGraph)
        edge_weights = {
            ("الحارث بن همام", "أبو زيد"): {"weight": 30, "edge_kind": "cooccurrence", "verbs": set()},
            ("الحارث بن همام", "عيسى بن هشام"): {"weight": 10, "edge_kind": "cooccurrence", "verbs": set()},
            ("الحارث بن همام", "أبو رزين"): {"weight": 1, "edge_kind": "cooccurrence", "verbs": set()},
            ("أبو زيد", "أبو رزين"): {"weight": 1, "edge_kind": "cooccurrence", "verbs": set()},
        }
        rows, _, _ = lab_turats_network.build_network_metrics(nodes_meta, edge_weights)
        top2 = {rows[0]["canonical_name"], rows[1]["canonical_name"]}
        self.assertEqual(top2, {"الحارث بن همام", "أبو زيد"})
        self.assertNotEqual(rows[0]["canonical_name"], "أبو رزين")

    # ------------------------------------------------------------------
    # 3. lab_diachronic_lexicon
    # ------------------------------------------------------------------
    def test_p0_diachronic_bayan_regex_excludes_bunyan_and_matches_natabayyan(self) -> None:
        rx = lab_diachronic_lexicon.build_root_regex("بيان")
        self.assertIsNotNone(rx.match(lab_diachronic_lexicon.normalize_arabic_root_key("بَيَانٌ")))
        self.assertIsNotNone(rx.match(lab_diachronic_lexicon.normalize_arabic_root_key("نَتَبَيَّنُ")))
        self.assertIsNotNone(rx.match(lab_diachronic_lexicon.normalize_arabic_root_key("مُبِينٍ")))
        # CRITICAL: بُنْيانَ (root ب-ن-ي) MUST NOT match بيان (root ب-ي-ن)
        self.assertIsNone(rx.match(lab_diachronic_lexicon.normalize_arabic_root_key("بُنْيانَ")))

    def test_p0_diachronic_chronological_order_and_noise_transparency(self) -> None:
        # Hariri (516H) alphabetically precedes Hamadzani (398H) in Arabic ('الحريري' < 'الهمذاني')
        occs = [
            {
                "term": "بيان",
                "matched_token": "بيان",
                "group_key": "مقامات الحريري",
                "book_id": "28113",
                "book_title": "مقامات الحريري",
                "citation": "[مقامات الحريري، ص 5]",
                "century_h": 6,
                "death_ah": 516,
                "context_window": "هذا بيان واضح",
                "kwic_snippet": "هذا **بيان** واضح",
                "seq_index": 0,
            },
            {
                "term": "بيان",
                "matched_token": "البيان",
                "group_key": "مقامات الهمذاني",
                "book_id": "26585",
                "book_title": "مقامات الهمذاني",
                "citation": "[مقامات الهمذاني، ص 2]",
                "century_h": 4,
                "death_ah": 398,
                "context_window": "سحر البيان",
                "kwic_snippet": "سحر **البيان**",
                "seq_index": 1,
            },
        ]
        embs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        labels = np.array([0, 0], dtype=np.int32)
        coords = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)

        _, summary = lab_diachronic_lexicon.compute_term_drift_and_awwal_istimal(
            "بيان", occs, embs, labels, coords, group_by="book"
        )
        self.assertTrue(summary["chronological_order_verified"])
        self.assertEqual(summary["groups"][0]["group_key"], "مقامات الهمذاني")
        self.assertEqual(summary["groups"][1]["group_key"], "مقامات الحريري")
        self.assertEqual(summary["pairwise_drift"][0]["from_group"], "مقامات الهمذاني")
        self.assertEqual(summary["pairwise_drift"][0]["to_group"], "مقامات الحريري")
        self.assertTrue(summary["groups"][0]["low_sample_size"])
        self.assertIn("clustered_count", summary["groups"][0])
        self.assertIn("noise_count", summary["groups"][0])

    # ------------------------------------------------------------------
    # 4. lab_tashkil_pipeline
    # ------------------------------------------------------------------
    def test_p0_tashkil_preserves_newlines_base_letters_and_existing_words(self) -> None:
        original = "فإنْ قال:\nوانظروا إلى المقامة الأولى\nفليسَ مرَجْ"
        # Simulate camel_tashkeel mutating ة->ه, ى->ي, ا->أ, dropping \n, adding space before :
        noisy_model = "فَأَنَّ قَالَ : وَأُنْظُرُوا إِلَي المَقَامَه الأُولَي فَلَيِسَ مَرَجِ"

        merged, preserved_w, applied_w = lab_tashkil_pipeline.merge_preserve_existing_harakat(original, noisy_model)
        # 1. Newlines strictly preserved
        self.assertEqual(merged.count("\n"), original.count("\n"))
        # 2. Punctuation spacing strictly preserved (no 'قال :')
        self.assertIn("قَالَ:", merged)
        self.assertNotIn(" :", merged)
        # 3. Base letters NEVER mutated (ة stays ة, ى stays ى, وانظروا stays without hamza أ)
        self.assertEqual(
            lab_tashkil_pipeline.strip_harakat(merged),
            lab_tashkil_pipeline.strip_harakat(original),
        )
        # 4. Existing vocalized words (فإنْ, فليسَ, مرَجْ) preserved verbatim, unvocalized words diacritized!
        self.assertIn("فإنْ", merged)
        self.assertIn("فليسَ", merged)
        self.assertIn("مرَجْ", merged)
        self.assertGreaterEqual(preserved_w, 3)
        self.assertGreaterEqual(applied_w, 3)

    # ------------------------------------------------------------------
    # 5. lab_morphology_semantics
    # ------------------------------------------------------------------
    def test_p0_morphology_target_root_normalization(self) -> None:
        canon, cands = lab_morphology_semantics.normalize_target_root_variants("بيان")
        self.assertEqual(canon, "بين")
        self.assertIn("بين", cands)
        self.assertIn("ب.ي.ن", cands)

        canon2, cands2 = lab_morphology_semantics.normalize_target_root_variants("ب.ي.ن")
        self.assertEqual(canon2, "بين")
        self.assertIn("ب.ي.ن", cands2)


if __name__ == "__main__":
    unittest.main()
