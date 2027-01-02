"""Regression tests for critical methodology fixes in Meja E, Meja F, and Meja J."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "runner", REPO_ROOT / "recipes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lab_balaghah_rhetoric  # noqa: E402
import lab_diachronic_lexicon  # noqa: E402
import lab_qiraat_phonology  # noqa: E402


def _make_ctx(tmp: Path, recipe: str, params: dict):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        job_id=f"job_{recipe}_test",
        recipe=recipe,
        params=params,
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        tokens={},
        cache_hf_to_drive=False,
        drive_io=None,
        report_progress=lambda *_a, **_k: None,
        load_checkpoint=lambda: {},
        save_checkpoint=lambda _d: None,
    )


class TestMejaEMethodologyFixes(unittest.TestCase):
    def test_chronological_fallback_orders_books_by_death_ah_not_arabic_alphabet(self):
        # Alphabetical Arabic order would be: أسرار (471H) -> الإيضاح (739H) -> البيان (255H).
        # Chronological order MUST be: البيان والتبيين (255H) -> أسرار البلاغة (471H) -> الإيضاح في علوم البلاغة (739H).
        occs = [
            {
                "term": "بلاغة",
                "matched_token": "البلاغة",
                "group_key": "أسرار البلاغة",
                "book_id": "b_asrar",
                "book_title": "أسرار البلاغة",
                "citation": "[أسرار البلاغة، ص 10]",
                "century_h": None,
                "death_ah": None,
                "context_window": "هذا في البلاغة",
                "seq_index": 0,
            },
            {
                "term": "بلاغة",
                "matched_token": "بلاغة",
                "group_key": "الإيضاح في علوم البلاغة",
                "book_id": "b_idah",
                "book_title": "الإيضاح في علوم البلاغة",
                "citation": "[الإيضاح، ص 5]",
                "century_h": None,
                "death_ah": None,
                "context_window": "علم البلاغة",
                "seq_index": 1,
            },
            {
                "term": "بلاغة",
                "matched_token": "بلاغة",
                "group_key": "البيان والتبيين",
                "book_id": "b_bayan",
                "book_title": "البيان والتبيين",
                "citation": "[البيان والتبيين، ص 1]",
                "century_h": None,
                "death_ah": None,
                "context_window": "حد البلاغة",
                "seq_index": 2,
            },
        ]
        embs = np.eye(3, 4, dtype=np.float32)
        labels = np.array([0, 0, 0], dtype=np.int32)
        coords = np.zeros((3, 2), dtype=np.float32)
        _, summary = lab_diachronic_lexicon.compute_term_drift_and_awwal_istimal(
            "بلاغة", occs, embs, labels, coords, group_by="book"
        )
        self.assertTrue(summary["chronological_order_verified"])
        self.assertEqual(
            [g["group_key"] for g in summary["groups"]],
            ["البيان والتبيين", "أسرار البلاغة", "الإيضاح في علوم البلاغة"],
        )
        self.assertEqual([g["death_ah"] for g in summary["groups"]], [255, 471, 739])
        self.assertTrue(all(p["comparison_type"] == "diachronic" for p in summary["pairwise_drift"]))

    def test_unknown_dates_marked_unordered_and_low_sample_metrics_null(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx = _make_ctx(
                tmp,
                "lab_diachronic_lexicon",
                {
                    "target_terms": ["بلاغة"],
                    "group_by": "book",
                    "min_cluster_size": 2,
                },
            )
            corpus = [
                {"book_id": "u1", "book_title": "كتاب مجهول أول", "page": 1, "text": "البلاغة في القول."},
                {"book_id": "u2", "book_title": "كتاب مجهول ثان", "page": 1, "text": "البلاغة في البيان."},
            ]
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in corpus) + "\n",
                encoding="utf-8",
            )

            def fake_extract(occurrences, _m, _d):
                return np.ones((len(occurrences), 8), dtype=np.float32)

            lab_diachronic_lexicon.run(ctx, extract_fn=fake_extract)
            metrics = json.loads((ctx.output_dir / "drift_metrics.json").read_text(encoding="utf-8"))
            tm = metrics["terms"][0]
            self.assertFalse(tm["chronological_order_verified"])
            self.assertEqual(tm["valid_pairs"], 0)
            self.assertIsNone(tm["max_jsd"])
            self.assertIsNone(tm["mean_jsd"])
            self.assertIsNone(tm["max_cosine_drift"])
            self.assertEqual(tm["pairwise_drift"][0]["comparison_type"], "unordered_comparison")
            self.assertTrue(tm["pairwise_drift"][0]["unordered_comparison"])
            self.assertIn("<->", tm["pairwise_drift"][0]["direction"])

    def test_nisbah_adjective_excluded_and_marifah_nakirah_and_surface_norm(self):
        class _FakeDisambig:
            def disambiguate(self, tokens):
                out = []
                for t in tokens:
                    if t == "البلاغي":
                        a = {"lex": "بَلاغِيّ", "pos": "adj", "root": "ب.ل.غ"}
                    elif t in ("البلاغة", "بلاغة", "بلاغته"):
                        a = {"lex": "بَلاغَة", "pos": "noun", "root": "ب.ل.غ"}
                    else:
                        a = {"lex": t, "pos": "noun", "root": ""}
                    out.append(SimpleNamespace(analyses=[SimpleNamespace(analysis=a)]))
                return out

        class _FakeAnalyzer:
            def analyze(self, word):
                if word == "بلاغة":
                    return [{"lex": "بَلاغَة", "pos": "noun", "root": "ب.ل.غ"}]
                return []

        passages = [
            {
                "book_id": "23018",
                "book_title": "الكتاب",
                "page": 1,
                "text": "هذا المبحث البلاغي يدرس البلاغة وبلاغته في الكلام وبلاغةً عالية.",
            }
        ]
        # With CAMeL Tools
        occ_camel = lab_diachronic_lexicon.find_term_occurrences(
            passages,
            ["بلاغة"],
            morph_disambiguator=_FakeDisambig(),
            morph_analyzer=_FakeAnalyzer(),
            normalize_target_surface=True,
        )
        matched_tokens = [o["matched_token"] for o in occ_camel["بلاغة"]]
        self.assertNotIn("البلاغي", matched_tokens)
        self.assertIn("البلاغة", matched_tokens)
        # Bug #9: context_window keeps the ORIGINAL quoted text; normalization only applies to embedding window
        al_occ = next(o for o in occ_camel["بلاغة"] if o["matched_token"] == "البلاغة")
        s, e = al_occ["char_start_in_window"], al_occ["char_end_in_window"]
        self.assertEqual(al_occ["context_window"][s:e], "البلاغة")
        es, ee = al_occ["embedding_char_start_in_window"], al_occ["embedding_char_end_in_window"]
        self.assertEqual(al_occ["embedding_context_window"][es:ee], "بلاغة")

        # Without CAMeL Tools (CPU fallback)
        occ_cpu = lab_diachronic_lexicon.find_term_occurrences(
            passages,
            ["بلاغة"],
            morph_disambiguator=None,
            morph_analyzer=None,
        )
        cpu_tokens = [o["matched_token"] for o in occ_cpu["بلاغة"]]
        self.assertNotIn("البلاغي", cpu_tokens)
        self.assertIn("البلاغة", cpu_tokens)
        self.assertIn("وبلاغته", cpu_tokens)

        # Verify ma'rifah / nakirah cluster metrics
        embs = np.ones((len(occ_camel["بلاغة"]), 4), dtype=np.float32)
        labels = np.zeros((len(occ_camel["بلاغة"]),), dtype=np.int32)
        coords = np.zeros((len(occ_camel["بلاغة"]), 2), dtype=np.float32)
        _, summary = lab_diachronic_lexicon.compute_term_drift_and_awwal_istimal(
            "بلاغة", occ_camel["بلاغة"], embs, labels, coords
        )
        cm = summary["cluster_morphology"][0]
        self.assertEqual(cm["marifah_count"] + cm["nakirah_count"], cm["cluster_size"])
        self.assertGreaterEqual(cm["marifah_count"], 1)


class TestMejaFMethodologyFixes(unittest.TestCase):
    def test_jinas_tamm_rejects_identical_and_partial_harakat_takrar(self):
        text = (
            "فإن المستعَار غير والمُستعارِ، وما يُمْنَع لا يُمنَع، "
            "وَجَعَلْنَا الليل وَجَعَلْنا النهار، ودخل الدار والدار."
        )
        res = lab_balaghah_rhetoric.detect_jinas(text)
        self.assertEqual(res["jinas_tamm_count"], 0)
        self.assertGreaterEqual(res["lexical_repetition_count"], 3)

    def test_jinas_naqis_and_qalb_reject_stopwords_isytiqaq_and_overstemming(self):
        text = (
            "ولكن لم يكن الأمر كذلك، وإما هذا وإلا ذاك، أما مما قيل. "
            "فقد تجد ما يجد صاحبك، وتسمع ما سمعت من الأصول والأصل. "
            "ولم يذكر أنف الإنسان ولا نفسك بين الناس."
        )
        res = lab_balaghah_rhetoric.detect_jinas(text)
        self.assertEqual(res["jinas_naqis_count"], 0)

    def test_saj_rejects_identical_proclitic_pronominal_rhymes_and_quote_commas(self):
        # Identical normalized word (الماء / والماء)
        r1 = lab_balaghah_rhetoric.detect_saj("نزل الماء، وجرى والماء.")
        self.assertEqual(r1["rhymed_clauses"], 0)

        # Pure pronominal/ta-marbutah suffix rhymes (امرهما/فيهما, صاحبتها/اختها, مدرسته/رسالته)
        r2 = lab_balaghah_rhetoric.detect_saj("انظر في أمرهما، وما ورد فيهما. وجاءت صاحبتها، مع أختها. وذهب إلى مدرسته، وكتب رسالته.")
        self.assertEqual(r2["rhymed_clauses"], 0)

        # Quote-intro commas (تقول، / يقال،) must not create false Saj' chains
        r3 = lab_balaghah_rhetoric.detect_saj("العرب تقول، والحكماء يقال، إن الصدق منجاة.")
        self.assertEqual(r3["rhymed_clauses"], 0)

    def test_tibaq_rejects_synonyms_names_taala_wujud_and_footnotes(self):
        text = (
            "تظهر القوة والشدة في الميدان. "
            "وقال السلمي إنه أبغض القوم. "
            "وقوله تعالى في الأرض عظيم. "
            "وهذا وجود يمنع من العدم.\n"
            "راجع ٨٠/ ١ سيبويه: الخير والشر."
        )
        res = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah(text)
        self.assertEqual(res["tibaq_count"], 0)
        self.assertEqual(res["muqabalah_count"], 0)

    def test_centered_context_always_contains_detected_phrases(self):
        prefix = "هذه مقدمة طويلة جداً في بداية النص لا علاقة لها بالشاهد البلاغي وتزيد على ثلاثمائة حرف " * 5
        long_text = (
            prefix
            + "ثم قال الشاعر: بيض الصفائح لا سود الصحائف، والعلم نور والجهل ظلام، "
            + "وأبدع الأكوان باقتدار، وقدر الأرزاق في الليل والنهار."
        )
        j_res = lab_balaghah_rhetoric.detect_jinas(long_text)
        self.assertGreaterEqual(j_res["jinas_naqis_count"], 1)
        for ex in j_res["naqis_examples"]:
            self.assertIn(ex["word_a"], ex["context"])
            self.assertIn(ex["word_b"], ex["context"])

        t_res = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah(long_text)
        self.assertGreaterEqual(t_res["tibaq_count"], 1)
        for ex in t_res["tibaq_examples"]:
            self.assertIn(ex["word_a"], ex["context"])
            self.assertIn(ex["word_b"], ex["context"])

        s_res = lab_balaghah_rhetoric.detect_saj(long_text)
        self.assertGreaterEqual(len(s_res["chains"]), 1)
        for ch in s_res["chains"]:
            for ew in ch["end_words"]:
                self.assertIn(ew, ch["context"])


class TestMejaJMethodologyFixes(unittest.TestCase):
    def test_strict_word_boundary_blocks_fiman_yamaniyyah_and_bakr_nahwu(self):
        passages = [
            {
                "page_id": "fp_1",
                "book_title": "المحتسب",
                "page": 10,
                "text": "قرأ أبو عمرو فيمن استهزئ بهم بالهمز. وقال الشاعر بسيف يمانية. وهذا بكر ومررت ببكر.",
            }
        ]
        res = lab_qiraat_phonology.extract_lahajat_from_passages(passages)
        self.assertEqual(res["extractions_count"], 0)
        self.assertEqual(res["tribe_totals"].get("يمن", 0), 0)
        self.assertEqual(res["tribe_totals"].get("بكر", 0), 0)
        self.assertGreaterEqual(res["qurra_totals"].get("أبو عمرو", 0), 1)
        self.assertGreaterEqual(res["qurra_phenomena"]["أبو عمرو"].get("hamz_tahqiq_tashil", 0), 1)

    def test_muhtasab_phonological_phenomena_qurra_and_aggregate_counts(self):
        passages = [
            {
                "page_id": "muh_1",
                "book_title": "المحتسب",
                "page": 55,
                "text": "قرأ أبو عمرو والحسن البصري وزيد بن علي بسكون الهمزة، وقيس تقول: اشترءوا الضلالة بالهمز.",
            },
            {
                "page_id": "muh_2",
                "book_title": "المحتسب",
                "page": 72,
                "text": "حكى ابن مجاهد في لغة تميم وأسد الإدغام وتشديد الحرف، يشددون ويدغمون.",
            },
            {
                "page_id": "muh_3",
                "book_title": "المحتسب",
                "page": 90,
                "text": "وفي لغة هذيل إتباع الكسرة والضمة، وفي لغة أهل الحجاز التخفيف والإسكان.",
            },
        ]
        res = lab_qiraat_phonology.extract_lahajat_from_passages(passages)
        self.assertEqual(res["unique_extractions"], 4)
        self.assertEqual(res["total_tribe_mentions"], 5)  # قيس + (تميم, أسد) + هذيل + حجاز
        self.assertNotEqual(res["unique_extractions"], res["total_tribe_mentions"])

        # general_lughah ratio < 50% (in fact 0% here)
        total_p = sum(res["phenomena_totals"].values())
        gen_p = res["phenomena_totals"].get("general_lughah", 0)
        self.assertLess(gen_p / max(1, total_p), 0.5)

        self.assertGreater(res["phenomena_totals"].get("hamz_tahqiq_tashil", 0), 0)
        self.assertGreater(res["phenomena_totals"].get("idgham", 0), 0)
        self.assertGreater(res["phenomena_totals"].get("itba_harakat", 0), 0)
        self.assertGreater(res["phenomena_totals"].get("iskan_takhfif", 0), 0)

        for q in ("أبو عمرو", "الحسن البصري", "زيد بن علي", "ابن مجاهد"):
            self.assertGreater(res["qurra_totals"].get(q, 0), 0)
        self.assertIn("أبو عمرو", res["extractions"][0]["qurra"])
        self.assertIn("ابن مجاهد", res["extractions"][1]["qurra"])


if __name__ == "__main__":
    unittest.main()
