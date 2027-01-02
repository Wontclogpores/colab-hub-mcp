"""Golden Regression Test Suite for Zone 3 Turats NLP Quality Audit (v1.7.1).

Covers all 10 deterministic, CPU-safe, zero-model-download regression tests specified
in the Zone 3 Forensic Audit (BUG-00 through BUG-11):
  1. test_corpus_loader_precedence_and_blacklist
  2. test_composite_page_id_prevents_cross_book_collision
  3. test_vllm_profile_awq_uses_half_dtype_and_low_vram_guard
  4. test_vllm_token_budget_truncation_and_invalid_schema_filter
  5. test_balaghah_jinas_tibaq_saj_precision_and_majaz_mursal_col
  6. test_turats_network_no_subword_or_broken_idhafah
  7. test_text_alignment_verbatim_recompute
  8. test_nahwu_an_masdariyyah_not_syart
  9. test_diachronic_kwic_and_adaptive_clustering
 10. test_arudh_rejects_prose_and_strips_shamela_tags
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_DIR = REPO_ROOT / "runner"
WORKERS_DIR = RUNNER_DIR / "workers"
RECIPES_DIR = REPO_ROOT / "recipes"
for _p in (RUNNER_DIR, WORKERS_DIR, RECIPES_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import corpus_loader
import corpus_utils
import lab_arudh_stylometry
import lab_balaghah_rhetoric
import lab_diachronic_lexicon
import lab_morphology_semantics
import lab_nahwu_syntax_profiler
import lab_tashkil_pipeline
import lab_text_alignment
import lab_turats_network
import lab_vllm_linguistic_miner
import reporting
import vllm_batch_worker


class TestTuratsQualityRegressions(unittest.TestCase):
    def test_corpus_loader_precedence_and_blacklist(self):
        """1. Mixed folder with corpus.jsonl + book_*.md + SUMMARY_FOR_GEMINI.md + partial_6743.jsonl."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 4 distinct books in corpus.jsonl (Tier 2; if pyarrow available also test Tier 1 parquet)
            books = [
                ("10518", "طوق الحمامة لابن حزم", "الحب أوله هزل وآخره جد ودقت معانيه لجلالتها عن أن توصف"),
                ("1589", "رسالة الغفران", "فلا يلبث أن ينزل على تلك الروضة الفسيحة بين أشجار الجنة"),
                ("6743", "مصارع العشاق", "أخبرنا عبد الله بن أحمد ببغداد عن قصة أحمد بن كليب في الحب"),
                ("9986", "يتيمة الدهر", "هذا كتاب يتيمة الدهر في محاسن أهل العصر من الشعراء والبلغاء"),
            ]
            jsonl_lines = []
            for bid, btitle, txt in books:
                jsonl_lines.append(
                    json.dumps(
                        {"book_id": bid, "book_title": btitle, "volume": 1, "page": 1, "page_id": "1", "text": txt},
                        ensure_ascii=False,
                    )
                )
            (root / "corpus.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

            # Parallel book_*.md, blacklisted SUMMARY_FOR_GEMINI.md, and partial_6743.jsonl
            (root / "SUMMARY_FOR_GEMINI.md").write_text(
                "# Summary\nThis English summary must never be ingested into Arabic NLP pipelines.\n",
                encoding="utf-8",
            )
            (root / "book_10518.md").write_text("# Book 10518\nطوق الحمامة نص مكرر\n", encoding="utf-8")
            (root / "partial_6743.jsonl").write_text(
                json.dumps({"book_id": "6743", "page_id": "1", "text": "مكرر من ملف جزئي"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            # Also write corpus.parquet if pyarrow is available to test Tier 1 > Tier 2 > Tier 3
            try:
                import pyarrow as pa  # type: ignore[import-not-found]
                import pyarrow.parquet as pq  # type: ignore[import-not-found]

                rows = [
                    {"book_id": bid, "book_title": btitle, "volume": 1, "page": 1, "page_id": "1", "text": txt}
                    for bid, btitle, txt in books
                ]
                pq.write_table(pa.Table.from_pylist(rows), str(root / "corpus.parquet"))
            except Exception:
                pass

            recs = corpus_loader.load_corpus_records(root)
            self.assertEqual(len(recs), 4)
            self.assertEqual(len({r["book_title"] for r in recs}), 4)
            self.assertFalse(any("SUMMARY_FOR_GEMINI" in r["source_file"] for r in recs))
            self.assertFalse(any("partial_" in r["source_file"] for r in recs))
            self.assertFalse(any("English summary" in r["text"] for r in recs))

    def test_composite_page_id_prevents_cross_book_collision(self):
        """2. Two books sharing raw page_id='1' & '2' get globally unique composite page_ids."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lines = [
                {"book_id": "10518", "book_title": "طوق الحمامة", "page_id": "1", "page": 1, "text": "العلم نور والجهل ظلام في الدنيا والآخرة."},
                {"book_id": "10518", "book_title": "طوق الحمامة", "page_id": "2", "page": 2, "text": "الصدق حق والكذب باطل بين الناس."},
                {"book_id": "1589", "book_title": "رسالة الغفران", "page_id": "1", "page": 1, "text": "السماء عالية والأرض منخفضة في الفضاء."},
                {"book_id": "1589", "book_title": "رسالة الغفران", "page_id": "2", "page": 2, "text": "الغنى والفقر يتداولان بين العباد."},
            ]
            (root / "corpus.jsonl").write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in lines) + "\n",
                encoding="utf-8",
            )
            pages = lab_balaghah_rhetoric.load_balaghah_pages(root)
            pids = [p["page_id"] for p in pages]
            self.assertEqual(len(pids), 4)
            self.assertEqual(len(set(pids)), 4)
            self.assertIn("10518::1", pids)
            self.assertIn("1589::1", pids)

            # Verify vllm_batch_worker checkpoint resume does NOT skip book 1589::1 when 10518::1 is done
            ckpt_jsonl = root / "extractions.jsonl"
            ckpt_jsonl.write_text(
                json.dumps({"page_id": "10518::1", "parsed": {"items": []}}) + "\n"
                + json.dumps({"page_id": "10518::2", "parsed": {"items": []}}) + "\n",
                encoding="utf-8",
            )
            completed = vllm_batch_worker.load_completed_page_ids(ckpt_jsonl)
            pending = [p for p in pages if p["page_id"] not in completed]
            self.assertEqual([p["page_id"] for p in pending], ["1589::1", "1589::2"])

    def test_vllm_profile_awq_uses_half_dtype_and_low_vram_guard(self):
        """3. L4/A100 AWQ uses dtype='half'; T4 and low_vram use quantization='awq' (not awq_marlin)."""
        for vram in (24.0, 40.0, 80.0):
            prof = vllm_batch_worker.select_vllm_model_profile(vram_gb=vram)
            self.assertEqual(prof["dtype"], "half")
            self.assertEqual(prof["quantization"], "awq_marlin")

        t4 = vllm_batch_worker.select_vllm_model_profile(vram_gb=15.0)
        self.assertEqual(t4["quantization"], "awq")
        self.assertEqual(t4["dtype"], "half")

        low = vllm_batch_worker.select_vllm_model_profile(vram_gb=8.0)
        self.assertEqual(low["tier"], "low_vram")
        self.assertEqual(low["quantization"], "awq")
        self.assertEqual(low["dtype"], "half")

    def test_vllm_token_budget_truncation_and_invalid_schema_filter(self):
        """4. 6000-char Arabic page truncated safely below max_model_len - max_tokens; invalid schema filtered."""
        long_ar = ("العلم نور يضيء القلوب ويهذب النفوس في كل عصر ومصر. " * 140).strip()
        self.assertGreaterEqual(len(long_ar), 6000)

        # Fake tokenizer approximating Qwen2.5 Arabic ~1.5 chars/token
        class _FakeTok:
            def encode(self, s: str):
                return list(range(max(1, int(len(s) / 1.5))))

        tok = _FakeTok()
        max_model_len = 4096
        max_tokens = 1024
        prompt, fitted, was_trunc = vllm_batch_worker.truncate_text_for_prompt_budget(
            system_prompt="أنت خبير لغوي.",
            user_prompt_template="{text}",
            page={"page_id": "10518::1", "text": long_ar},
            max_model_len=max_model_len,
            max_tokens=max_tokens,
            tokenizer=tok,
        )
        self.assertTrue(was_trunc)
        self.assertLessEqual(len(tok.encode(prompt)), max_model_len - max_tokens)
        self.assertLess(len(fitted), len(long_ar))

        # Invalid schema records must NOT leak into aggregate_extractions rows or category_distribution
        with tempfile.TemporaryDirectory() as td:
            out_jsonl = Path(td) / "extractions.jsonl"
            records = [
                {
                    "page_id": "10518::v1p1",
                    "book_title": "الكتاب",
                    "parsed": {
                        "has_ilal": True,
                        "items": [
                            {
                                "rule_topic": "رفع الفاعل",
                                "illah_type": "qiyas",
                                "illah_text": "رُفع الفاعل للتمييز بينه وبين المفعول به",
                                "example_quote": "ضرب زيد عمرا",
                                "confidence": 0.95,
                            }
                        ],
                    },
                    "schema_error": None,
                },
                {
                    "page_id": "10518::2",
                    "book_title": "الكتاب",
                    "parsed": {"items": [{"illah_type": "ILLEGAL_ENUM_VALUE", "excerpt": "bad"}]},
                    "schema_error": "schema_validation_error: invalid enum",
                },
            ]
            out_jsonl.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            task_spec = lab_vllm_linguistic_miner.resolve_task_spec("ilal_nahwiyyah")
            rows, stats = lab_vllm_linguistic_miner.aggregate_extractions(
                out_jsonl,
                task_spec=task_spec,
                profile={"model_id": "test", "tier": "l4_24gb", "vram_gb": 24.0},
            )
            self.assertEqual(len(rows), 1)
            self.assertNotIn("ILLEGAL_ENUM_VALUE", stats["category_distribution"])
            self.assertEqual(stats["invalid_json_pages"], 1)

    def test_balaghah_jinas_tibaq_saj_precision_and_majaz_mursal_col(self):
        """5. Precision fixes for Jinas, Tibaq/Salb, Saj' poetry filter, and majaz_mursal_count schema."""
        # Plain identical repetition must NOT be counted as jinas_tamm
        jinas_rep = lab_balaghah_rhetoric.detect_jinas("جاء أحمد إلى السوق ثم عاد أحمد إلى البيت.")
        self.assertEqual(jinas_rep["jinas_tamm_count"], 0)
        self.assertGreaterEqual(jinas_rep["lexical_repetition_count"], 1)

        # Mudhara'ah conjugation pair (يقول / تقول) must NOT be counted as jinas_naqis
        jinas_conj = lab_balaghah_rhetoric.detect_jinas("يقول الحق دائما كما تقول الحكمة.")
        self.assertEqual(jinas_conj["jinas_naqis_count"], 0)

        # Ambiguous `بعد` and mawshulah `ما` ("قال ما قال") must NOT trigger tibaq/tibaq_salb
        tibaq_fp = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah("كان قريباً، وبعد ذلك قال ما قال.")
        self.assertEqual(tibaq_fp["tibaq_count"], 0)

        # Poetry lines with `...` must be filtered out of prose Saj'
        saj_poetry = lab_balaghah_rhetoric.detect_saj(
            "ألا هبي بصحنك فاصبحينا ... ولا تبقي خمور الأندرينا\n"
            "مشعشعة كأن الحص فيها ... إذا ما الماء خالطها سخينا"
        )
        self.assertEqual(saj_poetry["rhymed_clauses"], 0)

        # Verify rhetoric_profile.parquet fallback schema includes majaz_mursal_count
        with tempfile.TemporaryDirectory() as td:
            p_path = Path(td) / "rhetoric_profile.parquet"
            ok = lab_balaghah_rhetoric._write_rhetoric_parquet([], p_path)
            if ok:
                try:
                    import pyarrow.parquet as pq  # type: ignore[import-not-found]

                    cols = pq.read_table(str(p_path)).column_names
                    self.assertIn("majaz_mursal_count", cols)
                except ImportError:
                    pass

    def test_turats_network_no_subword_or_broken_idhafah(self):
        """6. Subword snapping, atomic theophoric merger, conditional LOC proclitic stripping & nasab blocklist."""
        text = "أخبرنا عبد الله بن أحمد ببغداد وقرطبة عن أبي القاسم"
        # Simulate fragmented WordPiece NER outputs with character offsets
        i_abd_allah = text.index("الله بن أحمد")
        i_bb = text.index("ببغداد")
        i_qurt = text.index("وقرطبة")
        raw_ner = [
            {"text": "الله بن أحمد", "type": "PERSON", "start": i_abd_allah, "end": i_abd_allah + len("الله بن أحمد")},
            {"text": "بب", "type": "LOC", "start": i_bb, "end": i_bb + 2},
            {"text": "غداد", "type": "LOC", "start": i_bb + 2, "end": i_bb + len("ببغداد")},
            {"text": "وقر", "type": "LOC", "start": i_qurt, "end": i_qurt + 3},
            {"text": "طبة", "type": "LOC", "start": i_qurt + 3, "end": i_qurt + len("وقرطبة")},
            {"text": "أبو", "type": "PERSON"},
            {"text": "أخبرنا بن", "type": "PERSON"},
        ]
        snapped = lab_turats_network.snap_ner_spans_to_word_boundaries(text, raw_ner)
        combined = snapped + lab_turats_network.extract_rule_based_entities(text, include_locations=True)
        normalized = {
            lab_turats_network.normalize_arabic_entity(e["text"], e["type"], corpus_loc_counts=Counter())
            for e in combined
        }
        normalized.discard("")

        self.assertIn("عبد الله بن أحمد", normalized)
        self.assertIn("بغداد", normalized)
        self.assertIn("قرطبة", normalized)
        for bad in ("بب", "غداد", "بقر", "طبة", "الله بن أحمد", "أبو", "أخبرنا بن"):
            self.assertNotIn(bad, normalized)
        # Standalone بغداد must NEVER be stripped to غداد
        self.assertEqual(lab_turats_network.normalize_arabic_entity("بغداد", "LOC"), "بغداد")

    def test_text_alignment_verbatim_recompute(self):
        """7. Shifted 40-word verbatim quote with hamza variant ألبتة vs البتة scores high containment & 'both'."""
        prefix_40 = " ".join(f"مقدمة{i}" for i in range(40))
        core_a = (
            "قال أحمد بن كليب في خبره المشهور عن المحبة والوفاء ألبتة لا ينقطع الود بين الصادقين "
            "مهما طالت الأيام وتباعدت الديار وتقلبت الأحوال في الزمان"
        )
        core_b = (
            "قال أحمد بن كليب في خبره المشهور عن المحبة والوفاء البتة لا ينقطع الود بين الصادقين "
            "مهما طالت الأيام وتباعدت الديار وتقلبت الأحوال في الزمان"
        )
        text_a = prefix_40 + " " + core_a
        text_b = core_b + " " + " ".join(f"خاتمة{i}" for i in range(15))

        jac, cont = lab_text_alignment.compute_best_lexical_overlap(text_a, text_b)
        self.assertGreaterEqual(cont, 0.60)
        self.assertGreater(jac, 0.35)

        # Verify classification becomes 'both' when combined with high semantic sim
        passages = [
            {"book_id": "10518", "book_title": "طوق الحمامة", "citation": "[ص 234]", "text": text_a},
            {"book_id": "6743", "book_title": "مصارع العشاق", "citation": "[ص 299]", "text": text_b},
        ]
        lex_hits = lab_text_alignment.detect_lexical_alignments_lsh(passages, min_jaccard=0.35, cross_book_only=True)
        self.assertIn((0, 1), lex_hits)

    def test_nahwu_an_masdariyyah_not_syart(self):
        """8. أَنْ masdariyyah is NOT syart; إِنْ conditional IS syart; 'وقد قال الرجل' is filiyyah."""
        # "فلا يلبث أن ينزل على تلك الروضة" -> أن is mark of ccomp, NOT syart
        words_masdariyyah = [
            {"id": 1, "text": "فلا", "lemma": "لا", "upos": "PART", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "يلبث", "lemma": "لبث", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 3, "text": "أن", "lemma": "أن", "upos": "SCONJ", "head": 4, "deprel": "mark"},
            {"id": 4, "text": "ينزل", "lemma": "نزل", "upos": "VERB", "head": 2, "deprel": "ccomp"},
            {"id": 5, "text": "على", "lemma": "على", "upos": "ADP", "head": 7, "deprel": "case"},
            {"id": 6, "text": "تلك", "lemma": "تلك", "upos": "DET", "head": 7, "deprel": "det"},
            {"id": 7, "text": "الروضة", "lemma": "روضة", "upos": "NOUN", "head": 4, "deprel": "obl"},
        ]
        hits_mas = lab_nahwu_syntax_profiler.detect_constructions(words_masdariyyah, enabled=("syart",))
        self.assertEqual(hits_mas, [])

        # "إن تجتهد تنجح" -> إِنْ mark of advcl IS syart
        words_syart = [
            {"id": 1, "text": "إن", "lemma": "إن", "upos": "SCONJ", "head": 2, "deprel": "mark"},
            {"id": 2, "text": "تجتهد", "lemma": "اجتهد", "upos": "VERB", "head": 3, "deprel": "advcl"},
            {"id": 3, "text": "تنجح", "lemma": "نجح", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        hits_syart = lab_nahwu_syntax_profiler.detect_constructions(words_syart, enabled=("syart",))
        self.assertEqual(len(hits_syart), 1)
        self.assertEqual(hits_syart[0]["type"], "syart")

        # "وقد قال الرجل" -> opening particles skipped -> filiyyah
        words_waqad = [
            {"id": 1, "text": "و", "lemma": "و", "upos": "CCONJ", "head": 3, "deprel": "cc"},
            {"id": 2, "text": "قد", "lemma": "قد", "upos": "PART", "head": 3, "deprel": "advmod"},
            {"id": 3, "text": "قال", "lemma": "قال", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 4, "text": "الرجل", "lemma": "رجل", "upos": "NOUN", "head": 3, "deprel": "nsubj"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.classify_jumlah_type(words_waqad), "filiyyah")

    def test_diachronic_kwic_and_adaptive_clustering(self):
        """9. Awwal Isti'mal snippet contains target word + real page; 300 samples don't explode into 100 clusters."""
        long_prefix = "هذا تمهيد طويل جداً في بداية الصفحة يصف أحوال الناس والأيام " * 8
        passages = [
            {
                "book_id": "10518",
                "book_title": "طوق الحمامة",
                "citation": "[طوق الحمامة، ص 42]",
                "century_h": 5,
                "death_ah": 456,
                "region": "andalus",
                "text": long_prefix + " ثم ذكر العشق وأحوال العاشقين في قرطبة.",
            }
        ]
        occ_map = lab_diachronic_lexicon.find_term_occurrences(passages, ["عشق"], group_by="book")
        occs = occ_map["عشق"]
        self.assertGreaterEqual(len(occs), 1)
        embs = np.ones((len(occs), 8), dtype=np.float32)
        labels = np.zeros((len(occs),), dtype=np.int32)
        coords = np.zeros((len(occs), 2), dtype=np.float32)
        _, summary = lab_diachronic_lexicon.compute_term_drift_and_awwal_istimal(
            "عشق", occs, embs, labels, coords, group_by="book"
        )
        first = summary["awwal_istimal"][0]
        self.assertIn("ص 42", first["first_citation"])
        self.assertIn("**العشق**", first["first_context"])

        # 300 synthetic samples across 3 tight semantic clusters must NOT explode into 100 clusters
        rng = np.random.default_rng(42)
        c1 = rng.normal(loc=np.array([1, 0, 0, 0, 0, 0, 0, 0]), scale=0.05, size=(100, 8))
        c2 = rng.normal(loc=np.array([0, 1, 0, 0, 0, 0, 0, 0]), scale=0.05, size=(100, 8))
        c3 = rng.normal(loc=np.array([0, 0, 1, 0, 0, 0, 0, 0]), scale=0.05, size=(100, 8))
        big_embs = np.vstack([c1, c2, c3]).astype(np.float32)
        _, big_labels, meta = lab_diachronic_lexicon.reduce_and_cluster_senses(
            big_embs, min_cluster_size=5, use_umap=False, use_hdbscan=True
        )
        n_clusters = len({int(x) for x in big_labels if int(x) >= 0})
        self.assertGreaterEqual(meta["min_cluster_size"], 12)
        self.assertLessEqual(n_clusters, 10)

    def test_arudh_rejects_prose_and_strips_shamela_tags(self):
        """10. Rejects chapter headers & OCR pipe noise in mixed_prose; strips Shamela meter tags for rawi."""
        prose_lines = [
            "- ٧ - باب من أحب صفة لم يرها قط في عمره",
            "|0007 ا ا د لا",
        ]
        sanitized = [
            s for ln in prose_lines
            if (s := lab_arudh_stylometry.sanitize_line(ln, preserve_hemistich_sep=True)) is not None
        ]
        candidates = lab_arudh_stylometry.extract_candidate_verses(sanitized)
        self.assertEqual(candidates, [])

        self.assertEqual(lab_arudh_stylometry._extract_rawi("قاهر) // من الطويل //"), "ر")
        # Also verify CAMeL root placeholder normalization (BUG-06)
        self.assertEqual(lab_morphology_semantics.normalize_camel_root("ق#ل"), "قول")
        self.assertEqual(lab_morphology_semantics.normalize_camel_root("#صل"), "أصل")


class TestWave2AuditBug9To15Regressions(unittest.TestCase):
    """Wave 2 Audit regression tests covering Bug #9 through Bug #15."""

    # ------------------------------------------------------------------
    # Bug #11: Mixed Arabic-Latin BiDi, fpdf2/uharfbuzz deps, PDF layout
    # ------------------------------------------------------------------
    def test_bug11_mixed_bidi_preserves_latin_and_brackets(self):
        fake_reshaper = SimpleNamespace(reshape=lambda s: s)

        def fake_get_display(s, base_dir=None):
            return s[::-1]

        fake_bidi = SimpleNamespace(get_display=fake_get_display)
        fake_bidi_alg = SimpleNamespace(get_display=fake_get_display)
        with mock.patch.dict(
            sys.modules,
            {
                "arabic_reshaper": fake_reshaper,
                "bidi": fake_bidi,
                "bidi.algorithm": fake_bidi_alg,
            },
        ):
            out1 = reporting.shape_arabic_text("Term لفظ: 64 occ")
            self.assertTrue(out1.startswith("Term "))
            self.assertTrue(out1.endswith(": 64 occ"))
            self.assertIn("ظفل", out1)

            out2 = reporting.shape_arabic_text(
                "- شعر [Sense 0, n=28] Awwal Isti'mal: هذا قول العرب في الشعر والنثر والأدب والبلاغة"
            )
            self.assertIn("[Sense 0, n=28] Awwal Isti'mal:", out2)
            self.assertNotIn("28=n", out2)
            self.assertNotIn("mal'Isti", out2)

            out3 = reporting.shape_arabic_text("- [hal/hal_clause] قال زيد راكبا")
            self.assertTrue(out3.startswith("- [hal/hal_clause] "))

            # Pure Arabic still reverses as RTL
            out_pure = reporting.shape_arabic_text("كتاب البلاغة")
            self.assertEqual(out_pure, "كتاب البلاغة"[::-1])

    def test_bug11_humanized_image_caption_and_fpdf2_constraints(self):
        cap = reporting._humanize_image_caption(
            Path("preview_chart.png"),
            report_title="Meja E — Diachronic Lexicon",
            fig_index=1,
        )
        self.assertNotIn("preview_chart.png", cap)
        self.assertIn("Figure 1:", cap)
        self.assertIn("Visual Summary", cap)

        cap2 = reporting._humanize_image_caption(Path("syntax_profile_chart.png"), fig_index=2)
        self.assertEqual(cap2, "Figure 2: Syntax Profile Chart")

        # Verify fpdf2 & uharfbuzz are pinned in lab constraints
        for cname in (
            "lab_morphology_semantics.txt",
            "lab_text_alignment.txt",
            "lab_qiraat_phonology.txt",
            "lab_acoustic_phonetics.txt",
        ):
            txt = (RECIPES_DIR / "constraints" / cname).read_text(encoding="utf-8")
            self.assertIn("fpdf2", txt, msg=f"Missing fpdf2 in {cname}")
            self.assertIn("uharfbuzz", txt, msg=f"Missing uharfbuzz in {cname}")

    # ------------------------------------------------------------------
    # Bug #9: Muhaqqiq footnotes, modern editor frontmatter, surface norm
    # ------------------------------------------------------------------
    def test_bug9_strip_muhaqqiq_footnotes_and_editor_frontmatter(self):
        raw_page = (
            "قال الجاحظ في الشعر والبيان كلاما بليغا [الأغاني: ١٩٨].\n"
            "١ الخبر والشعر في الأغاني ١٢/٣٤ وانظر الشعر والشعراء.\n"
            "في ج: الشعر بدل النثر.\n"
            "في المطبوعة: زيادة من الهامش.\n"
            "في الأصل: كذا.\n"
            "نسب الرجز إلى العجاج.\n"
            "__________\n"
            "٢ حاشية المحقق في آخر الصفحة حول الشعر."
        )
        cleaned = corpus_utils.strip_muhaqqiq_footnotes(raw_page)
        self.assertIn("قال الجاحظ في الشعر والبيان كلاما بليغا", cleaned)
        self.assertNotIn("الأغاني: ١٩٨", cleaned)
        self.assertNotIn("الخبر والشعر في", cleaned)
        self.assertNotIn("في ج:", cleaned)
        self.assertNotIn("في المطبوعة", cleaned)
        self.assertNotIn("في الأصل", cleaned)
        self.assertNotIn("نسب الرجز", cleaned)
        self.assertNotIn("حاشية المحقق", cleaned)

        # Modern editor frontmatter detection (multi-page continuation)
        pages = [
            {
                "book_id": "b_ed",
                "page": 1,
                "chapter": "تقديم",
                "text": "تقديم بقلم الدكتور عبد السلام هارون، القاهرة ١٩٦٨ م، مكتبة الخانجي.",
            },
            {
                "book_id": "b_ed",
                "page": 2,
                "chapter": "",
                "text": "وقد اعتمد المحقق على ثلاث نسخ خطية محفوظة في القاهرة ١٩٦٨ م.",
            },
            {
                "book_id": "b_ed",
                "page": 3,
                "chapter": "باب البيان",
                "text": "بسم الله الرحمن الرحيم أما بعد فإن الشعر ديوان العرب.",
            },
        ]
        filtered = corpus_utils.filter_frontmatter_pages(pages, group_key="book_id")
        self.assertEqual([p["page"] for p in filtered], [3])

    def test_bug9_meja_e_context_window_consistency_and_footnote_exclusion(self):
        passages = [
            {
                "book_id": "b1",
                "book_title": "البيان والتبيين",
                "author": "الجاحظ",
                "death_ah": 255,
                "century_h": 3,
                "citation": "[البيان، ص 10]",
                "text": (
                    "والشعر ديوان العرب ومعدن حكمتها.\n"
                    "١ الخبر والشعر في الأغاني [الأغاني: ١٩٨].\n"
                    "في ج: الشعر هنا مكرر."
                ),
            }
        ]
        occ_map = lab_diachronic_lexicon.find_term_occurrences(
            passages,
            ["شعر"],
            normalize_target_surface=True,
        )
        occs = occ_map["شعر"]
        self.assertEqual(len(occs), 1)
        occ = occs[0]
        # Original quoted form preserved in context_window; normalized form only in embedding_context_window
        self.assertIn("والشعر", occ["context_window"])
        self.assertNotIn("الخبر والشعر", occ["context_window"])
        self.assertNotIn("الأغاني", occ["context_window"])
        es, ee = occ["embedding_char_start_in_window"], occ["embedding_char_end_in_window"]
        self.assertEqual(occ["embedding_context_window"][es:ee], "شعر")

        embs = np.ones((1, 4), dtype=np.float32)
        labels = np.zeros((1,), dtype=np.int32)
        coords = np.zeros((1, 2), dtype=np.float32)
        rows, metrics = lab_diachronic_lexicon.compute_term_drift_and_awwal_istimal(
            "شعر", occs, embs, labels, coords
        )
        self.assertIn("والشعر", rows[0]["context_window"])
        self.assertIn("**والشعر**", metrics["awwal_istimal"][0]["first_context"])

    # ------------------------------------------------------------------
    # Bug #10: Calibrated cosine K-means fallback when HDBSCAN collapses
    # ------------------------------------------------------------------
    def test_bug10_hdbscan_collapse_triggers_calibrated_kmeans_fallback(self):
        rng = np.random.default_rng(123)
        c1 = rng.normal(loc=[1.0, 0.0, 0.0, 0.0], scale=0.04, size=(30, 4))
        c2 = rng.normal(loc=[0.0, 1.0, 0.0, 0.0], scale=0.04, size=(30, 4))
        embs_2sense = np.vstack([c1, c2]).astype(np.float32)

        class _AlwaysCollapseHDBSCAN:
            def __init__(self, **kwargs):
                pass

            def fit_predict(self, coords):
                return np.zeros(len(coords), dtype=np.int32)

        fake_hdb = SimpleNamespace(HDBSCAN=_AlwaysCollapseHDBSCAN)
        # 1. n=60: eom -> leaf_fallback still collapses to 1 -> calibrated cosine_kmeans_silhouette
        with mock.patch.dict(sys.modules, {"hdbscan": fake_hdb}):
            _, labels, meta = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs_2sense,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="auto",
            )
        self.assertEqual(len({int(x) for x in labels if int(x) >= 0}), 2)
        self.assertEqual(meta["clusterer"], "cosine_kmeans_silhouette")
        self.assertEqual(meta["fallback_reason"], "hdbscan_leaf_collapse_kmeans_fallback")
        self.assertGreaterEqual(meta["silhouette_score"], 0.08)

        # 2. n=24 (>= 20): still escapes 1-cluster collapse into 2 genuine senses with explicit fallback_reason
        embs_24 = np.vstack([c1[:12], c2[:12]]).astype(np.float32)
        with mock.patch.dict(sys.modules, {"hdbscan": fake_hdb}):
            _, labels_24, meta_24 = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs_24,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="auto",
            )
        self.assertEqual(len({int(x) for x in labels_24 if int(x) >= 0}), 2)
        self.assertEqual(meta_24["clusterer"], "cosine_kmeans_silhouette")
        self.assertIsNotNone(meta_24["fallback_reason"])

        # 3. Unimodal tight single cluster must NOT be falsely split
        embs_1sense = rng.normal(loc=[1.0, 0.0, 0.0, 0.0], scale=0.01, size=(24, 4)).astype(np.float32)
        with mock.patch.dict(sys.modules, {"hdbscan": fake_hdb}):
            _, labels_u, meta_u = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs_1sense,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="auto",
            )
        self.assertEqual(len({int(x) for x in labels_u if int(x) >= 0}), 1)
        self.assertIsNotNone(meta_u["fallback_reason"])

    # ------------------------------------------------------------------
    # Bug #12: Meja G footnotes, precision guards, balanced PDF sampling
    # ------------------------------------------------------------------
    def test_bug12_meja_g_footnote_strip_and_no_midword_split(self):
        raw = (
            "قال سيبويه في الكتاب كلاما نفيسا عن النحو العربي.\n"
            "١ الخبر والشعر في الأغاني [الأغاني: ١٩٨].\n"
            "في ج: زيادة في الهامش."
        )
        sents = lab_nahwu_syntax_profiler.split_arabic_sentences(raw)
        joined = " ".join(sents)
        self.assertIn("سيبويه", joined)
        self.assertNotIn("الأغاني", joined)
        self.assertNotIn("في ج:", joined)

        # Long unbroken sentence > 260 chars must split on whitespace, never mid-word
        long_sent = " ".join(["العربية"] * 50)
        chunks = lab_nahwu_syntax_profiler.split_arabic_sentences(long_sent)
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks:
            for w in ch.split():
                self.assertEqual(w, "العربية")

    def test_bug12_meja_g_precision_guards_all_four_constructions(self):
        detect = lab_nahwu_syntax_profiler.detect_constructions

        # 1. taqdim guards: reject mubtada' (Case=Nom), ism layta, «ك م ل», and لحاظه -> ل + حاظ
        w_mubtada = [
            {"id": 1, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "feats": "Case=Nom", "head": 2, "deprel": "obj"},
            {"id": 2, "text": "قام", "lemma": "قام", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_mubtada, enabled=("taqdim",)), [])

        w_layta = [
            {"id": 1, "text": "ليت", "lemma": "ليت", "upos": "PART", "head": 3, "deprel": "mark"},
            {"id": 2, "text": "الشباب", "lemma": "شباب", "upos": "NOUN", "feats": "Case=Acc", "head": 3, "deprel": "obj"},
            {"id": 3, "text": "يعود", "lemma": "عاد", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_layta, enabled=("taqdim",)), [])

        w_root_letters = [
            {"id": 1, "text": "«ك", "lemma": "ك", "upos": "NOUN", "head": 4, "deprel": "obj"},
            {"id": 2, "text": "م", "lemma": "م", "upos": "NOUN", "head": 4, "deprel": "obj"},
            {"id": 3, "text": "ل»", "lemma": "ل", "upos": "NOUN", "head": 4, "deprel": "obj"},
            {"id": 4, "text": "أصل", "lemma": "أصل", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_root_letters, enabled=("taqdim",)), [])

        w_lihaz = [
            {"id": 1, "text": "ل", "lemma": "ل", "upos": "ADP", "head": 2, "deprel": "case", "start_char": 0, "end_char": 5},
            {"id": 2, "text": "حاظ", "lemma": "لحاظ", "upos": "NOUN", "head": 4, "deprel": "obl", "start_char": 0, "end_char": 5},
            {"id": 3, "text": "ه", "lemma": "هو", "upos": "PRON", "head": 2, "deprel": "nmod", "start_char": 0, "end_char": 5},
            {"id": 4, "text": "رمى", "lemma": "رمى", "upos": "VERB", "head": 0, "deprel": "root", "start_char": 6, "end_char": 9},
        ]
        self.assertEqual(detect(w_lihaz, enabled=("taqdim",)), [])

        # 2. hal guards: reject na'at after nakirah (لسانا عربيا مبينا, روح تذهب), khabar mubtada', waw al-'athaf
        w_nat_adj = [
            {"id": 1, "text": "أنزل", "lemma": "أنزل", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "لسانا", "lemma": "لسان", "upos": "NOUN", "feats": "Case=Acc|Definite=Ind", "head": 1, "deprel": "obj"},
            {"id": 3, "text": "عربيا", "lemma": "عربي", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "xcomp"},
            {"id": 4, "text": "مبينا", "lemma": "مبين", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "xcomp"},
        ]
        self.assertEqual(detect(w_nat_adj, enabled=("hal",)), [])

        w_nat_verb = [
            {"id": 1, "text": "له", "lemma": "ل", "upos": "ADP", "head": 2, "deprel": "obl"},
            {"id": 2, "text": "روح", "lemma": "روح", "upos": "NOUN", "feats": "Definite=Ind", "head": 0, "deprel": "root"},
            {"id": 3, "text": "تذهب", "lemma": "ذهب", "upos": "VERB", "feats": "Aspect=Imp", "head": 2, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_nat_verb, enabled=("hal",)), [])

        w_waw_athaf = [
            {"id": 1, "text": "كظم", "lemma": "كظم", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "الغضب", "lemma": "غضب", "upos": "NOUN", "feats": "Case=Acc", "head": 1, "deprel": "obj"},
            {"id": 3, "text": "و", "lemma": "و", "upos": "CCONJ", "head": 5, "deprel": "cc"},
            {"id": 4, "text": "الغيظ", "lemma": "غيظ", "upos": "NOUN", "feats": "Case=Acc", "head": 1, "deprel": "conj"},
            {"id": 5, "text": "صرفا", "lemma": "صرف", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_waw_athaf, enabled=("hal",)), [])

        # 3. ism_syart guards: reject أما ما فعله & أو ما فعله (ism mawshul)
        w_aw_ma = [
            {"id": 1, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "أو", "lemma": "أو", "upos": "CCONJ", "head": 3, "deprel": "cc"},
            {"id": 3, "text": "ما", "lemma": "ما", "upos": "DET", "head": 1, "deprel": "conj"},
            {"id": 4, "text": "فعله", "lemma": "فعل", "upos": "VERB", "head": 3, "deprel": "acl"},
            {"id": 5, "text": "يعرف", "lemma": "عرف", "upos": "VERB", "head": 4, "deprel": "ccomp"},
        ]
        self.assertEqual(detect(w_aw_ma, enabled=("syart",)), [])

        w_amma_man = [
            {"id": 1, "text": "أما", "lemma": "أما", "upos": "PART", "head": 2, "deprel": "mark"},
            {"id": 2, "text": "من", "lemma": "من", "upos": "DET", "head": 4, "deprel": "nsubj"},
            {"id": 3, "text": "قال", "lemma": "قال", "upos": "VERB", "head": 2, "deprel": "acl"},
            {"id": 4, "text": "يعلم", "lemma": "علم", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_amma_man, enabled=("syart",)), [])

        # 4. istithna guards: reject غير مطابقة, حاشا وكلا, خلا من
        w_ghair_mutabiqah = [
            {"id": 1, "text": "هذه", "lemma": "هذا", "upos": "DET", "head": 2, "deprel": "det"},
            {"id": 2, "text": "الأقوال", "lemma": "قول", "upos": "NOUN", "head": 3, "deprel": "nsubj"},
            {"id": 3, "text": "غير", "lemma": "غير", "upos": "NOUN", "head": 0, "deprel": "root"},
            {"id": 4, "text": "مطابقة", "lemma": "مطابق", "upos": "NOUN", "head": 3, "deprel": "nmod"},
        ]
        self.assertEqual(detect(w_ghair_mutabiqah, enabled=("istithna",)), [])

        w_hasha_kalla = [
            {"id": 1, "text": "قال", "lemma": "قال", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "المؤلف", "lemma": "مؤلف", "upos": "NOUN", "head": 1, "deprel": "nsubj"},
            {"id": 3, "text": "حاشا", "lemma": "حاشا", "upos": "PART", "head": 1, "deprel": "discourse"},
            {"id": 4, "text": "وكلا", "lemma": "كلا", "upos": "PART", "head": 3, "deprel": "conj"},
        ]
        self.assertEqual(detect(w_hasha_kalla, enabled=("istithna",)), [])

        w_khala_min = [
            {"id": 1, "text": "هذا", "lemma": "هذا", "upos": "DET", "head": 2, "deprel": "det"},
            {"id": 2, "text": "الكتاب", "lemma": "كتاب", "upos": "NOUN", "head": 3, "deprel": "nsubj"},
            {"id": 3, "text": "خلا", "lemma": "خلا", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 4, "text": "من", "lemma": "من", "upos": "ADP", "head": 5, "deprel": "case"},
            {"id": 5, "text": "العيب", "lemma": "عيب", "upos": "NOUN", "head": 3, "deprel": "obl"},
        ]
        self.assertEqual(detect(w_khala_min, enabled=("istithna",)), [])

    def test_bug12_balanced_cited_constructions_sampling(self):
        # Simulate constructions_out sorted by type with 20 hal rows first
        rows = (
            [{"construction_type": "hal", "subtype": "hal_clause", "id": i} for i in range(20)]
            + [{"construction_type": "istithna", "subtype": "adat_istithna", "id": i} for i in range(5)]
            + [{"construction_type": "syart", "subtype": "adawat_syart", "id": i} for i in range(5)]
            + [{"construction_type": "taqdim", "subtype": "obl_before_verb", "id": i} for i in range(5)]
        )
        sampled = lab_nahwu_syntax_profiler._select_balanced_construction_samples(rows, max_total=12)
        self.assertEqual(len(sampled), 12)
        counts = Counter(r["construction_type"] for r in sampled)
        self.assertEqual(counts, {"syart": 3, "hal": 3, "istithna": 3, "taqdim": 3})

    # ------------------------------------------------------------------
    # Bug #13 & #14: Tashkil chunking, impossible harakat sanitizer, auto
    # ------------------------------------------------------------------
    def test_bug13_tashkil_long_paragraph_chunking_preserves_whitespace_and_harakat(self):
        sent_a = "قال الجاحظ في كتاب البيان والتبيين إن الفصاحة والبلاغة من أشرف علوم العرب."
        sent_b = "وَقَدْ ذَكَرَ العُلَماءُ في كُتُبِهِم مَعانِيَ كَثِيرَةً، وَأَوْرَدُوا شَواهِدَ شِعْرِيَّةً."
        sent_c = "ثم بينوا أصول النحو والصرف والعروض في مؤلفاتهم الكبرى؛ فحفظوا بذلك لغة العرب."
        long_para = f"{sent_a} {sent_b}\n{sent_c} {sent_a} {sent_c}"
        self.assertGreater(len(long_para), 350)

        spans = lab_tashkil_pipeline.split_text_into_tashkil_chunks(long_para, max_chars=260)
        self.assertGreaterEqual(len(spans), 2)
        for s, e in spans:
            self.assertLessEqual(e - s, 260)

        seen_chunks = []

        def fake_batch(chunks):
            seen_chunks.extend(chunks)
            # Add a fatha to bare Arabic letters for unvocalized words
            return [ch.replace("قال", "قَالَ") for ch in chunks], "catt"

        diac_list, eng = lab_tashkil_pipeline.diacritize_texts_chunked(
            [long_para], fake_batch, max_chunk_chars=260
        )
        self.assertEqual(eng, "catt")
        self.assertGreaterEqual(len(seen_chunks), 2)
        merged, preserved_w, _ = lab_tashkil_pipeline.merge_preserve_existing_harakat(long_para, diac_list[0])
        # Base text, newlines, punctuation, and pre-vocalized sentence B stay 100% intact
        self.assertEqual(
            lab_tashkil_pipeline.strip_harakat(merged),
            lab_tashkil_pipeline.strip_harakat(long_para),
        )
        self.assertIn(sent_b, merged)
        self.assertIn("قَالَ", merged)
        self.assertGreater(preserved_w, 0)

    def test_bug14_sanitize_impossible_harakat_and_auto_engine_priority(self):
        san = lab_tashkil_pipeline.sanitize_impossible_harakat
        # 1. Duplicate vowel on 1 letter: رَوََت -> رَوَت
        self.assertEqual(san("رَ\u0648\u064e\u064eت"), "رَوَت")
        # 2. Shaddah on first letter of word: مَّر -> مَر, يَّأتي -> يَأتي
        self.assertEqual(san("م\u0651\u064eر"), "مَر")
        self.assertEqual(san("ي\u0651\u064eأتي"), "يَأتي")
        # 3. Mid-word tanwin: يشُرْبٍون -> يشُرْبون
        self.assertEqual(san("يشُرْب\u064dون"), "يشُرْبون")
        # 4. Vowel on medial alif madd: قاِلتُ -> قالتُ, وَأَخاَهُ -> وَأَخاهُ
        self.assertEqual(san("قا\u0650لتُ"), "قالتُ")
        self.assertEqual(san("وَأَخا\u064eهُ"), "وَأَخاهُ")
        # Valid Arabic diacritics stay untouched
        self.assertEqual(san("الش\u0651\u064eمْسُ كِتَابًا أَخَذَ"), "الش\u0651\u064eمْسُ كِتَابًا أَخَذَ")

        # Auto engine prioritizes CATT with safe fallback to camel_tashkeel
        self.assertEqual(
            lab_tashkil_pipeline.resolve_auto_engine_candidates("auto"),
            ["catt", "camel_tashkeel"],
        )
        self.assertEqual(
            lab_tashkil_pipeline.resolve_auto_engine_candidates("auto", catt_available=False),
            ["camel_tashkeel"],
        )
        self.assertEqual(
            lab_tashkil_pipeline.resolve_auto_engine_candidates("auto", catt_model_id="local/catt", catt_available=False),
            ["catt", "camel_tashkeel"],
        )

    # ------------------------------------------------------------------
    # Bug #15: Bundle obsidian_entity_notes/ into obsidian_entity_notes.zip
    # ------------------------------------------------------------------
    def test_bug15_obsidian_notes_bundled_as_single_zip(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            notes_dir = out_dir / "obsidian_entity_notes"
            notes_dir.mkdir()
            for idx in range(5):
                (notes_dir / f"entity_{idx}.md").write_text(f"# Entity {idx}\n[[link]]\n", encoding="utf-8")

            zip_path = out_dir / "obsidian_entity_notes.zip"
            count = lab_turats_network.bundle_obsidian_entity_notes_zip(
                notes_dir, zip_path, remove_source_dir=True
            )
            self.assertEqual(count, 5)
            self.assertTrue(zip_path.is_file())
            self.assertFalse(notes_dir.exists())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = sorted(zf.namelist())
                self.assertEqual(len(names), 5)
                self.assertIn("obsidian_entity_notes/entity_0.md", names)
                self.assertIn("[[link]]", zf.read("obsidian_entity_notes/entity_0.md").decode("utf-8"))


class TestWave2PolishRegressions(unittest.TestCase):
    """Wave 2 re-test polish regressions (Bug #11, #9, #10, #12, and #16)."""

    def test_bug11_wrap_before_bidi_and_ltr_metadata_base(self):
        class _FakeReshaper:
            @staticmethod
            def reshape(s: str) -> str:
                return s

        def _fake_get_display(s: str, base_dir=None) -> str:
            return s[::-1]

        # 1. Mixed LTR metadata & arrow lines keep brackets, colons, and arrows unflipped
        s1 = reporting._shape_bidi_line("Term لفظ: 59 occ", _FakeReshaper, _fake_get_display)
        self.assertTrue(s1.startswith("Term "))
        self.assertIn(": 59 occ", s1)
        self.assertIn("ظفل", s1)

        s2 = reporting._shape_bidi_line("- [syart/syart_adawat] إذا جاء نصر الله", _FakeReshaper, _fake_get_display)
        self.assertTrue(s2.startswith("- [syart/syart_adawat] "))
        self.assertNotIn("[-", s2)

        s3 = reporting._shape_bidi_line("(يوما -> نمى)", _FakeReshaper, _fake_get_display)
        self.assertIn(" -> ", s3)
        self.assertNotIn("\u200E", s3)
        self.assertTrue(s3.startswith("(") and s3.endswith(")"))
        self.assertNotIn("<-", s3)

        # 2. Wrap-before-BiDi preserves logical line order (start of sentence on line 1, end on line 2)
        long_mixed = (
            "- [syart/syart_adawat] بداية الجملة العربية الأولى في التقرير "
            "ثم نهاية الجملة العربية الثانية المتأخرة"
        )
        with mock.patch.object(
            reporting,
            "shape_arabic_text",
            side_effect=lambda s: reporting._shape_bidi_line(s, _FakeReshaper, _fake_get_display),
        ):
            lines = reporting.wrap_and_shape_bidi_lines(long_mixed, width=52, rtl=True, native_bidi=False)
        self.assertGreaterEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("- [syart/syart_adawat] "))
        # "بداية" (reversed: "ةيادب") must stay on line 1; "المتأخرة" (reversed: "ةرخأتملا") on the last line
        self.assertIn("ةيادب", lines[0])
        self.assertIn("ةرخأتملا", lines[-1])

    def test_bug9_abjad_frontmatter_and_inline_apparatus_cleanup(self):
        pages = [
            {"book_id": "b1", "page": "أ", "text": "- أ -\nدراسة تمهيدية للمحقق حول النسخ الخطية."},
            {"book_id": "b1", "page": "ب", "text": "- هـ -\nتوفى سنة ٤٧١ هـ، أو سنة ٤٧٤ هـ في بغداد."},
            {"book_id": "b1", "page": 1, "text": "بسم الله الرحمن الرحيم. قال المؤلف في باب البيان: هذا فصل نافع."},
        ]
        self.assertTrue(corpus_utils.is_modern_frontmatter_page(pages[0]))
        self.assertTrue(corpus_utils.is_modern_frontmatter_page(pages[1]))
        self.assertFalse(corpus_utils.is_modern_frontmatter_page(pages[2]))
        kept = corpus_utils.filter_frontmatter_pages(pages, group_key="book_id")
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["page"], 1)

        noisy = (
            "قال الجاحظ في البيان [المغني: ١٦: ١٩٧] وهو قول مشهور [انظر ما مضى].\n"
            "وقد أورده الشارح بلفظه»٤ - في المطبوعة غير منسوب.\n"
            "١ «أحشد» في الأصل بالحاء المهملة.\n"
            "(١) أ: كذا في المخطوطة.\n"
        )
        cleaned = corpus_utils.strip_muhaqqiq_footnotes(noisy)
        self.assertIn("قال الجاحظ في البيان", cleaned)
        self.assertNotIn("المغني", cleaned)
        self.assertNotIn("انظر ما مضى", cleaned)
        self.assertNotIn("في المطبوعة غير منسوب", cleaned)
        self.assertNotIn("أحشد", cleaned)
        self.assertNotIn("كذا في المخطوطة", cleaned)
        self.assertNotIn("٤ -", cleaned)

    def test_bug10_anisotropic_hdbscan_collapse_escalates_kmeans_and_numeric_silhouette(self):
        rng = np.random.default_rng(123)
        # Anisotropic BERT-like cone: shared mean vector + two distinct sense offsets (raw cosine > 0.90)
        base = np.zeros(16, dtype=np.float32)
        base[0] = 1.0
        c1 = base + 0.25 * np.eye(16, dtype=np.float32)[1] + rng.normal(0, 0.02, (24, 16)).astype(np.float32)
        c2 = base + 0.25 * np.eye(16, dtype=np.float32)[2] + rng.normal(0, 0.02, (24, 16)).astype(np.float32)
        embs = np.vstack([c1, c2])

        class _SingleClusterHDBSCAN:
            def __init__(self, **kwargs):
                pass

            def fit_predict(self, X):
                return np.zeros(len(X), dtype=np.int32)

        import re
        import types

        fake_mod = types.SimpleNamespace(HDBSCAN=_SingleClusterHDBSCAN)
        with mock.patch.dict(sys.modules, {"hdbscan": fake_mod}):
            _, labels, meta = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs, min_cluster_size=5, use_umap=False, use_hdbscan=True, cluster_selection_method="auto"
            )
        self.assertEqual(meta["clusterer"], "cosine_kmeans_silhouette")
        self.assertTrue(meta["calibrated_fallback"])
        self.assertGreaterEqual(len({int(x) for x in labels if int(x) >= 0}), 2)
        self.assertIsInstance(meta["silhouette_score"], float)
        self.assertGreater(meta["silhouette_score"], 0.1)

        # Identical vectors: single sense, calibrated_fallback=False, silhouette_score still numeric (not None)
        flat_embs = np.tile(base, (24, 1))
        with mock.patch.dict(sys.modules, {"hdbscan": fake_mod}):
            _, _, meta_flat = lab_diachronic_lexicon.reduce_and_cluster_senses(
                flat_embs, min_cluster_size=5, use_umap=False, use_hdbscan=True, cluster_selection_method="auto"
            )
        self.assertFalse(meta_flat["calibrated_fallback"])
        self.assertIsInstance(meta_flat["silhouette_score"], float)

    def test_bug12_nahwu_polish_guards_taqdim_hal_istithna_and_editorial_strip(self):
        # 1. Editorial brackets & dangling footnotes stripped before Stanza
        sents = lab_nahwu_syntax_profiler.split_arabic_sentences(
            "»٤ - قال النحوي كلاما بليغا [المغني: ١٦: ١٩٧] [انظر ما مضى].\n(١) أ: في المطبوعة غير منسوب."
        )
        self.assertTrue(all("المغني" not in s and "انظر ما مضى" not in s and "٤ -" not in s for s in sents))

        # 2. Taqdim: reject commentary openers (يقول / أفاد) and truncated 1-letter fragment (بُ الجدِّ)
        taqdim_yaqul = [
            {"id": 1, "text": "الجملة", "lemma": "جملة", "upos": "NOUN", "feats": "Case=Acc", "head": 2, "deprel": "obj"},
            {"id": 2, "text": "يقول", "lemma": "قال", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
        ]
        self.assertFalse(any(h["type"] == "taqdim" for h in lab_nahwu_syntax_profiler.detect_constructions(taqdim_yaqul)))

        taqdim_trunc = [
            {"id": 1, "text": "بُ", "lemma": "ب", "upos": "NOUN", "feats": "Case=Acc", "head": 3, "deprel": "obl"},
            {"id": 2, "text": "الجدِّ", "lemma": "جد", "upos": "NOUN", "feats": "Case=Gen", "head": 3, "deprel": "obl"},
            {"id": 3, "text": "ذهب", "lemma": "ذهب", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
        ]
        self.assertFalse(any(h["type"] == "taqdim" for h in lab_nahwu_syntax_profiler.detect_constructions(taqdim_trunc)))

        # 3. Hal: reject direct object (فنحر لهم ناقته) and syarah opener (يقول)
        hal_naqa = [
            {"id": 1, "text": "جاء", "lemma": "جاء", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
            {"id": 2, "text": "فنحر", "lemma": "نحر", "upos": "VERB", "feats": "", "head": 1, "deprel": "xcomp"},
            {"id": 3, "text": "لهم", "lemma": "ل", "upos": "ADP", "feats": "", "head": 2, "deprel": "obl"},
            {"id": 4, "text": "ناقته", "lemma": "ناقة", "upos": "ADJ", "feats": "Case=Acc", "head": 2, "deprel": "xcomp"},
        ]
        self.assertFalse(any(h["type"] == "hal" for h in lab_nahwu_syntax_profiler.detect_constructions(hal_naqa)))

        hal_yaqul = [
            {"id": 1, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
            {"id": 2, "text": "الشارح", "lemma": "شارح", "upos": "NOUN", "feats": "Case=Nom", "head": 1, "deprel": "nsubj"},
            {"id": 3, "text": "يقول", "lemma": "قال", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertFalse(any(h["type"] == "hal" for h in lab_nahwu_syntax_profiler.detect_constructions(hal_yaqul)))

        # 4. Istithna: reject غير شيء / وغير الشيء and homograph verb وسوى بين
        ist_ghayr_shay = [
            {"id": 1, "text": "ما", "lemma": "ما", "upos": "PART", "feats": "", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "قال", "lemma": "قال", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
            {"id": 3, "text": "غير", "lemma": "غير", "upos": "NOUN", "feats": "", "head": 2, "deprel": "obj"},
            {"id": 4, "text": "شيء", "lemma": "شيء", "upos": "NOUN", "feats": "", "head": 3, "deprel": "nmod"},
        ]
        self.assertFalse(any(h["type"] == "istithna" for h in lab_nahwu_syntax_profiler.detect_constructions(ist_ghayr_shay)))

        ist_sawa_verb = [
            {"id": 1, "text": "جمع", "lemma": "جمع", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
            {"id": 2, "text": "الكلام", "lemma": "كلام", "upos": "NOUN", "feats": "", "head": 1, "deprel": "obj"},
            {"id": 3, "text": "وسوى", "lemma": "سوى", "upos": "ADP", "feats": "", "head": 1, "deprel": "conj"},
            {"id": 4, "text": "بين", "lemma": "بين", "upos": "ADP", "feats": "", "head": 3, "deprel": "obl"},
            {"id": 5, "text": "القولين", "lemma": "قول", "upos": "NOUN", "feats": "", "head": 4, "deprel": "nmod"},
        ]
        self.assertFalse(any(h["type"] == "istithna" for h in lab_nahwu_syntax_profiler.detect_constructions(ist_sawa_verb)))

    def test_bug16_isnad_verified_persons_ner_canonicalization_and_loc_sort(self):
        # 1. Isnad chains must reject prose clauses and require verified PERSON endpoints
        bad_prose = "قال انجمت السماء عن المطر الغزير في الصباح."
        self.assertEqual(
            lab_turats_network.extract_isnad_chains(bad_prose, valid_persons={"أبو بكر", "سفيان بن عيينة"}),
            [],
        )
        good_isnad = "حدثنا أبو بكر عن سفيان بن عيينة في المسجد."
        chains = lab_turats_network.extract_isnad_chains(
            good_isnad, valid_persons={"أبو بكر", "سفيان بن عيينة"}
        )
        self.assertEqual(len(chains), 1)
        self.assertEqual((chains[0]["from"], chains[0]["to"]), ("أبو بكر", "سفيان بن عيينة"))

        # 2. NER cleanup: narrative prefixes, proclitics, dangling بن, and non-entity stopwords
        self.assertEqual(lab_turats_network.normalize_arabic_entity("وقال ثعلب", "PERSON"), "ثعلب")
        self.assertEqual(lab_turats_network.normalize_arabic_entity("لثعلب", "PERSON"), "ثعلب")
        self.assertEqual(lab_turats_network.normalize_arabic_entity("ومحمد", "PERSON"), "محمد")
        self.assertEqual(lab_turats_network.normalize_arabic_entity("بفارس", "LOC"), "فارس")
        self.assertEqual(lab_turats_network.normalize_arabic_entity("أبو بكر محمد بن", "PERSON"), "")
        for stop in ("رواه", "لاسبيل", "أيضا", "ايضا", "عبد يعمل"):
            self.assertEqual(lab_turats_network.normalize_arabic_entity(stop, "PERSON"), "")

        # 3. Orthographic canonical merging (أ/إ/آ, ى/ي, ة/ه)
        nodes = {
            "الطبري": {"entity_type": "PERSON", "mentions": 4, "books": {"b1"}, "citations": []},
            "الطبرى": {"entity_type": "PERSON", "mentions": 2, "books": {"b2"}, "citations": []},
            "إبراهيم": {"entity_type": "PERSON", "mentions": 3, "books": {"b1"}, "citations": []},
            "ابراهيم": {"entity_type": "PERSON", "mentions": 3, "books": {"b2"}, "citations": []},
            "سفيان بن عيينة": {"entity_type": "PERSON", "mentions": 2, "books": {"b1"}, "citations": []},
            "سفيان بن عيينه": {"entity_type": "PERSON", "mentions": 1, "books": {"b2"}, "citations": []},
            "جني": {"entity_type": "PERSON", "mentions": 2, "books": {"b1"}, "citations": []},
            "جنى": {"entity_type": "PERSON", "mentions": 1, "books": {"b2"}, "citations": []},
        }
        edges = {("الطبرى", "ابراهيم"): {"weight": 2, "edge_kind": "isnad", "verbs": {"عن"}}}
        m_nodes, m_edges = lab_turats_network.merge_orthographic_entity_variants(nodes, edges)
        self.assertEqual(len(m_nodes), 4)
        self.assertIn("الطبري", m_nodes)
        self.assertEqual(m_nodes["الطبري"]["mentions"], 6)
        self.assertIn("إبراهيم", m_nodes)
        self.assertEqual(m_nodes["إبراهيم"]["mentions"], 6)
        self.assertIn("سفيان بن عيينة", m_nodes)
        self.assertIn("جني", m_nodes)
        self.assertIn(("الطبري", "إبراهيم"), m_edges)

    def test_bug9_inline_abjad_early_pages_extended_brackets_and_inline_footnotes(self):
        # 1. Inline abjad markers (- د - / - و-) and modern editor signals on early pages (page <= 20)
        pages = [
            {"book_id": "b1", "page": 1, "text": "كلمة تمهيدية غير معنونة عن الكتاب ونسخه."},
            {"book_id": "b1", "page": 2, "text": "وفي هذه الصفحة - د - شرح منهج المؤلف في التأليف."},
            {"book_id": "b1", "page": 3, "text": "استمر الشرح - و- دون توقف في المقدمة."},
            {
                "book_id": "b1",
                "page": 4,
                "text": "اعتمد الأستاذ رشيد رضا على نسخة «غوطا» ومقارنة النسخ الأخرى في هذه الطبعة.",
            },
            {
                "book_id": "b1",
                "page": 5,
                "text": "بسم الله الرحمن الرحيم. قال المؤلف: هذا باب البيان الفصيح في كلام العرب.",
            },
            {
                "book_id": "b1",
                "page": 35,
                "text": "قال المستشرق وستنفيلد في حاشية متأخرة نقلها القارئ في الصفحة الخامسة والثلاثين.",
            },
        ]
        self.assertTrue(corpus_utils.is_modern_frontmatter_page(pages[1]))
        self.assertTrue(corpus_utils.is_modern_frontmatter_page(pages[2]))
        self.assertTrue(corpus_utils.is_modern_frontmatter_page(pages[3]))
        self.assertFalse(corpus_utils.is_modern_frontmatter_page(pages[4]))

        kept = corpus_utils.filter_frontmatter_pages(pages, group_key="book_id")
        kept_pages = [p["page"] for p in kept]
        self.assertNotIn(2, kept_pages)
        self.assertNotIn(3, kept_pages)
        self.assertNotIn(4, kept_pages)
        self.assertIn(5, kept_pages)
        self.assertIn(35, kept_pages)

        # 2. Extended bracket references + inline parenthetical & Arabic-Indic footnote cleanup
        noisy = (
            "قال ابن قدامة في المسألة [المغني: ١٩٨ وما قبله] وتابعه غيره [المغني: ١٦: ١٩٧ - ١٩٩ وما بعدها].\n"
            "فقد تخالعوا (١) وذكروا خبرًا «عجيبًا»٢. ثم زادت الحركة ٤، وقال له ٤: أمر وخيم ١.\n"
            "طبع الكتاب سنة (١٩٥٠) وتوفي في سنة ٥٠ هـ، في باب ٣، ص ١٥، بعد ١٠ يوما."
        )
        cleaned = corpus_utils.strip_muhaqqiq_footnotes(noisy)
        self.assertNotIn("المغني", cleaned)
        self.assertNotIn("وما قبله", cleaned)
        self.assertNotIn("وما بعدها", cleaned)
        self.assertNotIn("(١)", cleaned)
        self.assertNotIn("»٢", cleaned)
        self.assertIn("عجيبًا».", cleaned)
        self.assertNotIn("الحركة ٤", cleaned)
        self.assertIn("الحركة،", cleaned)
        self.assertNotIn("له ٤:", cleaned)
        self.assertIn("له:", cleaned)
        self.assertNotIn("وخيم ١.", cleaned)
        self.assertIn("وخيم.", cleaned)
        # Preserve 4-digit years and protected dates/quantities/citations
        self.assertIn("(١٩٥٠)", cleaned)
        self.assertIn("سنة ٥٠ هـ", cleaned)
        self.assertIn("باب ٣", cleaned)
        self.assertIn("ص ١٥", cleaned)
        self.assertIn("١٠ يوما", cleaned)

    def test_bug11_two_line_citations_and_consistent_paragraph_bidi_direction(self):
        # 1. Meja E: 2-line format (LTR metadata header + pure single-line RTL quote)
        aw = {
            "sense_id": 2,
            "cluster_size": 14,
            "first_book": "الخصائص",
            "first_volume": 1,
            "first_page": 18,
            "first_citation": "[الخصائص، ج 1 / ص 18]",
            "first_context": "اللغة أصوات يعبر بها\nكل قوم عن أغراضهم",
        }
        e_lines = lab_diachronic_lexicon.format_awwal_istimal_pdf_lines("لغة", aw)
        self.assertEqual(len(e_lines), 2)
        self.assertEqual(e_lines[0], "- Term: لغة | Sense 2 (n=14) | الخصائص (j. 1 / p. 18)")
        self.assertEqual(e_lines[1], "اللغة أصوات يعبر بها كل قوم عن أغراضهم")
        self.assertTrue(reporting._needs_ltr_base(e_lines[0]))
        self.assertFalse(reporting._needs_ltr_base(e_lines[1]))

        # 2. Meja G: 2-line format (LTR metadata header + pure single-line RTL quote)
        c_rec = {
            "construction_type": "hal",
            "subtype": "hal_mufrad",
            "trigger": "راكبا",
            "book_title": "الخصائص",
            "citation": "[الخصائص، ج 1 / ص 18]",
            "sentence": "جاء زيد\nراكبا إلى المسجد",
        }
        g_lines = lab_nahwu_syntax_profiler.format_cited_construction_pdf_lines(c_rec)
        self.assertEqual(len(g_lines), 2)
        self.assertEqual(g_lines[0], "- [hal/hal_mufrad] (راكبا) | الخصائص (j. 1 / p. 18)")
        self.assertEqual(g_lines[1], "جاء زيد راكبا إلى المسجد")
        self.assertTrue(reporting._needs_ltr_base(g_lines[0]))
        self.assertFalse(reporting._needs_ltr_base(g_lines[1]))

        # 3. Bracketed Arabic numeric citation isolated as 1 RTL unit inside unflipped brackets
        class _FakeReshaper:
            @staticmethod
            def reshape(s: str) -> str:
                return s

        def _fake_get_display(s: str, base_dir=None) -> str:
            return s[::-1]

        mixed_cit = "- [hal/hal_mufrad] [الخصائص، ج 1 / ص 18] (راكبا)"
        shaped_cit = reporting._shape_bidi_line(mixed_cit, _FakeReshaper, _fake_get_display)
        self.assertTrue(shaped_cit.startswith("- [hal/hal_mufrad] ["))
        self.assertIn("[" + "الخصائص، ج 1 / ص 18"[::-1] + "]", shaped_cit)
        self.assertTrue(shaped_cit.endswith(")"))

        # 4. _write_line locks paragraph LTR/RTL direction across wrapped continuation chunks & right-aligns pure Arabic
        recorded_calls: list[tuple[str, str, str]] = []

        class _FakeFPDF:
            def __init__(self, *args, **kwargs):
                self.epw = 60.0
                self.l_margin = 10.0
                self.b_margin = 15.0
                self.page_break_trigger = 280.0
                self.auto_page_break = True
                self._y = 20.0
                self._dir = "ltr"

            def set_auto_page_break(self, auto, margin=15):
                self.auto_page_break = auto
                self.b_margin = margin

            def set_margins(self, *args):
                pass

            def add_page(self):
                self._y = 20.0

            def add_font(self, *args, **kwargs):
                pass

            def set_font(self, *args, **kwargs):
                pass

            def set_text_shaping(self, use_shaping_engine=False, direction="ltr", **kwargs):
                self._dir = direction if use_shaping_engine else "shaped_ltr"

            def get_string_width(self, txt):
                return len(txt) * 1.5

            def get_y(self):
                return self._y

            def set_y(self, y):
                self._y = y

            def set_x(self, x):
                pass

            def ln(self, h=5.0):
                self._y += h

            def multi_cell(self, w, h, txt="", align="L", **kwargs):
                recorded_calls.append((txt, align, self._dir))
                self._y += h

            def output(self, dest):
                Path(dest).write_bytes(b"%PDF-1.4\n%fake\n")

        import re
        import types

        fake_fpdf_mod = types.SimpleNamespace(FPDF=_FakeFPDF)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            fake_font = out_dir / "Amiri-Regular.ttf"
            fake_font.write_bytes(b"\x00\x01\x00\x00fakefont")
            long_ltr_para = (
                "- Term: لغة | Sense 0 (n=5) | "
                "كتاب الخصائص في أصول العربية وفقه اللغة الكلاسيكية القديمة (j. 1 / p. 18)"
            )
            pure_ar_quote = "اللغة أصوات يعبر بها كل قوم عن أغراضهم ومقاصدهم في الخطاب العربي"
            with mock.patch.dict(sys.modules, {"fpdf": fake_fpdf_mod}), mock.patch.object(
                reporting, "_find_latin_fallback_font", return_value=None
            ), mock.patch.object(
                reporting.importlib.util, "find_spec", return_value=object()
            ), mock.patch.object(
                reporting,
                "shape_arabic_text",
                side_effect=lambda s, force_ltr=None: f"<LTR:{force_ltr}>{s}",
            ):
                ok = reporting._render_pdf_fpdf2(
                    out_dir / "report.pdf",
                    title="Test BiDi",
                    sections=[("Citations", f"{long_ltr_para}\n{pure_ar_quote}")],
                    image_paths=None,
                    rtl=True,
                    font_path=fake_font,
                )
            self.assertTrue(ok)

        ltr_chunks = [c for c in recorded_calls if "<LTR:True>" in c[0]]
        self.assertGreaterEqual(len(ltr_chunks), 2)
        for _txt, al, direction in ltr_chunks:
            self.assertEqual(al, "L")
            self.assertEqual(direction, "shaped_ltr")

        rtl_chunks = [c for c in recorded_calls if "أصوات" in c[0] or "الخطاب" in c[0]]
        self.assertGreaterEqual(len(rtl_chunks), 1)
        for _txt, al, direction in rtl_chunks:
            self.assertEqual(al, "R")
            self.assertEqual(direction, "rtl")

    def test_bug12_stanza_mwt_hal_qulub_qawl_and_remaining_taqdim_fps(self):
        detect = lab_nahwu_syntax_profiler.detect_constructions

        # 1. Stanza MWT split: ناقت (NOUN) + ه (PRON) in فنحر لهم ناقته -> rejected as hal
        hal_mwt_naqa = [
            {"id": 1, "text": "فنحر", "lemma": "نحر", "upos": "VERB", "feats": "", "head": 0, "deprel": "root", "start_char": 0, "end_char": 4},
            {"id": 2, "text": "لهم", "lemma": "ل", "upos": "ADP", "feats": "", "head": 1, "deprel": "obl", "start_char": 5, "end_char": 8},
            {"id": 3, "text": "ناقت", "lemma": "ناقة", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "xcomp", "start_char": 9, "end_char": 14},
            {"id": 4, "text": "ه", "lemma": "هو", "upos": "PRON", "feats": "", "head": 3, "deprel": "nmod", "start_char": 9, "end_char": 14},
        ]
        self.assertEqual(detect(hal_mwt_naqa, enabled=("hal",)), [])

        # 2. Af'al al-qulub & tahwil: ولا يراه مقصورًا, خال السؤال محرما, لم يترك محلاً, لا يزال معيدا
        hal_yara = [
            {"id": 1, "text": "لا", "lemma": "لا", "upos": "PART", "feats": "", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "يراه", "lemma": "رأى", "upos": "VERB", "feats": "Aspect=Imp", "head": 0, "deprel": "root"},
            {"id": 3, "text": "مقصورًا", "lemma": "مقصور", "upos": "ADJ", "feats": "Case=Acc", "head": 2, "deprel": "xcomp"},
        ]
        self.assertEqual(detect(hal_yara, enabled=("hal",)), [])

        hal_khala = [
            {"id": 1, "text": "خال", "lemma": "خال", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
            {"id": 2, "text": "السؤال", "lemma": "سؤال", "upos": "NOUN", "feats": "Case=Acc", "head": 1, "deprel": "obj"},
            {"id": 3, "text": "محرما", "lemma": "محرم", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "xcomp"},
        ]
        self.assertEqual(detect(hal_khala, enabled=("hal",)), [])

        hal_taraka = [
            {"id": 1, "text": "لم", "lemma": "لم", "upos": "PART", "feats": "", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "يترك", "lemma": "ترك", "upos": "VERB", "feats": "Aspect=Imp", "head": 0, "deprel": "root"},
            {"id": 3, "text": "محلاً", "lemma": "محل", "upos": "NOUN", "feats": "Case=Acc", "head": 2, "deprel": "xcomp"},
        ]
        self.assertEqual(detect(hal_taraka, enabled=("hal",)), [])

        # 3. Maqul al-qawl: يقول الحزن يزداد -> rejected as hal_clause
        hal_qawl = [
            {"id": 1, "text": "يقول", "lemma": "قال", "upos": "VERB", "feats": "Aspect=Imp", "head": 0, "deprel": "root"},
            {"id": 2, "text": "الحزن", "lemma": "حزن", "upos": "NOUN", "feats": "Case=Nom", "head": 3, "deprel": "nsubj"},
            {"id": 3, "text": "يزداد", "lemma": "ازداد", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(hal_qawl, enabled=("hal",)), [])

        # 4. Fi'il amr (Mood=Imp) & madhi without قد (Aspect=Perf) rejected as hal_clause
        hal_amr = [
            {"id": 1, "text": "جاء", "lemma": "جاء", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
            {"id": 2, "text": "اكتب", "lemma": "كتب", "upos": "VERB", "feats": "Mood=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(hal_amr, enabled=("hal",)), [])

        hal_madhi_no_qad = [
            {"id": 1, "text": "خرج", "lemma": "خرج", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
            {"id": 2, "text": "ضحك", "lemma": "ضحك", "upos": "VERB", "feats": "Aspect=Perf", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(hal_madhi_no_qad, enabled=("hal",)), [])

        # 5. Non-musytaq NOUN xcomp without other obj (صنع معروفًا) -> rejected as hal
        hal_sanaa = [
            {"id": 1, "text": "صنع", "lemma": "صنع", "upos": "VERB", "feats": "", "head": 0, "deprel": "root"},
            {"id": 2, "text": "معروفًا", "lemma": "معروف", "upos": "NOUN", "feats": "Case=Acc", "head": 1, "deprel": "xcomp"},
        ]
        self.assertEqual(detect(hal_sanaa, enabled=("hal",)), [])

        # 6. Taqdim: vocalized 1-letter start fragment rejects ENTIRE sentence (even w_idx_tq > 1)
        taqdim_bu = [
            {"id": 1, "text": "بُ", "lemma": "ب", "upos": "NOUN", "feats": "", "head": 2, "deprel": "nmod"},
            {"id": 2, "text": "الجدِّ", "lemma": "جد", "upos": "NOUN", "feats": "Case=Gen", "head": 4, "deprel": "nmod"},
            {"id": 3, "text": "به", "lemma": "ب", "upos": "PRON", "feats": "", "head": 4, "deprel": "obl"},
            {"id": 4, "text": "يستسقي", "lemma": "استسقى", "upos": "VERB", "feats": "Aspect=Imp", "head": 0, "deprel": "root"},
            {"id": 5, "text": "الغمام", "lemma": "غمام", "upos": "NOUN", "feats": "Case=Nom", "head": 4, "deprel": "nsubj"},
        ]
        self.assertEqual(detect(taqdim_bu, enabled=("taqdim",)), [])

        # 7. Taqdim: dependent with upos == VERB (على تعمل ... لم يقع) -> rejected
        taqdim_verb_dep = [
            {"id": 1, "text": "على", "lemma": "على", "upos": "ADP", "feats": "", "head": 2, "deprel": "case"},
            {"id": 2, "text": "تعمل", "lemma": "عمل", "upos": "VERB", "feats": "Aspect=Imp", "head": 4, "deprel": "obl"},
            {"id": 3, "text": "لم", "lemma": "لم", "upos": "PART", "feats": "", "head": 4, "deprel": "advmod"},
            {"id": 4, "text": "يقع", "lemma": "وقع", "upos": "VERB", "feats": "Aspect=Imp", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(taqdim_verb_dep, enabled=("taqdim",)), [])

    def test_bug16_trailing_bin_nasab_jinni_hamzah_and_coordinated_split(self):
        norm = lab_turats_network.normalize_arabic_entity

        # 1. Trailing بن / ابن after stop-word trimming or truncation must NEVER survive
        self.assertEqual(norm("أبو بكر محمد بن قال", "PERSON"), "")
        self.assertEqual(norm("أبو بكر محمد بن", "PERSON"), "")
        long_5tok = norm("أبو بكر محمد بن الحسن", "PERSON")
        self.assertFalse(long_5tok.endswith(" بن"))
        self.assertEqual(long_5tok, "أبو بكر محمد")

        # 2. Expanded NASAB_LEFT_BLOCKLIST & standalone جنى/جني rejection
        self.assertEqual(norm("وكان بن جنى", "PERSON"), "ابن جنى")
        self.assertEqual(norm("ذكره بن جني", "PERSON"), "ابن جني")
        self.assertEqual(norm("جنى", "PERSON"), "")
        self.assertEqual(norm("جني", "PERSON"), "")

        # 3. Common classical name hamzah normalization
        self.assertEqual(norm("ابراهيم النديم الموصلي", "PERSON"), "إبراهيم النديم الموصلي")
        self.assertEqual(norm("احمد بن اسحاق", "PERSON"), "أحمد بن إسحاق")
        self.assertEqual(norm("اسماعيل بن ابي بكر", "PERSON"), "إسماعيل بن أبي بكر")

        # 4. Coordinated multi-entity splitting (LOC & PERSON) while protecting initial-waw names
        split_fn = lab_turats_network._split_coordinated_entity
        self.assertEqual(split_fn("مكة واليمن", "LOC"), ["مكة", "اليمن"])
        self.assertEqual(split_fn("البصرة والكوفة", "LOC"), ["البصرة", "الكوفة"])
        self.assertEqual(split_fn("سيبويه والخليل", "PERSON"), ["سيبويه", "الخليل"])
        self.assertEqual(split_fn("أبو وليد", "PERSON"), ["أبو وليد"])

    def test_wave2_final_audit_micro_patches_bugs_9_11_12_16(self):
        # --- Bug #9: reversed guillemet/question inline Arabic-Indic footnotes & unbracketed refs ---
        cleaned_b9 = corpus_utils.strip_muhaqqiq_footnotes(
            "ذكر ابنَ يوسف«٣. وقال إن هذا لَسِحْرا»؟ ٣\n"
            "وقد أورده في ترجمته. طبقات السبكي: ٨٩ - ١١١."
        )
        self.assertNotIn("«٣", cleaned_b9)
        self.assertIn("ابنَ يوسف«.", cleaned_b9)
        self.assertNotIn("؟ ٣", cleaned_b9)
        self.assertIn("لَسِحْرا»؟", cleaned_b9)
        self.assertNotIn("طبقات السبكي", cleaned_b9)
        self.assertIn("وقد أورده في ترجمته.", cleaned_b9)

        # --- Bug #11: LRM around -> (UBA Rule N1) & word-boundary truncation ---
        class _FakeReshaper:
            @staticmethod
            def reshape(s: str) -> str:
                return s

        def _fake_get_display(s: str, base_dir=None) -> str:
            return s[::-1]

        shaped_arrow = reporting._shape_bidi_line("(dep: يوما -> head: نمى)", _FakeReshaper, _fake_get_display)
        self.assertIn(" -> head: ", shaped_arrow)
        self.assertNotIn("\u200E", shaped_arrow)
        native_lines = reporting.wrap_and_shape_bidi_lines(
            "- [taqdim/obl_before_verb] (يوما -> نمى) | الخصائص (j. 1 / p. 18)",
            width=120,
            rtl=True,
            native_bidi=True,
        )
        self.assertIn("\u200E->\u200E", native_lines[0])

        long_quote = "وسطوع روائح الأزهار الفواحة في رياض الأدب العربي القديم وعن ثأنأة الإمام البليغ " * 4
        c_lines = lab_nahwu_syntax_profiler.format_cited_construction_pdf_lines(
            {
                "construction_type": "taqdim",
                "subtype": "obl_before_verb",
                "trigger": "يوما -> نمى",
                "book_title": "الخصائص",
                "volume": 1,
                "page": 18,
                "sentence": long_quote,
            }
        )
        self.assertIn("(dep: يوما -> head: نمى)", c_lines[0])
        self.assertNotIn("\u200E", c_lines[0])
        self.assertTrue(c_lines[1].endswith("..."))
        # Word-boundary truncation: character before "..." must end a complete word from long_quote
        trimmed_body = c_lines[1][:-3]
        self.assertLessEqual(len(trimmed_body), 220)
        self.assertIn(trimmed_body + " ", long_quote)

        aw_lines = lab_diachronic_lexicon.format_awwal_istimal_pdf_lines(
            "أدب",
            {
                "sense_id": 0,
                "cluster_size": 7,
                "first_book": "البيان",
                "first_volume": 2,
                "first_page": 14,
                "first_context": long_quote,
            },
        )
        self.assertTrue(aw_lines[1].endswith("..."))
        self.assertIn(aw_lines[1][:-3] + " ", long_quote)

        # --- Bug #12: advcl qulub/tahwil, no-obj maf'ul bih, nakirah sifah, and remaining 2 taqdim FPs ---
        detect = lab_nahwu_syntax_profiler.detect_constructions

        # advcl under أفعل القلوب/التحويل & ما زلت
        for sent in (
            [
                {"id": 1, "text": "لا", "lemma": "لا", "upos": "PART", "head": 2, "deprel": "advmod"},
                {"id": 2, "text": "يراه", "lemma": "رأى", "upos": "VERB", "head": 0, "deprel": "root"},
                {"id": 3, "text": "مقصورًا", "lemma": "مقصور", "upos": "ADJ", "feats": "Case=Acc", "head": 2, "deprel": "advcl"},
            ],
            [
                {"id": 1, "text": "خال", "lemma": "خال", "upos": "VERB", "head": 0, "deprel": "root"},
                {"id": 2, "text": "السؤال", "lemma": "سؤال", "upos": "NOUN", "feats": "Case=Acc", "head": 1, "deprel": "obj"},
                {"id": 3, "text": "محرما", "lemma": "محرم", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "advcl"},
            ],
            [
                {"id": 1, "text": "لم", "lemma": "لم", "upos": "PART", "head": 2, "deprel": "advmod"},
                {"id": 2, "text": "يترك", "lemma": "ترك", "upos": "VERB", "head": 0, "deprel": "root"},
                {"id": 3, "text": "محلا", "lemma": "محل", "upos": "ADJ", "feats": "Case=Acc", "head": 2, "deprel": "advcl"},
            ],
            [
                {"id": 1, "text": "ما", "lemma": "ما", "upos": "PART", "head": 2, "deprel": "advmod"},
                {"id": 2, "text": "زلت", "lemma": "زال", "upos": "VERB", "head": 0, "deprel": "root"},
                {"id": 3, "text": "تحسبُ", "lemma": "حسب", "upos": "VERB", "feats": "Aspect=Imp", "head": 2, "deprel": "advcl"},
            ],
        ):
            self.assertEqual(detect(sent, enabled=("hal",)), [])

        # صنع إليك عبدي معروفًا (ADJ/NOUN advcl/xcomp with no other obj) -> maf'ul bih, not hal
        hal_sanaa_adj = [
            {"id": 1, "text": "صنع", "lemma": "صنع", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "إليك", "lemma": "إلى", "upos": "ADP", "head": 1, "deprel": "obl"},
            {"id": 3, "text": "عبدي", "lemma": "عبد", "upos": "NOUN", "feats": "Case=Nom", "head": 1, "deprel": "nsubj"},
            {"id": 4, "text": "معروفًا", "lemma": "معروف", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(hal_sanaa_adj, enabled=("hal",)), [])

        # Al-jumal ba'da an-nakirat shifat: شخصا واحدًا يلقى الورى -> sifah, not hal_clause
        hal_nakirah_sifah = [
            {"id": 1, "text": "رأى", "lemma": "رأى", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "شخصا", "lemma": "شخص", "upos": "NOUN", "feats": "Case=Acc|Definite=Ind", "head": 1, "deprel": "obj"},
            {"id": 3, "text": "واحدًا", "lemma": "واحد", "upos": "ADJ", "feats": "Case=Acc|Definite=Ind", "head": 2, "deprel": "amod"},
            {"id": 4, "text": "يلقى", "lemma": "لقي", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
            {"id": 5, "text": "الورى", "lemma": "ورى", "upos": "NOUN", "feats": "Case=Acc", "head": 4, "deprel": "obj"},
        ]
        self.assertEqual(detect(hal_nakirah_sifah, enabled=("hal",)), [])
        # Also when head is non-excluded verb (e.g. قابل شخصا واحدًا يلقى الورى)
        hal_nakirah_sifah[0] = {"id": 1, "text": "قابل", "lemma": "قابل", "upos": "VERB", "head": 0, "deprel": "root"}
        self.assertEqual(detect(hal_nakirah_sifah, enabled=("hal",)), [])

        # Taqdim: diacritic-stripped 1-letter space-separated fragment ("ب الجد يستسقي الغمام به")
        taqdim_ba_plain = [
            {"id": 1, "text": "ب", "lemma": "ب", "upos": "ADP", "head": 2, "deprel": "case", "start_char": 0, "end_char": 1},
            {"id": 2, "text": "الجد", "lemma": "جد", "upos": "NOUN", "feats": "Case=Gen", "head": 3, "deprel": "obl", "start_char": 2, "end_char": 6},
            {"id": 3, "text": "يستسقي", "lemma": "استسقى", "upos": "VERB", "feats": "Aspect=Imp", "head": 0, "deprel": "root", "start_char": 7, "end_char": 13},
            {"id": 4, "text": "الغمام", "lemma": "غمام", "upos": "NOUN", "feats": "Case=Nom", "head": 3, "deprel": "nsubj", "start_char": 14, "end_char": 20},
            {"id": 5, "text": "به", "lemma": "ب", "upos": "PRON", "head": 3, "deprel": "obl", "start_char": 21, "end_char": 23},
        ]
        self.assertEqual(
            detect(taqdim_ba_plain, enabled=("taqdim",), raw_sentence="ب الجد يستسقي الغمام به"),
            [],
        )
        self.assertEqual(detect(taqdim_ba_plain, enabled=("taqdim",)), [])

        # Taqdim: distant negated obl ("البلدان على تعمل هذا الديوان لم يقع")
        taqdim_neg_distant = [
            {"id": 1, "text": "في", "lemma": "في", "upos": "ADP", "head": 2, "deprel": "case"},
            {"id": 2, "text": "البلدان", "lemma": "بلد", "upos": "NOUN", "head": 7, "deprel": "obl"},
            {"id": 3, "text": "على", "lemma": "على", "upos": "ADP", "head": 4, "deprel": "case"},
            {"id": 4, "text": "تعمل", "lemma": "عمل", "upos": "NOUN", "head": 7, "deprel": "obl"},
            {"id": 5, "text": "هذا", "lemma": "هذا", "upos": "DET", "head": 6, "deprel": "det"},
            {"id": 6, "text": "الديوان", "lemma": "ديوان", "upos": "NOUN", "head": 7, "deprel": "nsubj"},
            {"id": 7, "text": "لم", "lemma": "لم", "upos": "PART", "head": 8, "deprel": "advmod"},
            {"id": 8, "text": "يقع", "lemma": "وقع", "upos": "VERB", "feats": "Aspect=Imp", "head": 0, "deprel": "root"},
        ]
        # Re-point obl heads to verb id=8
        taqdim_neg_distant[1]["head"] = 8
        taqdim_neg_distant[3]["head"] = 8
        taqdim_neg_distant[5]["head"] = 8
        self.assertEqual(detect(taqdim_neg_distant, enabled=("taqdim",)), [])

        # --- Bug #16: 2-token & 3+-token coordinated splitting + hygiene ---
        split_fn = lab_turats_network._split_coordinated_entity
        norm = lab_turats_network.normalize_arabic_entity

        self.assertEqual(split_fn("عائشة وحفصة", "PERSON"), ["عائشة", "حفصة"])
        self.assertEqual(split_fn("اليمن وعدنان", "LOC"), ["اليمن", "عدنان"])
        self.assertEqual(split_fn("الزجاج وابن السراج", "PERSON"), ["الزجاج", "ابن السراج"])
        self.assertEqual(split_fn("إبراهيم الموصلي وأبو العتاهية", "PERSON"), ["إبراهيم الموصلي", "أبو العتاهية"])
        self.assertEqual(split_fn("مالك وبن أبي الدنيا", "PERSON"), ["مالك", "بن أبي الدنيا"])
        self.assertEqual(split_fn("محمد وضرب سعيد", "PERSON"), ["محمد"])
        self.assertEqual(split_fn("عبد المطلب وبني", "PERSON"), ["عبد المطلب"])
        self.assertEqual(split_fn("بكر بن وائل", "PERSON"), ["بكر بن وائل"])

        self.assertEqual(norm("عمارةبن الوليد", "PERSON"), "عمارة بن الوليد")
        self.assertEqual(norm("أستاذ بن جني", "PERSON"), "ابن جني")
        self.assertEqual(norm("ود بكر بن وائل", "PERSON"), "بكر بن وائل")
        self.assertEqual(norm("غلام", "PERSON"), "")

    def test_wave2_final_100_polish_bugs_11_12_16(self):
        # --- Bug #11: explicit dep/head trigger, zero U+200E in Meja G / _shape_bidi_line / fpdf2 visual path ---
        c_lines = lab_nahwu_syntax_profiler.format_cited_construction_pdf_lines(
            {
                "construction_type": "taqdim",
                "subtype": "obl_before_verb",
                "trigger": "يوما -> نمى",
                "book_title": "دلائل الإعجاز ت شاكر",
                "volume": 1,
                "page": 19,
                "sentence": "يوما نمى الخبر في الدار",
            }
        )
        self.assertEqual(
            c_lines[0],
            "- [taqdim/obl_before_verb] (dep: يوما -> head: نمى) | دلائل الإعجاز ت شاكر (j. 1 / p. 19)",
        )
        self.assertNotIn("\u200E", c_lines[0])

        class _FakeReshaper:
            @staticmethod
            def reshape(s: str) -> str:
                return s

        def _fake_get_display(s: str, base_dir=None) -> str:
            return s[::-1]

        shaped_header = reporting._shape_bidi_line(c_lines[0], _FakeReshaper, _fake_get_display)
        self.assertNotIn("\u200E", shaped_header)
        self.assertIn("(dep: اموي -> head: ىمن)", shaped_header)

        # Verify fpdf2 use_shaping_engine=False path strips any BiDi control chars (\u200E, \u200F, \u202A-\u202E, \u2066-\u2069)
        recorded_pdf_texts: list[str] = []

        class _FakeFPDF:
            def __init__(self, *args, **kwargs):
                self.epw = 180.0
                self.l_margin = 10.0
                self.b_margin = 15.0
                self.page_break_trigger = 280.0
                self.auto_page_break = True
                self._y = 20.0

            def set_auto_page_break(self, auto, margin=15):
                self.auto_page_break = auto
                self.b_margin = margin

            def set_margins(self, *args):
                pass

            def add_page(self):
                self._y = 20.0

            def add_font(self, *args, **kwargs):
                pass

            def set_font(self, *args, **kwargs):
                pass

            def set_text_shaping(self, use_shaping_engine=False, direction="ltr", **kwargs):
                pass

            def get_string_width(self, txt):
                return len(txt) * 1.2

            def get_y(self):
                return self._y

            def set_y(self, y):
                self._y = y

            def set_x(self, x):
                pass

            def ln(self, h=5.0):
                self._y += h

            def multi_cell(self, w, h, txt="", align="L", **kwargs):
                recorded_pdf_texts.append(txt)
                self._y += h

            def output(self, dest):
                Path(dest).write_bytes(b"%PDF-1.4\n%fake\n")

        import re
        import types

        fake_fpdf_mod = types.SimpleNamespace(FPDF=_FakeFPDF)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            fake_font = out_dir / "Amiri-Regular.ttf"
            fake_font.write_bytes(b"\x00\x01\x00\x00fakefont")
            contaminated_line = "- [taqdim/obl_before_verb] (dep: يوما \u200E->\u200F head: \u2066نمى\u2069) | دلائل (j. 1 / p. 19)"
            with mock.patch.dict(sys.modules, {"fpdf": fake_fpdf_mod}), mock.patch.object(
                reporting, "_find_latin_fallback_font", return_value=None
            ), mock.patch.object(
                reporting, "shape_arabic_text", side_effect=lambda s, force_ltr=None: reporting._shape_bidi_line(s, _FakeReshaper, _fake_get_display, force_ltr=force_ltr)
            ):
                reporting._render_pdf_fpdf2(
                    out_dir / "out.pdf",
                    "Test",
                    [("Sec", contaminated_line)],
                    [],
                    True,
                    fake_font,
                )
        joined_pdf = "\n".join(recorded_pdf_texts)
        self.assertIsNone(re.search(r"[\u200E\u200F\u202A-\u202E\u2066-\u2069]", joined_pdf))
        self.assertIn("dep: اموي -> head: ىمن", joined_pdf)

        # --- Bug #12: Reject فنكون ... شخصا واحدًا (NUM) يلقى الورى; keep TP hal ---
        detect = lab_nahwu_syntax_profiler.detect_constructions

        # Case A: head is فنكون (prefixed كان inflection) AND واحدًا is NUM
        hal_fanakun_num = [
            {"id": 1, "text": "فنكون", "lemma": "فنكون", "upos": "VERB", "feats": "Aspect=Imp", "head": 0, "deprel": "root"},
            {"id": 2, "text": "في", "lemma": "في", "upos": "ADP", "head": 3, "deprel": "case"},
            {"id": 3, "text": "رأي", "lemma": "رأي", "upos": "NOUN", "feats": "Case=Gen", "head": 1, "deprel": "obl"},
            {"id": 4, "text": "العين", "lemma": "عين", "upos": "NOUN", "feats": "Case=Gen|Definite=Def", "head": 3, "deprel": "nmod"},
            {"id": 5, "text": "شخصا", "lemma": "شخص", "upos": "NOUN", "feats": "Case=Acc", "head": 1, "deprel": "obj"},
            {"id": 6, "text": "واحدًا", "lemma": "واحد", "upos": "NUM", "feats": "Case=Acc", "head": 5, "deprel": "nummod"},
            {"id": 7, "text": "يلقى", "lemma": "لقي", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
            {"id": 8, "text": "الورى", "lemma": "ورى", "upos": "NOUN", "feats": "Case=Acc|Definite=Def", "head": 7, "deprel": "obj"},
        ]
        self.assertEqual(detect(hal_fanakun_num, enabled=("hal",)), [])

        # Case B: non-excluded head verb (قابل) with NUM واحدًا after nakirah شخصا
        hal_nakirah_num = [dict(t) for t in hal_fanakun_num]
        hal_nakirah_num[0] = {"id": 1, "text": "قابل", "lemma": "قابل", "upos": "VERB", "feats": "Aspect=Perf", "head": 0, "deprel": "root"}
        self.assertEqual(detect(hal_nakirah_num, enabled=("hal",)), [])

        # Case C: TP hal — فجاءها الكسر يستقصي عن الخبر
        hal_tp_yastaqsi = [
            {"id": 1, "text": "فجاءها", "lemma": "جاء", "upos": "VERB", "feats": "Aspect=Perf", "head": 0, "deprel": "root"},
            {"id": 2, "text": "الكسر", "lemma": "كسر", "upos": "NOUN", "feats": "Case=Nom|Definite=Def", "head": 1, "deprel": "nsubj"},
            {"id": 3, "text": "يستقصي", "lemma": "استقصى", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
            {"id": 4, "text": "عن", "lemma": "عن", "upos": "ADP", "head": 5, "deprel": "case"},
            {"id": 5, "text": "الخبر", "lemma": "خبر", "upos": "NOUN", "feats": "Case=Gen|Definite=Def", "head": 3, "deprel": "obl"},
        ]
        res_yastaqsi = detect(hal_tp_yastaqsi, enabled=("hal",))
        self.assertEqual(len(res_yastaqsi), 1)
        self.assertEqual(res_yastaqsi[0]["subtype"], "hal_clause")

        # Case D: TP hal — وتنحى وهو معدول
        hal_tp_madul = [
            {"id": 1, "text": "وتنحى", "lemma": "تنحى", "upos": "VERB", "feats": "Aspect=Perf", "head": 0, "deprel": "root"},
            {"id": 2, "text": "و", "lemma": "و", "upos": "CCONJ", "head": 4, "deprel": "mark"},
            {"id": 3, "text": "هو", "lemma": "هو", "upos": "PRON", "head": 4, "deprel": "nsubj"},
            {"id": 4, "text": "معدول", "lemma": "معدول", "upos": "ADJ", "feats": "Case=Nom", "head": 1, "deprel": "advcl"},
        ]
        res_madul = detect(hal_tp_madul, enabled=("hal",))
        self.assertEqual(len(res_madul), 1)
        self.assertEqual(res_madul[0]["subtype"], "waw_al_hal")

        # --- Bug #16: Turats Network final entity cleanup ---
        split_fn = lab_turats_network._split_coordinated_entity
        norm = lab_turats_network.normalize_arabic_entity

        # Toponym protection & conjunction splitting
        self.assertEqual(split_fn("بفير وزاباذ", "LOC"), ["فيروزاباذ"])
        self.assertEqual(split_fn("ابن أبي الدنيا والبيهقي", "PERSON"), ["ابن أبي الدنيا", "البيهقي"])
        self.assertEqual(split_fn("عبد وتيم", "PERSON"), ["تيم"])

        # LOC proclitics & aliases
        self.assertEqual(norm("بإسرافين", "LOC"), "إسفراين")
        self.assertEqual(norm("بإسفراين", "LOC"), "إسفراين")
        self.assertEqual(norm("بسامراء", "LOC"), "سامراء")
        self.assertEqual(norm("والمغرب", "LOC"), "المغرب")
        self.assertEqual(norm("بالهند", "LOC"), "الهند")
        self.assertEqual(norm("بالأمينية", "LOC"), "الأمينية")
        self.assertEqual(norm("بالنجيبية", "LOC"), "النجيبية")

        # Leading nasab/particle stripping & generic kinship rejection
        self.assertEqual(norm("سيرة بن هشام", "PERSON"), "ابن هشام")
        self.assertEqual(norm("ولا بن جني", "PERSON"), "ابن جني")
        self.assertEqual(norm("وفي بن يعيش", "PERSON"), "ابن يعيش")
        self.assertEqual(norm("ويزعم بن الطيب", "PERSON"), "ابن الطيب")
        self.assertEqual(norm("وقول بن الرومي", "PERSON"), "ابن الرومي")
        self.assertEqual(norm("وفاة بن عم", "PERSON"), "")

        # Multi-token nasab/kunyah proclitic stripping + protected initials
        self.assertEqual(norm("وعلقمة بن علاثة", "PERSON"), "علقمة بن علاثة")
        self.assertEqual(norm("ولورقة بن نوفل", "PERSON"), "ورقة بن نوفل")
        self.assertEqual(norm("فمسلم بن الوليد", "PERSON"), "مسلم بن الوليد")
        self.assertEqual(norm("لبشر بن الحارث", "PERSON"), "بشر بن الحارث")
        self.assertEqual(norm("لحراقة بن الحسين", "PERSON"), "حراقة بن الحسين")
        self.assertEqual(norm("لساعدة بن جؤية", "PERSON"), "ساعدة بن جؤية")
        self.assertEqual(norm("لقيس بن معدان", "PERSON"), "قيس بن معدان")
        self.assertEqual(norm("لمطرود بن كعب", "PERSON"), "مطرود بن كعب")
        self.assertEqual(norm("كأبي إسحاق السبيعي", "PERSON"), "أبو إسحاق السبيعي")
        self.assertEqual(norm("ورقة بن نوفل", "PERSON"), "ورقة بن نوفل")
        self.assertEqual(norm("بشر بن الحارث", "PERSON"), "بشر بن الحارث")
        self.assertEqual(norm("لبيد بن ربيعة", "PERSON"), "لبيد بن ربيعة")
        self.assertEqual(norm("كعب بن زهير", "PERSON"), "كعب بن زهير")

        # Noise / truncated / generic kinship rejection
        for noisy in ("عبد الح", "أبو محمد عبد الح", "أبو إذاك", "ابن أخيه", "ابن أخت", "ابن النبي", "ابن عم", "الدين", "النجم", "رسول الله", "عذولي", "مشهده", "مصرما", "وبزاة", "بفير", "زاباذ", "وزاباذ", "وفيروز"):
            self.assertEqual(norm(noisy, "PERSON"), "", f"Expected empty for noisy person {noisy!r}")
        self.assertEqual(norm("صلاح الدين", "PERSON"), "صلاح الدين")

        # Spelling & accusative tanwin normalization
        self.assertEqual(norm("الطاءي", "PERSON"), "الطائي")
        self.assertEqual(norm("الطاعي", "PERSON"), "الطائي")
        self.assertEqual(norm("امرء القيس", "PERSON"), "امرؤ القيس")
        self.assertEqual(norm("أبو افضل", "PERSON"), "أبو الفضل")
        self.assertEqual(norm("محمدا", "PERSON"), "محمد")
        self.assertEqual(norm("كعبا", "PERSON"), "كعب")
        self.assertEqual(norm("زيدا", "PERSON"), "زيد")
        self.assertEqual(norm("وزيدا", "PERSON"), "زيد")


if __name__ == "__main__":
    unittest.main()
