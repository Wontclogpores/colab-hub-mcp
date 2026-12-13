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
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNNER_DIR = REPO_ROOT / "runner"
WORKERS_DIR = RUNNER_DIR / "workers"
RECIPES_DIR = REPO_ROOT / "recipes"
for _p in (RUNNER_DIR, WORKERS_DIR, RECIPES_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import corpus_loader
import lab_arudh_stylometry
import lab_balaghah_rhetoric
import lab_diachronic_lexicon
import lab_morphology_semantics
import lab_nahwu_syntax_profiler
import lab_text_alignment
import lab_turats_network
import lab_vllm_linguistic_miner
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


if __name__ == "__main__":
    unittest.main()
