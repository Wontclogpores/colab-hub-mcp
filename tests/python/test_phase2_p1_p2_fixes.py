"""Unit tests for Phase 2 P1 & P2 bugfixes across 5 recipes:
- lab_vllm_linguistic_miner (P1)
- lab_arudh_stylometry (P1)
- lab_text_alignment (P1)
- obsidian_vault_builder + obsidian_ingest/semantics/render (P1)
- query_semantic_index (P2)
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "runner", REPO_ROOT / "recipes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lab_arudh_stylometry as arudh  # noqa: E402
import lab_text_alignment as align  # noqa: E402
import lab_vllm_linguistic_miner as miner  # noqa: E402
import obsidian_ingest as o_ing  # noqa: E402
import obsidian_render as o_ren  # noqa: E402
import obsidian_semantics as o_sem  # noqa: E402
import query_semantic_index as qsi  # noqa: E402


class TestVllmLinguisticMinerP1(unittest.TestCase):
    def test_bahr_hint_constrained_to_canonical_16_meters(self) -> None:
        spec = miner.resolve_task_spec("syawahid_syiriyyah")
        item_props = spec["json_schema"]["properties"]["items"]["items"]["properties"]
        self.assertIn("enum", item_props["bahr_hint"])
        self.assertIn("الطويل", item_props["bahr_hint"]["enum"])
        self.assertIn(None, item_props["bahr_hint"]["enum"])
        # witness_phrase & grammatical_point are optional (not required)
        req = spec["json_schema"]["properties"]["items"]["items"]["required"]
        self.assertNotIn("witness_phrase", req)
        self.assertNotIn("grammatical_point", req)

        # Hallucinated bahr names are nulled; valid variants normalized
        self.assertIsNone(miner.normalize_bahr_hint("مختوم"))
        self.assertIsNone(miner.normalize_bahr_hint("مختل"))
        self.assertEqual(miner.normalize_bahr_hint("بحر الطويل"), "الطويل")
        self.assertEqual(miner.normalize_bahr_hint("كامل"), "الكامل")

    def test_poet_name_rawi_rejection_marfu_and_hemistich_balance(self) -> None:
        item = miner.sanitize_syawahid_item(
            {
                "shatr_awal": "يا خاطب الدنيا الدنية إنها",
                "shatr_thani": "شرك الردى وقرارة الأكدار",
                "poet_name": "الحارث بن همام",
                "bahr_hint": "مختوم",
                "witness_phrase": "لا يوجد",
                "grammatical_point": None,
            }
        )
        self.assertEqual(item["poet_name"], "مجهول")
        self.assertIsNone(item["bahr_hint"])
        self.assertIsNone(item["witness_phrase"])
        self.assertTrue(item["hemistich_balanced"])

        self.assertEqual(miner.normalize_poet_name("أبي عُبادةَ البحتري"), "أبو عبادة البحتري")

        unbalanced = miner.sanitize_syawahid_item(
            {
                "shatr_awal": "يا خاطب الدنيا الدنية إنها شرك الردى وقرارة",
                "shatr_thani": "دار",
                "poet_name": "أبا تمام",
            }
        )
        self.assertEqual(unbalanced["poet_name"], "أبو تمام")
        self.assertFalse(unbalanced["hemistich_balanced"])
        self.assertIn("hemistich_warning", unbalanced)

    def test_structured_summary_line_not_truncated_raw_json(self) -> None:
        line = miner.format_extraction_summary_line(
            {
                "citation": "[مقامات الحريري، ص 6]",
                "shatr_awal": "يا خاطب الدنيا الدنية إنها",
                "shatr_thani": "شرك الردى وقرارة الأكدار",
                "poet_name": "مجهول",
                "bahr_hint": "الكامل",
            },
            "syawahid_syiriyyah",
        )
        self.assertIn("يا خاطب الدنيا الدنية إنها", line)
        self.assertIn("شرك الردى وقرارة الأكدار", line)
        self.assertNotIn('{"shatr_awal"', line)


class TestArudhStylometryP1(unittest.TestCase):
    def test_kitabah_proclitic_al_alif_mahdzufah_and_no_000(self) -> None:
        k_sayf = arudh._kitabah_arudhiyyah("بِالسَّيفِ")
        self.assertNotIn("السْس", k_sayf)
        self.assertIn("سْس", k_sayf)

        k_mahdzuf = arudh._kitabah_arudhiyyah("لكن هذا ذلك الرحمن الله")
        self.assertIn("لَاكِنْ", k_mahdzuf)
        self.assertIn("هَاذَا", k_mahdzuf)
        self.assertIn("ذَالِكَ", k_mahdzuf)
        self.assertIn("رْرَحْمَان", k_mahdzuf)
        self.assertIn("الْلَاه", k_mahdzuf)

        k_shaddah_tanwin = arudh._kitabah_arudhiyyah("حَقًّا")
        self.assertEqual(k_shaddah_tanwin, "حَقْقَنْ")

        pat = arudh._arudhi_to_binary("بِسْكْنْ مَاتْ")
        self.assertNotIn("000", pat)

    def test_majzu_kamil_and_qasidah_voting(self) -> None:
        # Majzu' al-Kamil canonical pattern: متفاعلن متفاعلن -> 11101101110110
        bahr, score = arudh._match_bahr("11101101110110")
        self.assertEqual(bahr, "الكامل")
        self.assertEqual(score, 1.0)

        # Qasidah voting harmonizes 1 noisy verse among 4 same-rawi Majzu' al-Kamil verses
        verses = [
            {"pattern": "11101101110110 11101101110110", "bahr": "الكامل", "rawi": "ر", "confidence": 0.95},
            {"pattern": "10101101110110 11101101110110", "bahr": "الكامل", "rawi": "ر", "confidence": 0.92},
            {"pattern": "10101101010110 11101101110110", "bahr": "الرجز", "rawi": "ر", "confidence": 0.85},
            {"pattern": "11101101110110 11101101010110", "bahr": "الكامل", "rawi": "ر", "confidence": 0.94},
        ]
        voted = arudh.apply_qasidah_voting(verses)
        self.assertEqual([v["bahr"] for v in voted], ["الكامل", "الكامل", "الكامل", "الكامل"])
        self.assertTrue(voted[2].get("qasidah_voted"))

    def test_rawi_vocalized_word_and_stylometry_n2_metadata(self) -> None:
        # Vocalized word must not shatter into 1-letter tokens
        self.assertEqual(arudh._extract_rawi("ثِمَالُ اليَتَامَى عِصْمَةٌ لِلْأَرَامِلِ"), "ل")
        self.assertEqual(arudh._extract_rawi("يَا سَائِلِي عَنْ مَذْهَبِي"), "ب")

        # Low-confidence garbage must become 'غير محدد'
        garbage = arudh.scan_arabic_verse("اب ت ث ج ح خ د ذ ر ز س ش ص 123456")
        self.assertEqual(garbage["bahr"], "غير محدد")

        # N=2 stylometry: sorted top_function_words, feature_composition, two_document_note, pca skipped
        doc_a = ("في من على إلى عن إن أن ما لا قد كتاب علم نحو " * 50).strip()
        doc_b = ("على في عن من ثم بل لكن إذا لم لن شعر أدب بلاغة " * 50).strip()
        st = arudh.compute_burrows_delta({"doc_a": doc_a, "doc_b": doc_b}, n_mfw=20)
        self.assertEqual(st["pca"]["status"], "skipped")
        self.assertIn("two_document_note", st)
        self.assertIn("feature_composition", st)
        counts = [cnt for _, cnt in st["top_function_words"]]
        self.assertEqual(counts, sorted(counts, reverse=True))


class TestTextAlignmentP1(unittest.TestCase):
    def test_lexical_normalization_handles_harakat_and_punct(self) -> None:
        t1 = "حَدَّثَ الحَارِثُ بْنُ هَمَّامٍ، قَالَ: خَرَجْتُ إِلَى بَغْدَادَ!"
        t2 = "حدث الحارث بن همام قال خرجت الى بغداد"
        jac, cont = align.compute_best_lexical_overlap(t1, t2)
        self.assertEqual(jac, 1.0)
        self.assertEqual(cont, 1.0)

    def test_chunking_splits_on_maqamah_and_sentence_boundaries(self) -> None:
        text = (
            "المقامة الأولى القريضية\n"
            "حدثنا عيسى بن هشام قال طرحتني النوى مطارحها. "
            "المقامة الثانية الأزاذية\n"
            "حدثنا عيسى بن هشام قال كنت ببغداد وقت الأزاذ."
        )
        chunks = align.chunk_on_maqamah_and_sentence_boundaries(text, max_chars=200)
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("المقامة الأولى"))
        self.assertTrue(chunks[1].startswith("المقامة الثانية"))

    def test_match_mode_and_hubness_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir, out_dir, cache_dir = root / "in", root / "out", root / "cache"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "corpus.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"book_id": "b1", "title": "مقامات الهمذاني", "juz": 1, "page": 1, "text": "حدثنا عيسى بن هشام قال دخلت بغداد في طلب العلم والأدب"}, ensure_ascii=False),
                        json.dumps({"book_id": "b2", "title": "مقامات الحريري", "juz": 1, "page": 1, "text": "قال الحارث بن همام خرجت في سفر بعيد نحو البصرة"}, ensure_ascii=False),
                        json.dumps({"book_id": "b2", "title": "مقامات الحريري", "juz": 1, "page": 2, "text": "حدثنا عيسى بن هشام قال دخلت بغداد في طلب العلم والأدب"}, ensure_ascii=False),
                    ]
                ),
                encoding="utf-8",
            )
            ctx = SimpleNamespace(
                job_id="j_align",
                params={"match_mode": "and", "min_ngram_jaccard": 0.35, "min_semantic_sim": 0.78, "max_pairs_per_passage": 1},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=cache_dir,
                tokens={},
                report_progress=lambda pct, msg: None,
            )

            def fake_embed(texts, model, cache):
                return np.array([[1.0, 0.0], [0.95, 0.31], [1.0, 0.0]], dtype=np.float32)

            align.run(ctx, embed_fn=fake_embed)
            payload = json.loads((out_dir / "alignments.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["match_mode"], "and")
            self.assertEqual(payload["total_alignments"], 1)
            self.assertEqual(payload["alignments"][0]["alignment_type"], "both")
            summary = (out_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("combined=", summary)
            self.assertIn("tgt:", summary)


class TestObsidianVaultBuilderP1(unittest.TestCase):
    def test_ctfidf_naming_book_centering_min_cluster_size_and_render(self) -> None:
        # 4 generic-titled sections across 2 books with strong author offset on dim 0
        secs = [
            o_ing.SectionRecord("b1::0001", "book_1", "مقامات الهمذاني", "الهمذاني", "shamela", 1, "Bagian 1 [ج 1 / ص 1]", [], "البلاغة والفصاحة والشعر والنقد الأدبي في المقامة القريضية", "s1"),
            o_ing.SectionRecord("b1::0002", "book_1", "مقامات الهمذاني", "الهمذاني", "shamela", 2, "Bagian 2 [ج 1 / ص 2]", [], "الزهد والموعظة والتقوى والصبر على الدنيا الفانية", "s2"),
            o_ing.SectionRecord("b2::0001", "book_2", "مقامات الحريري", "الحريري", "shamela", 1, "Bagian 1 [ج 1 / ص 1]", [], "البلاغة والفصاحة والشعر والنقد الأدبي في المقامة الأدبية", "s3"),
            o_ing.SectionRecord("b2::0002", "book_2", "مقامات الحريري", "الحريري", "shamela", 2, "Bagian 2 [ج 1 / ص 2]", [], "الزهد والموعظة والتقوى والصبر والاعتبار بالآخرة", "s4"),
        ]
        # Dim 0 encodes book/author bias (+10 vs -10); dim 1 encodes actual theme (+1 vs -1)
        emb = np.array(
            [
                [10.0, 1.0],
                [10.0, -1.0],
                [-10.0, 1.0],
                [-10.0, -1.0],
            ],
            dtype=np.float32,
        )
        emb = o_sem._l2_normalize(emb)
        themes = o_sem.cluster_sections_into_themes(secs, emb, num_themes=2, min_cluster_size=2)
        self.assertEqual(len(themes), 2)
        for t in themes:
            self.assertGreaterEqual(len(t.member_uids), 2)
            self.assertNotIn("Bagian", t.label)
            self.assertTrue(t.representative_uid in t.member_uids)
            books_in_theme = {uid.split("::")[0] for uid in t.member_uids}
            self.assertEqual(books_in_theme, {"b1", "b2"})

        # Verify book_title in link text, medoid in canvas, and unicode-bidi: plaintext in CSS
        self.assertIn("unicode-bidi: plaintext", o_ren._RTL_CSS_SNIPPET)
        books = [
            o_ing.BookDocument("book_1", "مقامات الهمذاني", "الهمذاني", "shamela", secs[:2]),
            o_ing.BookDocument("book_2", "مقامات الحريري", "الحريري", "shamela", secs[2:]),
        ]
        stems = {s.section_uid: f"{s.book_slug}_{s.section_index:02d}" for s in secs}
        links = o_sem.build_cross_book_links(secs, emb, stems, top_k=2, min_similarity=-1.0)
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td) / "vault"
            o_ren.render_vault(vdir, "TestVault", books, themes, links, stems, rtl=True)
            note_txt = (vdir / "01_Buku" / "book_1" / "book_1_01.md").read_text(encoding="utf-8")
            self.assertIn("*مقامات الحريري*", note_txt)
            self.assertNotIn("*book_2*", note_txt)
            css_txt = (vdir / ".obsidian" / "snippets" / "colab-hub-rtl.css").read_text(encoding="utf-8")
            self.assertIn("unicode-bidi: plaintext", css_txt)


class TestQuerySemanticIndexP2(unittest.TestCase):
    def test_reranker_strips_tashkil_blockquote_multiline_and_compact_grouped_by_book(self) -> None:
        records = [
            {
                "book_id": "26585",
                "book_title": "مقامات الحريري",
                "juz": 1,
                "page": 12,
                "formatted_citation": "[مقامات الحريري، ج 1 / ص 12]",
                "text": "الْبَيَانُ السَّحْرُ\nوَالفَصَاحَةُ نُورٌ",
            }
        ]
        captured_pairs = []

        def fake_embed(texts, model, cache):
            return np.ones((len(texts), 4), dtype=np.float32)

        def fake_rerank(pairs, model, cache):
            captured_pairs.extend(pairs)
            return [0.91 for _ in pairs]

        res = qsi.run_semantic_queries(
            queries=["البيان والفصاحة"],
            records=records,
            top_k=5,
            use_reranker=True,
            group_by_book=True,
            embed_fn=fake_embed,
            rerank_fn=fake_rerank,
        )
        # Reranker received tashkil-stripped passage, while output preserves original vocalized text
        self.assertEqual(len(captured_pairs), 1)
        self.assertNotIn("\u064e", captured_pairs[0][1])
        self.assertIn("\u064e", res["queries"][0]["hits"][0]["text"])

        # grouped_by_book stores compact doc_index references without duplicating full text
        grouped_entry = res["queries"][0]["grouped_by_book"]["مقامات الحريري"][0]
        self.assertEqual(grouped_entry["doc_index"], 0)
        self.assertNotIn("text", grouped_entry)

        # Markdown multi-line blockquote keeps prefix '> ' on every line
        md = qsi.render_query_results_markdown(res["queries"], group_by_book=True, use_reranker=True)
        self.assertIn("  > الْبَيَانُ السَّحْرُ\n  > وَالفَصَاحَةُ نُورٌ", md)


if __name__ == "__main__":
    unittest.main()
