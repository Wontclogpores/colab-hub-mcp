"""Unit tests for Mikro-Patch V3.3: lab_diachronic_lexicon (Meja E) & lab_text_alignment."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "recipes"))

import lab_diachronic_lexicon  # noqa: E402
import lab_text_alignment  # noqa: E402


def _make_ctx(tmp: Path, recipe_name: str, params: dict) -> SimpleNamespace:
    in_dir = tmp / "input"
    out_dir = tmp / "output"
    cache_dir = tmp / "cache"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        job_id="test_v33",
        recipe=recipe_name,
        params=params,
        input_dir=in_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        tokens={},
        cache_hf_to_drive=False,
        drive_io=None,
        report_progress=lambda *_a, **_k: None,
    )


class TestMejaEV33Fixes(unittest.TestCase):
    def test_marifah_nakirah_detector_tashbih(self) -> None:
        tokens = ["تشبيه", "تشبيهاً", "تشبيهٌ", "التشبيه", "بالتشبيه", "تشبيهه"]
        expected = ["nakirah", "nakirah", "nakirah", "marifah", "marifah", "marifah"]

        # Standalone calls (without base_term)
        standalone_got = [lab_diachronic_lexicon._classify_token_definiteness(t) for t in tokens]
        self.assertEqual(standalone_got, expected)

        # Calls with base_term="تشبيه"
        with_base_got = [
            lab_diachronic_lexicon._classify_token_definiteness(t, base_term="تشبيه")
            for t in tokens
        ]
        self.assertEqual(with_base_got, expected)

        # Unvocalized accusative tanwin-alif and additional enclitics
        self.assertEqual(lab_diachronic_lexicon._classify_token_definiteness("تشبيها"), "nakirah")
        self.assertEqual(lab_diachronic_lexicon._classify_token_definiteness("تشبيها", base_term="تشبيه"), "nakirah")
        self.assertEqual(lab_diachronic_lexicon._classify_token_definiteness("تشبيهها", base_term="تشبيه"), "marifah")
        self.assertEqual(lab_diachronic_lexicon._classify_token_definiteness("تشبيههم", base_term="تشبيه"), "marifah")
        self.assertEqual(lab_diachronic_lexicon._classify_token_definiteness("والتشبيه"), "marifah")
        self.assertEqual(lab_diachronic_lexicon._classify_token_definiteness("للتشبيه"), "marifah")

        # Verify aggregate cluster_morphology ratio is 0.5 / 0.5 and NOT biased
        occurrences = [
            {
                "term": "تشبيه",
                "matched_token": tok,
                "context_window": f"في الكلام {tok} بليغ",
                "char_start_in_window": 10,
                "char_end_in_window": 10 + len(tok),
                "group_key": "book_a",
                "book_id": "b1",
                "book_title": "الكتاب",
                "citation": f"[الكتاب، ص {idx + 1}]",
                "century_h": 4,
                "death_ah": 395,
                "seq_index": idx,
            }
            for idx, tok in enumerate(tokens)
        ]
        embs = np.ones((len(tokens), 8), dtype=np.float32)
        labels = np.zeros((len(tokens),), dtype=np.int32)
        coords = np.zeros((len(tokens), 2), dtype=np.float32)
        _, summary = lab_diachronic_lexicon.compute_term_drift_and_awwal_istimal(
            "تشبيه", occurrences, embs, labels, coords
        )
        cm = summary["cluster_morphology"][0]
        self.assertEqual(cm["marifah_count"], 3)
        self.assertEqual(cm["nakirah_count"], 3)
        self.assertAlmostEqual(cm["marifah_ratio"], 0.5, places=4)
        self.assertAlmostEqual(cm["nakirah_ratio"], 0.5, places=4)
        self.assertFalse(cm["morphological_bias_warning"])

    def test_hdbscan_auto_leaf_fallback_and_modes(self) -> None:
        rng = np.random.default_rng(7)
        c1 = rng.normal(loc=[1.0, 0.0, 0.0, 0.0], scale=0.05, size=(25, 4))
        c2 = rng.normal(loc=[0.0, 1.0, 0.0, 0.0], scale=0.05, size=(25, 4))
        embs_50 = np.vstack([c1, c2]).astype(np.float32)

        calls = []

        class _FakeHDBSCAN:
            def __init__(self, **kwargs):
                self.method = kwargs.get("cluster_selection_method", "eom")
                calls.append(self.method)

            def fit_predict(self, coords):
                n = len(coords)
                if self.method == "eom":
                    # Simulate single-cluster collapse under eom
                    return np.zeros(n, dtype=np.int32)
                # Under leaf, split cleanly into 2 clusters
                out = np.zeros(n, dtype=np.int32)
                out[n // 2 :] = 1
                return out

        fake_mod = SimpleNamespace(HDBSCAN=_FakeHDBSCAN)
        with mock.patch.dict(sys.modules, {"hdbscan": fake_mod}):
            # 1. auto mode with n=50 (>=40): runs eom first, collapses to 1, falls back to leaf
            calls.clear()
            _, labels_auto, meta_auto = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs_50,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="auto",
            )
            self.assertEqual(calls, ["eom", "leaf"])
            self.assertEqual(meta_auto["hdbscan_method_used"], "leaf_fallback")
            self.assertEqual(meta_auto["cluster_selection_method"], "leaf_fallback")
            self.assertEqual(len({int(x) for x in labels_auto if int(x) >= 0}), 2)

            # 2. explicit eom mode: does NOT fallback to leaf
            calls.clear()
            _, labels_eom, meta_eom = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs_50,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="eom",
            )
            self.assertEqual(calls, ["eom"])
            self.assertEqual(meta_eom["hdbscan_method_used"], "eom")
            self.assertEqual(len({int(x) for x in labels_eom if int(x) >= 0}), 1)

            # 3. explicit leaf mode: runs leaf directly
            calls.clear()
            _, labels_leaf, meta_leaf = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs_50,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="leaf",
            )
            self.assertEqual(calls, ["leaf"])
            self.assertEqual(meta_leaf["hdbscan_method_used"], "leaf")
            self.assertEqual(len({int(x) for x in labels_leaf if int(x) >= 0}), 2)

            # 4. auto mode with n=30 (<40): does NOT trigger leaf_fallback
            embs_30 = np.vstack([c1[:15], c2[:15]]).astype(np.float32)
            calls.clear()
            _, _, meta_small = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs_30,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="auto",
            )
            self.assertEqual(calls, ["eom"])
            self.assertNotEqual(meta_small["hdbscan_method_used"], "leaf_fallback")

    def test_preview_chart_adaptive_xlim_and_umap_term_selection(self) -> None:
        recorded_xlims = []
        recorded_titles = []

        class _FakeBar:
            def __init__(self, y_val: float):
                self._y = y_val

            def get_y(self) -> float:
                return self._y

            def get_height(self) -> float:
                return 0.36

        class _FakeAx:
            def scatter(self, *args, **kwargs):
                pass

            def barh(self, y, widths, **kwargs):
                return [_FakeBar(float(v)) for v in y]

            def set_yticks(self, *args, **kwargs):
                pass

            def set_yticklabels(self, *args, **kwargs):
                pass

            def set_xlim(self, lo, hi):
                recorded_xlims.append((lo, hi))

            def set_xlabel(self, *args, **kwargs):
                pass

            def set_ylabel(self, *args, **kwargs):
                pass

            def set_title(self, title, **kwargs):
                recorded_titles.append(str(title))

            def legend(self, *args, **kwargs):
                pass

            def tick_params(self, *args, **kwargs):
                pass

            def text(self, *args, **kwargs):
                pass

        class _FakeFig:
            def suptitle(self, *args, **kwargs):
                pass

            def tight_layout(self):
                pass

            def subplots_adjust(self, **kwargs):
                pass

        axes = [_FakeAx(), _FakeAx()]
        fake_plt = SimpleNamespace(
            subplots=lambda *a, **k: (_FakeFig(), axes),
            get_cmap=lambda _name: (lambda idx: (0.1, 0.2, 0.3, 1.0)),
        )
        fake_mpl = SimpleNamespace(use=lambda _b: None, pyplot=fake_plt)

        term_metrics = [
            {
                "term": "تشبيه",
                "total_occurrences": 451,
                "num_senses": 1,
                "max_jsd": 0.0,
                "max_cosine_drift": 0.055,
                "chronological_order_verified": True,
            },
            {
                "term": "بيان",
                "total_occurrences": 133,
                "num_senses": 3,
                "max_jsd": 0.177,
                "max_cosine_drift": 0.042,
                "chronological_order_verified": True,
            },
        ]
        cluster_rows = [
            {"term": "تشبيه", "sense_id": 0, "umap_x": 0.1, "umap_y": 0.2},
            {"term": "بيان", "sense_id": 0, "umap_x": 0.1, "umap_y": 0.2},
            {"term": "بيان", "sense_id": 1, "umap_x": 1.1, "umap_y": 1.2},
            {"term": "بيان", "sense_id": 2, "umap_x": 2.1, "umap_y": 2.2},
        ]

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            fake_out = out_dir / "preview_chart.png"
            with (
                mock.patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}),
                mock.patch.object(lab_diachronic_lexicon, "configure_arabic_matplotlib", lambda **_k: None),
                mock.patch.object(lab_diachronic_lexicon, "ar", lambda s, **_k: s),
                mock.patch.object(lab_diachronic_lexicon, "save_figure_safely", lambda *_a, **_k: fake_out),
            ):
                lab_diachronic_lexicon._render_diachronic_chart(cluster_rows, term_metrics, out_dir)

        # UMAP subplot must pick "بيان" (num_senses=3) over "تشبيه" (total_occurrences=451, num_senses=1)
        self.assertTrue(any("بيان" in t for t in recorded_titles), f"Expected بيان in {recorded_titles}")
        self.assertFalse(any("تشبيه" in t for t in recorded_titles))
        # Adaptive xlim for max_metric=0.177 -> max(0.25, 0.177*1.25=0.22125) == 0.25 (not 1.0!)
        self.assertEqual(len(recorded_xlims), 1)
        self.assertAlmostEqual(recorded_xlims[0][0], 0.0, places=5)
        self.assertAlmostEqual(recorded_xlims[0][1], 0.25, places=5)


class TestTextAlignmentV33Fixes(unittest.TestCase):
    def test_default_min_semantic_sim_calibrated_to_075(self) -> None:
        self.assertAlmostEqual(lab_text_alignment.DEFAULT_MIN_SEMANTIC_SIM, 0.75, places=4)

    def test_deduplicate_overlapping_pairs(self) -> None:
        # 9 overlapping windows of one long fragment (pages 135..137 <-> 77..79) + 1 separate pair (210 <-> 150)
        raw_pairs = []
        idx = 0
        for sp in (135, 136, 137):
            for sw in (1, 2, 3):
                idx += 1
                score = 0.92 if (sp == 136 and sw == 2) else 0.80 + (idx * 0.005)
                raw_pairs.append(
                    {
                        "source_page_id": f"b1_p{sp}#s{sw}",
                        "target_page_id": f"b2_p{sp - 58}#s{sw}",
                        "source_page": sp,
                        "target_page": sp - 58,
                        "source_book": "البيان والتبيين",
                        "target_book": "العمدة",
                        "source_book_id": "10614",
                        "target_book_id": "7380",
                        "source_citation": f"[البيان والتبيين، ص {sp}]",
                        "target_citation": f"[العمدة، ص {sp - 58}]",
                        "alignment_type": "both",
                        "ngram_jaccard": 0.55,
                        "ngram_containment": 0.70,
                        "semantic_sim": 0.88,
                        "combined_score": score,
                        "source_text": f"نص الصحيفة {sp} {sw}",
                        "target_text": f"نص المقابل {sp} {sw}",
                    }
                )

        # Distant independent pair on same book pair
        raw_pairs.append(
            {
                "source_page_id": "b1_p210#s1",
                "target_page_id": "b2_p150#s1",
                "source_page": 210,
                "target_page": 150,
                "source_book": "البيان والتبيين",
                "target_book": "العمدة",
                "source_book_id": "10614",
                "target_book_id": "7380",
                "source_citation": "[البيان والتبيين، ص 210]",
                "target_citation": "[العمدة، ص 150]",
                "alignment_type": "semantic_paraphrase",
                "ngram_jaccard": 0.12,
                "ngram_containment": 0.20,
                "semantic_sim": 0.79,
                "combined_score": 0.81,
                "source_text": "نص مستقل آخر في باب الاستعارة",
                "target_text": "نص مقابل مستقل في الاستعارة",
            }
        )

        deduped = lab_text_alignment.deduplicate_overlapping_pairs(raw_pairs)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0]["source_page_id"], "b1_p136#s2")
        self.assertAlmostEqual(deduped[0]["combined_score"], 0.92, places=4)
        self.assertEqual(deduped[0]["merged_window_count"], 9)
        self.assertEqual(deduped[1]["source_page_id"], "b1_p210#s1")
        self.assertEqual(deduped[1]["merged_window_count"], 1)

    def test_strip_editorial_notes_and_summary_reporting(self) -> None:
        raw_page = (
            "قال الخطيب القزويني: الفصاحة في المفرد خلوصه من تنافر الحروف والغرابة ومخالفة القياس.\n"
            "(1) انظر المرجع المذكور ص 45 طبعة القاهرة.\n"
            "المصدر السابق ج 2 ص 18.\n"
            "________\n"
            "(2) تعليق المحقق خفاجي: راجع كتاب البيان والتبيين ج 1 ص 135 تحقيق عبد السلام هارون.\n"
            "(3) في نسخة أخرى بزيادة كلمة."
        )
        cleaned, removed_chars, removed_blocks = lab_text_alignment.strip_editorial_notes(raw_page)
        self.assertIn("الفصاحة في المفرد", cleaned)
        self.assertNotIn("المرجع المذكور", cleaned)
        self.assertNotIn("المصدر السابق", cleaned)
        self.assertNotIn("تعليق المحقق خفاجي", cleaned)
        self.assertGreater(removed_chars, 50)
        self.assertGreaterEqual(removed_blocks, 3)

        # End-to-end run verifying SUMMARY_FOR_GEMINI.md logs stripped editorial notes stats
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx = _make_ctx(
                tmp,
                "lab_text_alignment",
                {"strip_editorial_notes": True, "deduplicate_overlapping_pairs": True},
            )
            page_b2 = (
                "الفصاحة في المفرد خلوصه من تنافر الحروف والغرابة ومخالفة القياس اللغوي عند أهل البيان."
            )
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"book_id": "7380", "title": "الإيضاح", "page": 10, "text": raw_page}, ensure_ascii=False),
                        json.dumps({"book_id": "10614", "title": "البيان", "page": 20, "text": page_b2}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            def fake_embed(texts, _model, _cache):
                return np.array([[1.0, 0.0], [0.95, 0.31225]], dtype=np.float32)

            lab_text_alignment.run(ctx, embed_fn=fake_embed)
            payload = json.loads((ctx.output_dir / "alignments.json").read_text(encoding="utf-8"))
            summary_md = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")

            self.assertEqual(payload["min_semantic_sim"], 0.75)
            self.assertTrue(payload["strip_editorial_notes"])
            self.assertGreaterEqual(payload["editorial_notes_blocks_removed"], 3)
            self.assertGreater(payload["editorial_notes_chars_removed"], 50)
            self.assertIn("editorial_notes_blocks_removed", summary_md)
            self.assertIn("editorial_notes_chars_removed", summary_md)
            self.assertEqual(payload["alignments"][0]["merged_window_count"], 1)


if __name__ == "__main__":
    unittest.main()
