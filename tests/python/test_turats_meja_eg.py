"""Unit tests for Zone 3 (Turats) Meja E (lab_diachronic_lexicon) and Meja G (lab_nahwu_syntax_profiler)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "runner"))
if str(REPO_ROOT / "recipes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "recipes"))

import lab_diachronic_lexicon  # noqa: E402
import lab_nahwu_syntax_profiler  # noqa: E402


class _FakeDriveIO:
    def __init__(self) -> None:
        self.synced_bundles: list[str] = []
        self.uploaded_bundles: list[str] = []

    def sync_cache_bundle(self, bundle_name: str, target_dir: Path) -> bool:
        self.synced_bundles.append(bundle_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        return True

    def upload_cache_bundle_atomic(self, bundle_name: str, source_dir: Path) -> None:
        self.uploaded_bundles.append(bundle_name)


def _make_ctx(tmp: Path, recipe: str, params: dict, drive_io: _FakeDriveIO | None = None):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    progress: list[tuple] = []

    def report_progress(pct, msg, level="info"):
        progress.append((pct, msg, level))

    ctx = SimpleNamespace(
        job_id=f"job_{recipe}_01",
        recipe=recipe,
        params=params,
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        tokens={},
        cache_hf_to_drive=drive_io is not None,
        drive_io=drive_io,
        report_progress=report_progress,
        load_checkpoint=lambda: {},
        save_checkpoint=lambda _d: None,
    )
    return ctx, progress


class TestMejaEDiachronicLexicon(unittest.TestCase):
    def test_jsd_and_cosine_drift_math(self):
        # Identical distributions -> JSD = 0.0
        self.assertAlmostEqual(lab_diachronic_lexicon.compute_jsd([0.5, 0.5], [0.5, 0.5]), 0.0, places=6)
        # Disjoint distributions -> base-2 JSD = 1.0
        self.assertAlmostEqual(lab_diachronic_lexicon.compute_jsd([1.0, 0.0], [0.0, 1.0]), 1.0, places=6)
        # Symmetric & bounded in (0, 1)
        jsd_ab = lab_diachronic_lexicon.compute_jsd([0.8, 0.2], [0.3, 0.7])
        jsd_ba = lab_diachronic_lexicon.compute_jsd([0.3, 0.7], [0.8, 0.2])
        self.assertAlmostEqual(jsd_ab, jsd_ba, places=6)
        self.assertGreater(jsd_ab, 0.0)
        self.assertLess(jsd_ab, 1.0)
        # Zero vector safe
        self.assertEqual(lab_diachronic_lexicon.compute_jsd([0.0, 0.0], [1.0, 0.0]), 0.0)

        # Cosine drift: identical -> 0.0, orthogonal -> 1.0, opposite -> 2.0
        self.assertAlmostEqual(
            lab_diachronic_lexicon.compute_cosine_drift(np.array([1.0, 0.0]), np.array([2.0, 0.0])), 0.0, places=6
        )
        self.assertAlmostEqual(
            lab_diachronic_lexicon.compute_cosine_drift(np.array([1.0, 0.0]), np.array([0.0, 1.0])), 1.0, places=6
        )
        self.assertAlmostEqual(
            lab_diachronic_lexicon.compute_cosine_drift(np.array([1.0, 0.0]), np.array([-1.0, 0.0])), 2.0, places=6
        )

    def test_small_sample_clustering_fallback(self):
        # Fewer samples than min_cluster_size=5 -> deterministic single cluster 0 with PCA fallback
        rng = np.random.default_rng(7)
        small_embs = rng.normal(size=(3, 16)).astype(np.float32)
        coords, labels, meta = lab_diachronic_lexicon.reduce_and_cluster_senses(
            small_embs, min_cluster_size=5, use_umap=False, use_hdbscan=False
        )
        self.assertEqual(coords.shape, (3, 2))
        self.assertEqual(labels.tolist(), [0, 0, 0])
        self.assertEqual(meta["fallback_reason"], "small_sample")
        self.assertEqual(meta["clusterer"], "single_cluster_fallback")

        # Empty input safe
        coords_e, labels_e, meta_e = lab_diachronic_lexicon.reduce_and_cluster_senses(
            np.zeros((0, 16), dtype=np.float32), min_cluster_size=5
        )
        self.assertEqual(coords_e.shape, (0, 2))
        self.assertEqual(labels_e.shape, (0,))
        self.assertEqual(meta_e["fallback_reason"], "empty")

    def test_end_to_end_meja_e_outputs_and_awwal_istimal(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO()
            ctx, _ = _make_ctx(
                tmp,
                "lab_diachronic_lexicon",
                {
                    "target_terms": ["عشق", "حبب"],
                    "group_by": "century",
                    "min_cluster_size": 3,
                    "max_occurrences_per_term": 100,
                },
                drive_io=dio,
            )

            corpus_lines = [
                # 3H corpus (5 occurrences >= MIN_GROUP_SAMPLE_SIZE, courtly/poetic sense cluster)
                {"book_id": "b1", "book_title": "الزهرة", "vol": 1, "page": 12, "death_ah": 297, "text": "قال في العشق إنه داء يصيب القلب ويعشق الشاعر المحبوب."},
                {"book_id": "b1", "book_title": "الزهرة", "vol": 1, "page": 25, "death_ah": 297, "text": "العاشق ينشد الشعر في العشق ويمدح الحب الصادق."},
                {"book_id": "b1", "book_title": "الزهرة", "vol": 1, "page": 40, "death_ah": 297, "text": "ذكر أهل الأدب معاني العشق والمحبة في دواوينهم."},
                {"book_id": "b1", "book_title": "الزهرة", "vol": 1, "page": 52, "death_ah": 297, "text": "إن العشق عند الشعراء باب من أبواب الغزل الرقيق."},
                {"book_id": "b1", "book_title": "الزهرة", "vol": 1, "page": 64, "death_ah": 297, "text": "وليس العشق إلا مودة صادقة تظهر في الأشعار."},
                # 6H corpus (5 occurrences >= MIN_GROUP_SAMPLE_SIZE, mystical/philosophical sense cluster)
                {"book_id": "b2", "book_title": "إحياء علوم الدين", "vol": 4, "page": 301, "death_ah": 505, "text": "العشق الإلهي غاية المحبة عند العارفين بالله تعالى."},
                {"book_id": "b2", "book_title": "إحياء علوم الدين", "vol": 4, "page": 310, "death_ah": 505, "text": "إن العشق الحقيقي هو محبة الحق ومقام الصوفية."},
                {"book_id": "b2", "book_title": "إحياء علوم الدين", "vol": 4, "page": 322, "death_ah": 505, "text": "العشق في لسان الحكماء شدة المحبة والشوق إلى الكمال."},
                {"book_id": "b2", "book_title": "إحياء علوم الدين", "vol": 4, "page": 330, "death_ah": 505, "text": "ومن مراتب المحبة العشق الذي يغمر قلب السالك."},
                {"book_id": "b2", "book_title": "إحياء علوم الدين", "vol": 4, "page": 345, "death_ah": 505, "text": "فإن العشق الروحي أسمى من مجرد الميل الحسي."},
            ]
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in corpus_lines) + "\n",
                encoding="utf-8",
            )

            # Mock CAMeLBERT extractor: 3H vectors near +e0, 6H vectors near +e1
            def fake_extract(occurrences, _model_name, _hf_dir):
                vecs = []
                for idx, occ in enumerate(occurrences):
                    v = np.zeros(16, dtype=np.float32)
                    if (occ.get("century_h") or 0) <= 3:
                        v[0] = 1.0
                        v[2] = 0.05 * (idx % 3)
                    else:
                        v[1] = 1.0
                        v[3] = 0.05 * (idx % 3)
                    v /= np.linalg.norm(v)
                    vecs.append(v)
                return np.vstack(vecs)

            lab_diachronic_lexicon.run(ctx, extract_fn=fake_extract)

            self.assertIn("camelbert-ca", dio.synced_bundles)
            self.assertIn("camel_data_bert", dio.synced_bundles)

            for fname in (
                "sense_clusters.parquet",
                "drift_metrics.json",
                "report.pdf",
                "SUMMARY_FOR_GEMINI.md",
            ):
                self.assertTrue((ctx.output_dir / fname).exists(), f"Missing {fname}")

            metrics = json.loads((ctx.output_dir / "drift_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["group_by"], "century")
            ishq = next(t for t in metrics["terms"] if t["term"] == "عشق")
            self.assertGreaterEqual(ishq["total_occurrences"], 6)
            self.assertGreater(ishq["max_cosine_drift"], 0.5)
            self.assertTrue(len(ishq["awwal_istimal"]) >= 1)
            # Verify earliest citation format includes [الكتاب، ج / ص]
            first_cits = [aw["first_citation"] for aw in ishq["awwal_istimal"]]
            self.assertTrue(any("ج " in c and "ص " in c for c in first_cits))


class TestMejaGNahwuSyntaxProfiler(unittest.TestCase):
    def test_jumlah_classification_mdd_and_tree_depth(self):
        # 1. Jumlah Fi'liyyah: كتب زيد الدرس (V S O)
        # id=1 كتب (VERB, head=0, root), id=2 زيد (PROPN, head=1, nsubj), id=3 الدرس (NOUN, head=1, obj)
        verbal_tree = [
            {"id": 1, "text": "كتب", "lemma": "كتب", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 1, "deprel": "nsubj"},
            {"id": 3, "text": "الدرس", "lemma": "درس", "upos": "NOUN", "head": 1, "deprel": "obj"},
            {"id": 4, "text": ".", "lemma": ".", "upos": "PUNCT", "head": 1, "deprel": "punct"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.classify_jumlah_type(verbal_tree), "filiyyah")
        # MDD over non-root, non-PUNCT: |2-1|=1, |3-1|=2 -> mean = 1.5
        self.assertAlmostEqual(lab_nahwu_syntax_profiler.compute_sentence_mdd(verbal_tree), 1.5, places=5)
        self.assertEqual(lab_nahwu_syntax_profiler.compute_tree_depth(verbal_tree), 2)

        # 2. Jumlah Ismiyyah: العلم نور عظيم (root=نور NOUN)
        nominal_tree = [
            {"id": 1, "text": "العلم", "lemma": "علم", "upos": "NOUN", "head": 2, "deprel": "nsubj"},
            {"id": 2, "text": "نور", "lemma": "نور", "upos": "NOUN", "head": 0, "deprel": "root"},
            {"id": 3, "text": "عظيم", "lemma": "عظيم", "upos": "ADJ", "head": 2, "deprel": "amod"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.classify_jumlah_type(nominal_tree), "ismiyyah")
        # MDD: |1-2|=1, |3-2|=1 -> mean = 1.0
        self.assertAlmostEqual(lab_nahwu_syntax_profiler.compute_sentence_mdd(nominal_tree), 1.0, places=5)

        # 3. Jumlah Ismiyyah with verbal khabar: زيد كتب الدرس (preverbal nsubj before VERB root)
        svo_tree = [
            {"id": 1, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 2, "deprel": "nsubj"},
            {"id": 2, "text": "كتب", "lemma": "كتب", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 3, "text": "الدرس", "lemma": "درس", "upos": "NOUN", "head": 2, "deprel": "obj"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.classify_jumlah_type(svo_tree), "ismiyyah")

        # 4. Cycle-safe tree depth on malformed tree
        cyclic_tree = [
            {"id": 1, "text": "أ", "upos": "NOUN", "head": 2, "deprel": "dep"},
            {"id": 2, "text": "ب", "upos": "NOUN", "head": 1, "deprel": "dep"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.compute_tree_depth(cyclic_tree), 2)

    def test_construction_detectors_syart_hal_istithna_taqdim(self):
        # Syart + Istithna
        syart_istithna_tree = [
            {"id": 1, "text": "إن", "lemma": "إن", "upos": "SCONJ", "head": 2, "deprel": "mark"},
            {"id": 2, "text": "حضر", "lemma": "حضر", "upos": "VERB", "head": 5, "deprel": "advcl"},
            {"id": 3, "text": "القوم", "lemma": "قوم", "upos": "NOUN", "head": 2, "deprel": "nsubj"},
            {"id": 4, "text": "إلا", "lemma": "إلا", "upos": "PART", "head": 5, "deprel": "advmod"},
            {"id": 5, "text": "أكرمناهم", "lemma": "أكرم", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        hits = lab_nahwu_syntax_profiler.detect_constructions(syart_istithna_tree)
        hit_types = {h["type"] for h in hits}
        self.assertIn("syart", hit_types)
        self.assertIn("istithna", hit_types)

        # Taqdim (obj before verb: إياك نعبد) + Hal (xcomp/advcl)
        taqdim_hal_tree = [
            {"id": 1, "text": "إياك", "lemma": "إيا", "upos": "PRON", "head": 2, "deprel": "obj"},
            {"id": 2, "text": "نعبد", "lemma": "عبد", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 3, "text": "خاشعين", "lemma": "خاشع", "upos": "ADJ", "head": 2, "deprel": "xcomp"},
        ]
        hits2 = lab_nahwu_syntax_profiler.detect_constructions(taqdim_hal_tree)
        hit_map = {h["type"]: h["subtype"] for h in hits2}
        self.assertEqual(hit_map.get("taqdim"), "obj_before_verb")
        self.assertEqual(hit_map.get("hal"), "hal_mufrad")

    def test_end_to_end_meja_g_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO()
            ctx, _ = _make_ctx(
                tmp,
                "lab_nahwu_syntax_profiler",
                {
                    "max_sentences_per_book": 50,
                    "group_by": "book",
                    "extract_constructions": ["syart", "hal", "istithna", "taqdim"],
                    "batch_size": 16,
                },
                drive_io=dio,
            )

            corpus_lines = [
                {
                    "book_id": "sibawayh",
                    "book_title": "الكتاب لسيبويه",
                    "author": "سيبويه",
                    "vol": 1,
                    "page": 14,
                    "century_h": 2,
                    "text": "ذهب زيد إلى المسجد. إن تدرس تنجح.",
                },
                {
                    "book_id": "jahiz",
                    "book_title": "البيان والتبيين",
                    "author": "الجاحظ",
                    "vol": 2,
                    "page": 88,
                    "century_h": 3,
                    "text": "البيان اسم جامع لكل شيء. إياك نعبد خاشعين.",
                },
            ]
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in corpus_lines) + "\n",
                encoding="utf-8",
            )

            def fake_stanza_parse(sentences, _batch_size, _stanza_dir):
                out = []
                for s in sentences:
                    txt = s["text"]
                    if "إن" in txt:
                        words = [
                            {"id": 1, "text": "إن", "lemma": "إن", "upos": "SCONJ", "head": 2, "deprel": "mark"},
                            {"id": 2, "text": "تدرس", "lemma": "درس", "upos": "VERB", "head": 3, "deprel": "advcl"},
                            {"id": 3, "text": "تنجح", "lemma": "نجح", "upos": "VERB", "head": 0, "deprel": "root"},
                        ]
                    elif "إياك" in txt:
                        words = [
                            {"id": 1, "text": "إياك", "lemma": "إيا", "upos": "PRON", "head": 2, "deprel": "obj"},
                            {"id": 2, "text": "نعبد", "lemma": "عبد", "upos": "VERB", "head": 0, "deprel": "root"},
                            {"id": 3, "text": "خاشعين", "lemma": "خاشع", "upos": "ADJ", "head": 2, "deprel": "xcomp"},
                        ]
                    elif "البيان" in txt:
                        words = [
                            {"id": 1, "text": "البيان", "lemma": "بيان", "upos": "NOUN", "head": 2, "deprel": "nsubj"},
                            {"id": 2, "text": "اسم", "lemma": "اسم", "upos": "NOUN", "head": 0, "deprel": "root"},
                            {"id": 3, "text": "جامع", "lemma": "جامع", "upos": "ADJ", "head": 2, "deprel": "amod"},
                        ]
                    else:
                        words = [
                            {"id": 1, "text": "ذهب", "lemma": "ذهب", "upos": "VERB", "head": 0, "deprel": "root"},
                            {"id": 2, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 1, "deprel": "nsubj"},
                            {"id": 3, "text": "المسجد", "lemma": "مسجد", "upos": "NOUN", "head": 1, "deprel": "obl"},
                        ]
                    out.append({**s, "words": words})
                return out

            lab_nahwu_syntax_profiler.run(ctx, parse_fn=fake_stanza_parse)

            self.assertIn("stanza_ar_padt", dio.synced_bundles)
            for fname in (
                "syntax_profile.parquet",
                "constructions.jsonl",
                "syntax_summary.json",
                "report.pdf",
                "SUMMARY_FOR_GEMINI.md",
            ):
                self.assertTrue((ctx.output_dir / fname).exists(), f"Missing {fname}")

            summary = json.loads((ctx.output_dir / "syntax_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["total_sentences_parsed"], 4)
            self.assertEqual(summary["groups_count"], 2)
            self.assertAlmostEqual(summary["global_filiyyah_ratio"], 0.75, places=4)
            self.assertAlmostEqual(summary["global_ismiyyah_ratio"], 0.25, places=4)
            self.assertGreater(summary["global_mean_mdd"], 0.0)

            constructions = [
                json.loads(line)
                for line in (ctx.output_dir / "constructions.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            ctypes = {c["construction_type"] for c in constructions}
            self.assertIn("syart", ctypes)
            self.assertIn("taqdim", ctypes)
            self.assertIn("hal", ctypes)
            self.assertTrue(all("ج " in c["citation"] and "ص " in c["citation"] for c in constructions))

    def test_nahwu_false_positive_regressions_job_ty73z9n8(self):
        """Regression suite for job_Ty73z9N8: taqdim, hal, ism_syart, and istithna precision."""
        detect = lab_nahwu_syntax_profiler.detect_constructions

        # --- 1. TAQDIM ---
        # 1a. Proper name أحمد عارف حكمت misparsed as VERB
        w_person = [
            {"id": 1, "text": "أحمد", "lemma": "أحمد", "upos": "PROPN", "head": 3, "deprel": "obj"},
            {"id": 2, "text": "عارف", "lemma": "عارف", "upos": "PROPN", "head": 1, "deprel": "flat"},
            {"id": 3, "text": "حكمت", "lemma": "حكم", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_person, enabled=("taqdim",)), [])

        # 1b. Subtitle with colon في الاصطلاح: عرف...
        w_colon = [
            {"id": 1, "text": "في", "lemma": "في", "upos": "ADP", "head": 2, "deprel": "case"},
            {"id": 2, "text": "الاصطلاح", "lemma": "اصطلاح", "upos": "NOUN", "head": 4, "deprel": "obl"},
            {"id": 3, "text": ":", "lemma": ":", "upos": "PUNCT", "head": 4, "deprel": "punct"},
            {"id": 4, "text": "عرف", "lemma": "عرف", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_colon, enabled=("taqdim",)), [])

        # 1c. Title phrase شيخ الإسلام ذكر
        w_title = [
            {"id": 1, "text": "شيخ", "lemma": "شيخ", "upos": "NOUN", "head": 3, "deprel": "obj"},
            {"id": 2, "text": "الإسلام", "lemma": "إسلام", "upos": "NOUN", "head": 1, "deprel": "nmod"},
            {"id": 3, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_title, enabled=("taqdim",)), [])

        # 1d. Clause break with comma / CCONJ before verb
        w_cc = [
            {"id": 1, "text": "في", "lemma": "في", "upos": "ADP", "head": 2, "deprel": "case"},
            {"id": 2, "text": "الكتاب", "lemma": "كتاب", "upos": "NOUN", "head": 4, "deprel": "obl"},
            {"id": 3, "text": "و", "lemma": "و", "upos": "CCONJ", "head": 4, "deprel": "cc"},
            {"id": 4, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_cc, enabled=("taqdim",)), [])

        # 1e. Syart-jawab relation كفي -> دخل
        w_syart_jawab = [
            {"id": 1, "text": "كفي", "lemma": "كفى", "upos": "VERB", "head": 2, "deprel": "obl"},
            {"id": 2, "text": "دخل", "lemma": "دخل", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_syart_jawab, enabled=("taqdim",)), [])

        # 1f. Genuine taqdim must still pass
        w_good_obj = [
            {"id": 1, "text": "إياك", "lemma": "إيا", "upos": "PRON", "head": 2, "deprel": "obj"},
            {"id": 2, "text": "نعبد", "lemma": "عبد", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_good_obj, enabled=("taqdim",))[0]["subtype"], "obj_before_verb")

        w_good_obl = [
            {"id": 1, "text": "في", "lemma": "في", "upos": "ADP", "head": 2, "deprel": "case"},
            {"id": 2, "text": "الدار", "lemma": "دار", "upos": "NOUN", "head": 4, "deprel": "obl"},
            {"id": 3, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 4, "deprel": "nsubj"},
            {"id": 4, "text": "يقيم", "lemma": "أقام", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_good_obl, enabled=("taqdim",))[0]["subtype"], "obl_before_verb")

        # --- 2. HAL ---
        # 2a. Khabar of af'al naqishah / muqarabah / syuru' (صار, لم أزل, لم تكد, بدأت, كون, أوشك, عسى, شرع, طفق)
        for v_tok, v_lem in (
            ("صار", "صار"), ("أزل", "زال"), ("تكد", "كاد"), ("بدأت", "بدأ"),
            ("كون", "كان"), ("ظل", "ظل"), ("أوشك", "أوشك"), ("عسى", "عسى"),
            ("شرع", "شرع"), ("أخذ", "أخذ"), ("جعل", "جعل"), ("طفق", "طفق"),
        ):
            w_naqis = [
                {"id": 1, "text": v_tok, "lemma": v_lem, "upos": "VERB", "head": 0, "deprel": "root"},
                {"id": 2, "text": "يكتب", "lemma": "كتب", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
            ]
            self.assertEqual(detect(w_naqis, enabled=("hal",)), [], msg=v_tok)

        # 2b. Jar-majrur في تذكرته parsed as advcl/hal_clause
        w_jar_hal = [
            {"id": 1, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "في", "lemma": "في", "upos": "ADP", "head": 3, "deprel": "case"},
            {"id": 3, "text": "تذكرته", "lemma": "تذكرة", "upos": "NOUN", "feats": "Case=Gen", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_jar_hal, enabled=("hal",)), [])

        # 2c. سببا labeled waw_al_hal without clause-initial و
        w_sababan = [
            {"id": 1, "text": "جعل", "lemma": "جعل", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "ذلك", "lemma": "ذلك", "upos": "DET", "head": 1, "deprel": "obj"},
            {"id": 3, "text": "سببا", "lemma": "سبب", "upos": "NOUN", "feats": "Case=Acc", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_sababan, enabled=("hal",)), [])

        # 2d. Shilah mawshul (فيما أعلم / كما ترى)
        w_shilah1 = [
            {"id": 1, "text": "قال", "lemma": "قال", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "فيما", "lemma": "فيما", "upos": "SCONJ", "head": 3, "deprel": "mark"},
            {"id": 3, "text": "أعلم", "lemma": "علم", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_shilah1, enabled=("hal",)), [])

        w_shilah2 = [
            {"id": 1, "text": "حصل", "lemma": "حصل", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "ك", "lemma": "ك", "upos": "ADP", "head": 3, "deprel": "case"},
            {"id": 3, "text": "ما", "lemma": "ما", "upos": "DET", "head": 1, "deprel": "obl"},
            {"id": 4, "text": "ترى", "lemma": "رأى", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_shilah2, enabled=("hal",)), [])

        # 2e. Genuine hal constructions must pass
        w_waw_hal = [
            {"id": 1, "text": "جاء", "lemma": "جاء", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 1, "deprel": "nsubj"},
            {"id": 3, "text": "و", "lemma": "و", "upos": "CCONJ", "head": 5, "deprel": "cc"},
            {"id": 4, "text": "هو", "lemma": "هو", "upos": "PRON", "head": 5, "deprel": "nsubj"},
            {"id": 5, "text": "يضحك", "lemma": "ضحك", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_waw_hal, enabled=("hal",))[0]["subtype"], "waw_al_hal")

        w_hal_clause = [
            {"id": 1, "text": "جاء", "lemma": "جاء", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 1, "deprel": "nsubj"},
            {"id": 3, "text": "يضحك", "lemma": "ضحك", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_hal_clause, enabled=("hal",))[0]["subtype"], "hal_clause")

        # --- 3. ISM_SYART & ISTITHNA ---
        # 3a. Ism mawshul & istifham must NOT trigger ism_syart
        w_mawshul = [
            {"id": 1, "text": "رأيت", "lemma": "رأى", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "من", "lemma": "من", "upos": "DET", "head": 3, "deprel": "nsubj"},
            {"id": 3, "text": "جاء", "lemma": "جاء", "upos": "VERB", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_mawshul, enabled=("syart",)), [])

        w_istifham = [
            {"id": 1, "text": "من", "lemma": "من", "upos": "PRON", "head": 2, "deprel": "nsubj"},
            {"id": 2, "text": "قال", "lemma": "قال", "upos": "VERB", "head": 3, "deprel": "advcl"},
            {"id": 3, "text": "يكون", "lemma": "كان", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 4, "text": "؟", "lemma": "؟", "upos": "PUNCT", "head": 3, "deprel": "punct"},
        ]
        self.assertEqual(detect(w_istifham, enabled=("syart",)), [])

        # 3b. Genuine 2-verb ism_syart must pass
        w_ism_syart_ok = [
            {"id": 1, "text": "من", "lemma": "من", "upos": "DET", "head": 2, "deprel": "nsubj"},
            {"id": 2, "text": "يجتهد", "lemma": "اجتهد", "upos": "VERB", "head": 3, "deprel": "advcl"},
            {"id": 3, "text": "ينجح", "lemma": "نجح", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_ism_syart_ok, enabled=("syart",))[0]["subtype"], "ism_syart")

        # 3c. Istithna excludes وإلا فلا and غير مرة / غير قليل / غير بعيد
        w_wa_illa_fala = [
            {"id": 1, "text": "و", "lemma": "و", "upos": "CCONJ", "head": 2, "deprel": "cc"},
            {"id": 2, "text": "إلا", "lemma": "إلا", "upos": "PART", "head": 3, "deprel": "mark"},
            {"id": 3, "text": "فلا", "lemma": "لا", "upos": "PART", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(detect(w_wa_illa_fala, enabled=("istithna",)), [])

        for noun_next in ("مرة", "قليل", "بعيد"):
            w_ghair_colloc = [
                {"id": 1, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
                {"id": 2, "text": "ذلك", "lemma": "ذلك", "upos": "DET", "head": 1, "deprel": "obj"},
                {"id": 3, "text": "غير", "lemma": "غير", "upos": "NOUN", "head": 1, "deprel": "obj"},
                {"id": 4, "text": noun_next, "lemma": noun_next, "upos": "NOUN", "head": 3, "deprel": "nmod"},
            ]
            self.assertEqual(detect(w_ghair_colloc, enabled=("istithna",)), [], msg=noun_next)

    def test_nahwu_skip_frontmatter_default_and_toggle(self):
        """skip_frontmatter defaults to True and filters leading cover/copyright/editor pages."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            records = [
                {
                    "book_id": "b1",
                    "book_title": "كتاب النحو",
                    "page": 1,
                    "text": "الكتاب: كتاب النحو\nالمؤلف: سيبويه\nالناشر: دار الكتب\nجميع الحقوق محفوظة.",
                },
                {
                    "book_id": "b1",
                    "book_title": "كتاب النحو",
                    "page": 2,
                    "text": "مقدمة المحقق في وصف النسخ ومنهج التحقيق.",
                },
                {
                    "book_id": "b1",
                    "book_title": "كتاب النحو",
                    "page": 3,
                    "text": "ذهب زيد إلى المسجد.",
                },
            ]
            in_dir = tmp / "in"
            in_dir.mkdir(parents=True, exist_ok=True)
            (in_dir / "book.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

            sents_default = lab_nahwu_syntax_profiler.load_corpus_sentences(in_dir)
            self.assertEqual(len(sents_default), 1)
            self.assertIn("ذهب زيد", sents_default[0]["text"])

            sents_all = lab_nahwu_syntax_profiler.load_corpus_sentences(in_dir, skip_frontmatter=False)
            self.assertGreater(len(sents_all), 1)

            ctx, _ = _make_ctx(tmp, "lab_nahwu_syntax_profiler", {"max_sentences_per_book": 50})
            (ctx.input_dir / "book.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

            def fake_parse(sents, _bs, _sd):
                return [
                    {
                        **s,
                        "words": [
                            {"id": 1, "text": "ذهب", "lemma": "ذهب", "upos": "VERB", "head": 0, "deprel": "root"},
                            {"id": 2, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 1, "deprel": "nsubj"},
                        ],
                    }
                    for s in sents
                ]

            lab_nahwu_syntax_profiler.run(ctx, parse_fn=fake_parse)
            summary = json.loads((ctx.output_dir / "syntax_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["skip_frontmatter"])
            self.assertEqual(summary["total_sentences_parsed"], 1)


if __name__ == "__main__":
    unittest.main()
