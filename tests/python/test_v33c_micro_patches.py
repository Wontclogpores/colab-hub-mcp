"""Unit tests for Mikro-Patch V3.3C (Meja E, Meja F, Meja H, and Obsidian Vault)."""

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
for p in (ROOT / "recipes", ROOT / "runner"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import lab_balaghah_rhetoric
import lab_comparative_semitic
import lab_diachronic_lexicon
import obsidian_semantics
from obsidian_ingest import SectionRecord


class TestV33CMejaEAutoLeafFallback(unittest.TestCase):
    def _make_fake_hdbscan(self, *, leaf_splits: bool = True):
        calls = []

        class FakeHDBSCAN:
            def __init__(self, **kwargs):
                self.method = kwargs.get("cluster_selection_method", "eom")
                self.mcs = kwargs.get("min_cluster_size", 5)
                calls.append((self.method, self.mcs))

            def fit_predict(self, coords):
                n = len(coords)
                if self.method == "eom":
                    # Single-cluster collapse (< 2 valid clusters)
                    return np.zeros(n, dtype=np.int32)
                if leaf_splits:
                    out = np.zeros(n, dtype=np.int32)
                    out[n // 2 :] = 1
                    return out
                return np.zeros(n, dtype=np.int32)

        return SimpleNamespace(HDBSCAN=FakeHDBSCAN), calls

    def test_auto_mode_triggers_leaf_fallback_and_sets_reason(self) -> None:
        rng = np.random.default_rng(7)
        a = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (30, 1)) + rng.normal(0, 0.02, (30, 4)).astype(np.float32)
        b = np.tile(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (30, 1)) + rng.normal(0, 0.02, (30, 4)).astype(np.float32)
        embs = np.vstack([a, b])

        fake_mod, calls = self._make_fake_hdbscan(leaf_splits=True)
        with mock.patch.dict(sys.modules, {"hdbscan": fake_mod}):
            _, labels, meta = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="auto",
            )

        self.assertEqual(meta["hdbscan_method_used"], "leaf_fallback")
        self.assertEqual(meta["cluster_selection_method"], "leaf_fallback")
        self.assertEqual(meta["fallback_reason"], "eom_single_cluster_collapse")
        self.assertGreaterEqual(len({int(x) for x in labels if int(x) >= 0}), 2)
        self.assertTrue(any(m == "eom" for m, _ in calls))
        self.assertTrue(any(m == "leaf" for m, _ in calls))

    def test_auto_mode_records_leaf_fallback_even_when_leaf_single_sense(self) -> None:
        rng = np.random.default_rng(11)
        embs = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (50, 1)) + rng.normal(0, 0.01, (50, 4)).astype(np.float32)

        fake_mod, calls = self._make_fake_hdbscan(leaf_splits=False)
        with mock.patch.dict(sys.modules, {"hdbscan": fake_mod}):
            _, _, meta = lab_diachronic_lexicon.reduce_and_cluster_senses(
                embs,
                min_cluster_size=5,
                use_umap=False,
                use_hdbscan=True,
                cluster_selection_method="auto",
            )

        self.assertEqual(meta["hdbscan_method_used"], "leaf_fallback")
        self.assertEqual(meta["fallback_reason"], "eom_single_cluster_collapse")
        self.assertTrue(any(m == "leaf" for m, _ in calls))

    def test_drift_metrics_json_contains_leaf_fallback_and_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            inp = tmp_path / "input"
            out = tmp_path / "output"
            cache = tmp_path / "cache"
            inp.mkdir()
            out.mkdir()
            cache.mkdir()

            records = []
            for i in range(44):
                cent = 4 if i < 22 else 7
                records.append(
                    {
                        "book_id": f"b{cent}",
                        "book_title": f"كتاب {cent}",
                        "author": f"مؤلف {cent}",
                        "death_ah": 350 if cent == 4 else 650,
                        "page": i + 1,
                        "text": f"هذا كلام في المجاز والبلاغة العربية رقم {i}.",
                    }
                )
            (inp / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records),
                encoding="utf-8",
            )

            def fake_extract(occ_list, model_name, cache_dir):
                n = len(occ_list)
                arr = np.zeros((n, 8), dtype=np.float32)
                arr[: n // 2, 0] = 1.0
                arr[n // 2 :, 1] = 1.0
                return arr

            ctx = SimpleNamespace(
                input_dir=inp,
                output_dir=out,
                cache_dir=cache,
                params={
                    "target_terms": ["مجاز"],
                    "group_by": "century",
                    "cluster_selection_method": "auto",
                    "min_cluster_size": 5,
                },
                tokens={},
                cache_hf_to_drive=False,
                drive_io=None,
                report_progress=lambda *a, **kw: None,
            )

            fake_mod, _ = self._make_fake_hdbscan(leaf_splits=True)
            with (
                mock.patch.dict(sys.modules, {"hdbscan": fake_mod}),
                mock.patch.object(lab_diachronic_lexicon, "_load_inprocess_camel_tools", return_value=(None, None)),
                mock.patch.object(lab_diachronic_lexicon, "_render_diachronic_chart", return_value=None),
                mock.patch.object(lab_diachronic_lexicon, "render_report_pdf", return_value=None),
            ):
                lab_diachronic_lexicon.run(ctx, extract_fn=fake_extract, root_analyzer=lambda t: None)

            payload = json.loads((out / "drift_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["cluster_selection_method"], "auto")
            term_m = payload["terms"][0]
            self.assertEqual(term_m["hdbscan_method_used"], "leaf_fallback")
            self.assertEqual(term_m["fallback_reason"], "eom_single_cluster_collapse")
            self.assertEqual(term_m["clustering_meta"]["hdbscan_method_used"], "leaf_fallback")
            self.assertEqual(term_m["clustering_meta"]["fallback_reason"], "eom_single_cluster_collapse")


class TestV33CMejaFBalaghahGuards(unittest.TestCase):
    def test_jinas_tamm_rejects_normalized_identical_repetitions(self) -> None:
        no_camel = lambda toks: [{"lemma": "", "root": ""} for _ in toks]
        for text in (
            "لَقِيَ الرجلُ أخاه كما لَقَي الصاحبُ صاحبه.",
            "عبدوا إِلَهَ السماء ولا إَلَهٍ غيره.",
        ):
            res = lab_balaghah_rhetoric.detect_jinas(text, morph_analyzer=no_camel)
            self.assertEqual(res["jinas_tamm_count"], 0, msg=f"Unexpected jinas_tamm for: {text} -> {res['tamm_examples']}")

        # Curated definite/indefinite homonym with distinct normalized forms still accepted
        res_ok = lab_balaghah_rhetoric.detect_jinas(
            "ويوم تقوم الساعة يقسم المجرمون ما لبثوا غير ساعة.",
            morph_analyzer=no_camel,
        )
        self.assertGreaterEqual(res_ok["jinas_tamm_count"], 1)

    def test_tasybih_contradictions_and_metadesc_rejected(self) -> None:
        items = [
            # 1. تشبيه بليغ with explicit adat كالشمس AND explanation claiming حذفت أداة التشبيه -> DROP
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه بليغ",
                "phrase": "وجهه كالشمس المشرقة",
                "tenor_mushabbah": "وجهه",
                "vehicle_mushabbah_bih": "الشمس",
                "explanation": "تشبيه بليغ حذفت أداة التشبيه للمبالغة في الإشراق.",
            },
            # 2. تشبيه بليغ with كالنقس AND explanation NOT claiming deleted adat -> RECLASSIFY to تشبيه مرسل
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه بليغ",
                "phrase": "خطه كالنقس على الورق",
                "tenor_mushabbah": "خطه",
                "vehicle_mushabbah_bih": "النقس",
                "explanation": "تشبيه صريح لوضوح الخط وسواده بالنقس على الورق.",
            },
            # 3. تشبيه مرسل with explanation containing حُذفت فيه أداة التشبيه (زيد أسد) -> DROP
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه مرسل",
                "phrase": "زيد أسد في الشجاعة",
                "tenor_mushabbah": "زيد",
                "vehicle_mushabbah_bih": "الأسد",
                "explanation": "تشبيه بليغ حُذفت فيه أداة التشبيه للمبالغة.",
            },
            # 4. تشبيه مرسل with explanation containing حذفت أداة التشبيه (ماء على الرضراض) -> DROP
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه مرسل",
                "phrase": "ماء على الرضراض يجري صافيا",
                "tenor_mushabbah": "الشعر",
                "vehicle_mushabbah_bih": "الماء",
                "explanation": "تشبيه مرسل حذفت أداة التشبيه فيه لإظهار الصفاء.",
            },
            # 5. Analytical meta-description phrase: تشبيه الثريا بالعنقود -> DROP
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه مرسل",
                "phrase": "تشبيه الثريا بالعنقود",
                "tenor_mushabbah": "الثريا",
                "vehicle_mushabbah_bih": "العنقود",
                "explanation": "تشبيه للثريا بعنقود العنب المتدلي في السماء.",
            },
            # 6. Analytical meta-description phrase: جعل ما ليس بـ ... -> DROP
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "جعل ما ليس بمرئي مرئيا في الذهن",
                "tenor_mushabbah": "المعنى",
                "vehicle_mushabbah_bih": "المرئي",
                "explanation": "استعارة مكنية تجعل المعنى المجرد كالشيء المرئي.",
            },
        ]

        kept, counts = lab_balaghah_rhetoric.postprocess_majaz_items(items)
        self.assertEqual(len(kept), 1, msg=f"Expected only item #2 reclassified, got: {kept}")
        self.assertEqual(kept[0]["phrase"], "خطه كالنقس على الورق")
        self.assertEqual(kept[0]["subtype"], "تشبيه مرسل")
        self.assertGreaterEqual(counts["device_explanation_dropped_count"], 3)
        self.assertGreaterEqual(counts["non_majaz_filtered_count"], 2)

    def test_prompt_abstains_majaz_mursal_aqli_and_removes_fewshot_leak(self) -> None:
        prompt = lab_balaghah_rhetoric.MAJAZ_SYSTEM_PROMPT
        self.assertNotIn("وجه مقنّع", prompt)
        self.assertNotIn("وجه مقنع", prompt)
        self.assertIn("مجاز مرسل", prompt)
        self.assertIn("مجاز عقلي", prompt)
        self.assertIn("واسأل القرية", prompt)
        self.assertIn("جلّت يده", prompt)
        self.assertIn("يطؤهم الطريق", prompt)


class TestV33CMejaHProklitikaGuards(unittest.TestCase):
    def test_waw_mudhaaf_and_li_masdar_aa_guards(self) -> None:
        # وقل -> قلل (never permutation وقل)
        root_waqalla = lab_comparative_semitic.extract_arabic_root(
            "وقل",
            extra_valid_roots={"قول", "وقل", "قلو", "ولق", "لقو", "لوق"},
            use_camel=False,
        )
        self.assertEqual(root_waqalla, "قلل")

        # لبقاء -> بقي (never permutation لبق)
        root_libaqa = lab_comparative_semitic.extract_arabic_root(
            "لبقاء",
            extra_valid_roots={"قلب", "قبل", "لقب", "لبق", "بقل", "بلق"},
            use_camel=False,
        )
        self.assertEqual(root_libaqa, "بقي")

        # Definite noun الوقل still maps to وقل, and common و-initial roots وجد/وعد stay intact
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("الوقل", use_camel=False), "وقل")
        self.assertEqual(
            lab_comparative_semitic.extract_arabic_root("وجد", extra_valid_roots={"وجد"}, use_camel=False),
            "وجد",
        )
        self.assertEqual(
            lab_comparative_semitic.extract_arabic_root("وعد", extra_valid_roots={"وعد"}, use_camel=False),
            "وعد",
        )


class TestV33CVaultJarrDhamirStopwords(unittest.TestCase):
    def test_all_jarr_dhamir_filtered_from_theme_labels(self) -> None:
        jarr_dhamir_words = [
            "لكم", "لهم", "لنا", "له", "لها",
            "عليهم", "عليكم", "علينا",
            "فيهم", "فيكم", "فينا",
            "منهم", "منكم", "منا",
            "بهم", "بكم", "بنا",
            "إليهم", "إليكم", "إلينا",
        ]
        for tok in jarr_dhamir_words:
            self.assertTrue(
                obsidian_semantics._is_stopword_token(tok),
                msg=f"Expected jarr+dhamir token '{tok}' to be filtered as stopword",
            )

        # Ensure cluster_sections_into_themes does not pick لكم or any jarr+dhamir in theme labels
        repeated_noise = " ".join(jarr_dhamir_words * 10)
        sections = [
            SectionRecord(
                section_uid=f"s{i}",
                book_slug="kitab_a",
                book_title="كتاب البلاغة",
                author="الجرجاني",
                source_type="jsonl",
                section_index=i,
                section_title=f"باب {i}",
                text=f"{repeated_noise} الاستعارة والمجاز والكناية في النظم العربي.",
                citations=[f"ص {i + 1}"],
                content_sha256=f"sha_{i}",
            )
            for i in range(4)
        ]
        embs = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.99, 0.01, 0.0],
                [0.0, 1.0, 0.0],
                [0.01, 0.99, 0.0],
            ],
            dtype=np.float32,
        )
        themes = obsidian_semantics.cluster_sections_into_themes(sections, embs, num_themes=2)
        for th in themes:
            for tok in jarr_dhamir_words:
                self.assertNotIn(tok, th.label.split(), msg=f"Stopword '{tok}' leaked into theme label: {th.label}")


class TestV33CMajazPlaceholderAndWawDedup(unittest.TestCase):
    def test_placeholder_vehicle_rejected_and_waw_prefix_deduped(self) -> None:
        items = [
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "في الرَّجل قد آتاه الله الشَّرف والمال",
                "tenor_mushabbah": "الشرف والمال",
                "vehicle_mushabbah_bih": "الشيء المحذوف (محذوف)",
                "explanation": "استعارة مكنية شُبّه فيها الشرف والمال بشيء محذوف ورُمز له بشيء من لوازمه.",
                "confidence": 0.9,
            },
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "والثاني واش يسعى للقطع بين المحبين",
                "tenor_mushabbah": "الواشي الثاني",
                "vehicle_mushabbah_bih": "الشخص الذي يقطع بين المحبين (محذوف)",
                "explanation": "استعارة مكنية شُبّه فيه الواشي الثاني بمن يسعى للقطع بين المحبين.",
                "confidence": 0.85,
            },
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "تثمر من مودّة مولاي الشيخ الجليل",
                "tenor_mushabbah": "مودة مولاي الشيخ الجليل",
                "vehicle_mushabbah_bih": "الشجر (محذوف)",
                "explanation": "استعارة مكنية شُبّهت فيها المودة بشجر يثمر وحُذف المشبه به ورُمز له بالتثمر.",
                "confidence": 0.82,
            },
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "وتثمر من مودّة مولاي الشيخ الجليل",
                "tenor_mushabbah": "مودة مولاي الشيخ الجليل",
                "vehicle_mushabbah_bih": "الشجر (محذوف)",
                "explanation": "استعارة مكنية شُبّهت فيها المودة بشجر يثمر وحُذف المشبه به ورُمز له بالتثمر.",
                "confidence": 0.95,
            },
        ]
        kept, counts = lab_balaghah_rhetoric.postprocess_majaz_items(items)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["confidence"], 0.95)
        self.assertEqual(counts["non_majaz_filtered_count"], 2)
        self.assertEqual(counts["deduped_phrase_count"], 1)


if __name__ == "__main__":
    unittest.main()
