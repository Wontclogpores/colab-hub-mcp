"""Unit tests for Patch V3.3B — Phase 3B Audit Fixes (Meja F, Meja G, Meja H & Obsidian Vault)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
for p in (str(ROOT_DIR), str(ROOT_DIR / "runner"), str(ROOT_DIR / "recipes"), str(ROOT_DIR / "runner" / "workers")):
    if p not in sys.path:
        sys.path.insert(0, p)

import lab_balaghah_rhetoric  # noqa: E402
import lab_comparative_semitic  # noqa: E402
import lab_nahwu_syntax_profiler  # noqa: E402
import obsidian_semantics  # noqa: E402
import reporting  # noqa: E402
import vllm_batch_worker  # noqa: E402
from obsidian_ingest import SectionRecord  # noqa: E402


class TestV33BMejaFBalaghah(unittest.TestCase):
    def test_cyrillic_and_persian_leaks_rejected(self):
        items = [
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "الغрубة عن الوطن",
                "explanation": "استعارة مكنية جميلة في وصف البعد عن الأهل والديار.",
            },
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه بليغ",
                "phrase": "ماء صافٍ كالبلور",
                "explanation": "تشبيه بليغ يشبه الماء الصافي بقولهم الغрубة في النثر.",
            },
            {
                "majaz_type": "kinayah",
                "subtype": "كناية عن صفة",
                "phrase": "آب است في الكأس",
                "explanation": "كناية عن صفاء الماء وبرودته الشديدة في الإناء.",
            },
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة تصريحية",
                "phrase": "شرب نبيذ القوم",
                "explanation": "استعارة تصريحية في وصف الشراب العتيق.",
            },
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "هواء سرد في الشتاء",
                "explanation": "استعارة مكنية في وصف شدة البرد القارس.",
            },
        ]
        kept, counts = lab_balaghah_rhetoric.postprocess_majaz_items(items)
        self.assertEqual(kept, [])
        self.assertEqual(counts["language_leak_filtered_count"], 5)

        # Also verify worker-side leak detector catches Cyrillic and Persian word markers
        self.assertTrue(
            vllm_batch_worker.has_language_leak_in_parsed(
                {"has_majaz": True, "items": [{"majaz_type": "istiarah", "phrase": "الغрубة", "explanation": "شرح طويل"}]}
            )
        )
        self.assertTrue(
            vllm_batch_worker.has_language_leak_in_parsed(
                {"has_majaz": True, "items": [{"majaz_type": "kinayah", "phrase": "آب است", "explanation": "شرح طويل"}]}
            )
        )

    def test_device_subtype_explanation_consistency_and_schema(self):
        enum_vals = lab_balaghah_rhetoric.MAJAZ_JSON_SCHEMA["properties"]["items"]["items"]["properties"]["majaz_type"]["enum"]
        self.assertEqual(enum_vals, ["istiarah", "tasybih", "kinayah"])

        items = [
            # Contradiction: tasybih with explicit simile particle + explanation calls it استعارة مكنية -> MUST drop
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه مرسل",
                "phrase": "وجهه كالبدر المنير",
                "explanation": "استعارة مكنية شُبّه فيها الوجه بالبدر المنير.",
            },
            # Contradiction: tasybih mentioning both تشبيه and استعارة مكنية -> MUST drop
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه مرسل",
                "phrase": "نطق الحال بالخبر",
                "explanation": "تشبيه ضمني وهو استعارة مكنية شُبّه فيها الحال بإنسان.",
            },
            # Contradiction: kinayah using tasybih pattern -> MUST drop
            {
                "majaz_type": "kinayah",
                "subtype": "كناية عن صفة",
                "phrase": "العلم نور يهدي الحائر",
                "explanation": "كناية حيث شبّه العلم بالنور الساطع في الهداية.",
            },
            # Out-of-schema majaz_mursal -> MUST drop
            {
                "majaz_type": "majaz_mursal",
                "subtype": "علاقة الجزئية",
                "phrase": "أرسل القائد عيونه في المدينة",
                "explanation": "مجاز مرسل علاقته الجزئية حيث أطلق العين وأراد الجاسوس.",
            },
            # Reclassify تشبيه مرسل -> تشبيه بليغ when explanation says دون أداة
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه مرسل",
                "phrase": "العلم نور في الصدور",
                "explanation": "تشبيه بليغ جمع بين المشبه والمشبه به دون الحاجة لأداة تشبيه.",
            },
        ]
        kept, counts = lab_balaghah_rhetoric.postprocess_majaz_items(items)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["majaz_type"], "tasybih")
        self.assertEqual(kept[0]["subtype"], "تشبيه بليغ")
        self.assertGreaterEqual(counts["device_explanation_dropped_count"], 4)
        self.assertGreaterEqual(counts["device_explanation_reclassified_count"], 1)

    def test_non_majaz_nahwu_biblio_and_metalanguage_rejected(self):
        items = [
            {
                "majaz_type": "kinayah",
                "subtype": "كناية عن صفة",
                "phrase": "زيد منطلق إلى السوق",
                "explanation": "كناية عن حركة زيد وسرعته في الذهاب.",
            },
            {
                "majaz_type": "kinayah",
                "subtype": "كناية عن صفة",
                "phrase": "هو زيد عالم وأفضل من عمرو",
                "explanation": "كناية عن التفضيل العلمي بين الشخصين.",
            },
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "مجلة الأزهر عدد ربيع الأول ١٣٦٠ هـ المرجع المذكور",
                "explanation": "استعارة مكنية في ذكر المرجع الببليوغرافي.",
            },
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "الاستعارة هي استعمال اللفظ في غير ما وضع له",
                "explanation": "استعارة مكنية تشرح معنى المجاز اللغوي.",
            },
        ]
        kept, counts = lab_balaghah_rhetoric.postprocess_majaz_items(items)
        self.assertEqual(kept, [])
        self.assertEqual(counts["non_majaz_filtered_count"], 4)

    def test_deterministic_jinas_tibaq_and_muqabalah_fp_guards(self):
        # jinas_tamm FPs: العين/عين, داره/دار, ضَرْبَ/ضُرِبَ
        for fp_text in (
            "نظرت إلى العين فدمعت عين الشاعر.",
            "دخل داره ثم خرج من دار واسعة.",
            "ضَرْبَ الرجلُ الكرةَ كما ضُرِبَ المثلُ.",
        ):
            res = lab_balaghah_rhetoric.detect_jinas(fp_text, morph_analyzer=lambda toks: [{"lemma": "", "root": ""} for _ in toks])
            self.assertEqual(res["jinas_tamm_count"], 0, f"Expected 0 jinas_tamm for: {fp_text}")

        # jinas_naqis FPs: ضرب/العرب, اهل/الابل, اقل/العقل, تلالا/التلالؤ
        for fp_text in (
            "ضرب العرب الأمثال في الشجاعة.",
            "أهل البادية يعتنون بالإبل في الصحراء.",
            "أقل الناس حظاً من فاته العقل السليم.",
            "تلالا النجم وزاد التلالؤ في السماء.",
        ):
            res = lab_balaghah_rhetoric.detect_jinas(fp_text, morph_analyzer=lambda toks: [{"lemma": "", "root": ""} for _ in toks])
            self.assertEqual(res["jinas_naqis_count"], 0, f"Expected 0 jinas_naqis for: {fp_text}")

        # jinas_qalb FPs: ادراكك/كادراك, ادعاه/وباعدها
        for fp_text in (
            "إن إدراكك للحق كإدراك العالم البصير.",
            "ادعاه الرجل وباعدها عن القوم.",
        ):
            res = lab_balaghah_rhetoric.detect_jinas(fp_text, morph_analyzer=lambda toks: [{"lemma": "", "root": ""} for _ in toks])
            qalb_hits = [h for h in res["naqis_examples"] if h["subtype"] == "jinas_qalb"]
            self.assertEqual(qalb_hits, [], f"Expected 0 jinas_qalb for: {fp_text}")

        # tibaq_ijab FPs: تأوّل<->آخر and جمع<->خروج
        res_tawwal = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah("تأوّل الفقيه النص على وجه آخر.")
        self.assertEqual(res_tawwal["tibaq_count"], 0)
        res_jam = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah("ذكر جمع الروايات قبل خروج القوم.")
        self.assertEqual(res_jam["tibaq_count"], 0)

        # muqabalah overlapping token FP: قريب<->بعيد ; بعيد<->غير بعيد
        res_muq = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah("الأمر قريب وليس بعيد بل غير بعيد.")
        self.assertEqual(res_muq["muqabalah_count"], 0)


class TestV33BMejaGNahwu(unittest.TestCase):
    def test_hal_and_istithna_fp_guards_preserve_syart_and_taqdim(self):
        # 1. سيبويه -> يبوي split
        sibawayh_words = [
            {"id": 1, "text": "قال", "lemma": "قال", "upos": "VERB", "head": 0, "deprel": "root", "start_char": 0, "end_char": 3},
            {"id": 2, "text": "س", "lemma": "س", "upos": "AUX", "head": 3, "deprel": "aux", "start_char": 4, "end_char": 10},
            {"id": 3, "text": "يبوي", "lemma": "يبوي", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl", "start_char": 4, "end_char": 10},
            {"id": 4, "text": "ه", "lemma": "هو", "upos": "PRON", "head": 3, "deprel": "obj", "start_char": 4, "end_char": 10},
        ]
        self.assertFalse(any(h["type"] == "hal" for h in lab_nahwu_syntax_profiler.detect_constructions(sibawayh_words)))

        # 2. فكيف يستقيم
        kayfa_words = [
            {"id": 1, "text": "قلنا", "lemma": "قال", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "فكيف", "lemma": "كيف", "upos": "ADV", "head": 3, "deprel": "advmod"},
            {"id": 3, "text": "يستقيم", "lemma": "استقام", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertFalse(any(h["type"] == "hal" for h in lab_nahwu_syntax_profiler.detect_constructions(kayfa_words)))

        # 3. وأما ... فقد أوضحنا
        amma_words = [
            {"id": 1, "text": "وأما", "lemma": "أما", "upos": "CCONJ", "head": 2, "deprel": "cc"},
            {"id": 2, "text": "المسألة", "lemma": "مسألة", "upos": "NOUN", "head": 0, "deprel": "root"},
            {"id": 3, "text": "فقد", "lemma": "فقد", "upos": "PART", "head": 4, "deprel": "advmod"},
            {"id": 4, "text": "أوضحنا", "lemma": "أوضح", "upos": "VERB", "feats": "Aspect=Imp", "head": 2, "deprel": "advcl"},
        ]
        self.assertFalse(any(h["type"] == "hal" for h in lab_nahwu_syntax_profiler.detect_constructions(amma_words)))

        # 4. أي تكلم (jumlah tafsiriyyah)
        ay_words = [
            {"id": 1, "text": "نطق", "lemma": "نطق", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "أي", "lemma": "أي", "upos": "CCONJ", "head": 3, "deprel": "cc"},
            {"id": 3, "text": "يتكلم", "lemma": "تكلم", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertFalse(any(h["type"] == "hal" for h in lab_nahwu_syntax_profiler.detect_constructions(ay_words)))

        # 5. ما كان وضع في الأصل مختلفا -> distant khabar كان
        kana_words = [
            {"id": 1, "text": "ما", "lemma": "ما", "upos": "PART", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "كان", "lemma": "كان", "upos": "AUX", "head": 3, "deprel": "aux"},
            {"id": 3, "text": "وضع", "lemma": "وضع", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 4, "text": "في", "lemma": "في", "upos": "ADP", "head": 5, "deprel": "case"},
            {"id": 5, "text": "الأصل", "lemma": "أصل", "upos": "NOUN", "head": 3, "deprel": "obl"},
            {"id": 6, "text": "مختلفا", "lemma": "مختلف", "upos": "ADJ", "feats": "Case=Acc", "head": 3, "deprel": "xcomp"},
        ]
        self.assertFalse(any(h["type"] == "hal" for h in lab_nahwu_syntax_profiler.detect_constructions(kana_words)))

        # 6. ثالثا (discourse enumerator)
        enum_words = [
            {"id": 1, "text": "نذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "ثالثا", "lemma": "ثالث", "upos": "ADJ", "feats": "Case=Acc", "head": 1, "deprel": "xcomp"},
        ]
        self.assertFalse(any(h["type"] == "hal" for h in lab_nahwu_syntax_profiler.detect_constructions(enum_words)))

        # 7. بغير حشو (istithna FP — both glued and split)
        bighair_glued = [
            {"id": 1, "text": "جاء", "lemma": "جاء", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "الكلام", "lemma": "كلام", "upos": "NOUN", "head": 1, "deprel": "nsubj"},
            {"id": 3, "text": "فصيحا", "lemma": "فصيح", "upos": "ADJ", "head": 1, "deprel": "advmod"},
            {"id": 4, "text": "بغير", "lemma": "غير", "upos": "NOUN", "head": 1, "deprel": "obj"},
            {"id": 5, "text": "حشو", "lemma": "حشو", "upos": "NOUN", "head": 4, "deprel": "nmod"},
        ]
        self.assertFalse(any(h["type"] == "istithna" for h in lab_nahwu_syntax_profiler.detect_constructions(bighair_glued)))

        # 8. Recall preserved for syart and taqdim
        syart_words = [
            {"id": 1, "text": "إن", "lemma": "إن", "upos": "SCONJ", "head": 2, "deprel": "mark"},
            {"id": 2, "text": "تجتهد", "lemma": "اجتهد", "upos": "VERB", "head": 3, "deprel": "advcl"},
            {"id": 3, "text": "تنجح", "lemma": "نجح", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertTrue(any(h["type"] == "syart" for h in lab_nahwu_syntax_profiler.detect_constructions(syart_words)))

        taqdim_words = [
            {"id": 1, "text": "إياك", "lemma": "إيا", "upos": "PRON", "head": 2, "deprel": "obj"},
            {"id": 2, "text": "نعبد", "lemma": "عبد", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertTrue(any(h["type"] == "taqdim" for h in lab_nahwu_syntax_profiler.detect_constructions(taqdim_words)))


class TestV33BMejaHSemitic(unittest.TestCase):
    def test_proclitic_stripping_blocks_4_false_permutations(self):
        extra_perms = {"وقل", "ولق", "لبق", "لعم"}
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("وقلّة", extra_valid_roots=extra_perms, use_camel=False), "قلل")
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("وألقى", extra_valid_roots=extra_perms, use_camel=False), "لقي")
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("لباقى", extra_valid_roots=extra_perms, use_camel=False), "بقي")
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("العم", extra_valid_roots=extra_perms, use_camel=False), "عمم")

    def test_curated_karam_nataq_and_ps_projection_isolation(self):
        langs = ("ar", "he", "syc", "gez", "akk", "uga")
        karam = lab_comparative_semitic.project_arabic_root_to_semitic("كرم", langs)
        self.assertEqual(karam["source"], "attested_lexicon")
        self.assertEqual(karam["forms"]["he"], "כרם")  # mem sofit ם, not כרמ
        self.assertEqual(karam["cognate_status"]["gez"], "unattested")
        self.assertEqual(karam["cognate_status"]["akk"], "unattested")

        nataq = lab_comparative_semitic.project_arabic_root_to_semitic("نطق", langs)
        self.assertEqual(nataq["source"], "attested_lexicon")
        for l in ("he", "syc", "gez", "akk", "uga"):
            self.assertEqual(nataq["cognate_status"][l], "unattested")

        # Synthetic uncurated root -> ps_projection MUST NOT pollute detected_sound_laws or mean_similarity
        proj_only = lab_comparative_semitic.project_arabic_root_to_semitic("ظفر", langs)
        self.assertEqual(proj_only["source"], "ps_projection")
        _rows_proj, summary_proj = lab_comparative_semitic.run_cognate_alignment([proj_only], langs)
        self.assertEqual(summary_proj["detected_sound_laws"], [])
        self.assertIsNone(summary_proj["mean_similarity"])
        self.assertEqual(summary_proj["projected_entries_count"], 1)

        # Combined attested + projected: sound laws and mean_similarity match attested-only
        att_entry = lab_comparative_semitic.project_arabic_root_to_semitic("ثور", langs)
        _, sum_att = lab_comparative_semitic.run_cognate_alignment([att_entry], langs)
        _, sum_mix = lab_comparative_semitic.run_cognate_alignment([att_entry, proj_only], langs)
        self.assertEqual(sum_mix["detected_sound_laws"], sum_att["detected_sound_laws"])
        self.assertEqual(sum_mix["mean_similarity"], sum_att["mean_similarity"])

    def test_pdf_ipa_glyph_fallback_and_render(self):
        sample_ipa = "PS *tˤ: ar /tˤ/ ↔ he /t/ (∅)"
        # Missing font / empty cmap falls back cleanly without blank gaps or raw unsupported chars
        sanitized = reporting.sanitize_pdf_ipa_text(sample_ipa, None)
        self.assertIn("<->", sanitized)
        self.assertNotIn("\u02e4", sanitized)
        self.assertNotIn("\u2194", sanitized)

        with tempfile.TemporaryDirectory() as td:
            pdf_path = Path(td) / "report.pdf"
            out = reporting.render_report_pdf(
                pdf_path,
                title="Meja H IPA Glyph Test",
                sections=[("Sound Laws", f"- {sample_ipa}\n- جذر كرم: ar /k.r.m/ ↔ he /k.r.m/")],
                rtl=True,
            )
            self.assertTrue(out.exists() and out.stat().st_size > 200)


class TestV33BObsidianVaultThemeLabels(unittest.TestCase):
    def test_stopwords_and_leading_waw_stripped_in_theme_labels(self):
        # Verify stopword & waw-stripping helpers directly
        self.assertTrue(obsidian_semantics._is_stopword_token("إلا"))
        self.assertTrue(obsidian_semantics._is_stopword_token("أنا"))
        self.assertEqual(obsidian_semantics._strip_leading_waw_conjunction("ومصطلح"), "مصطلح")
        self.assertEqual(obsidian_semantics._strip_leading_waw_conjunction("والتمام"), "التمام")
        # Root-initial و words must remain intact
        self.assertEqual(obsidian_semantics._strip_leading_waw_conjunction("وجود"), "وجود")

        # End-to-end cluster label generation
        sections = [
            SectionRecord(
                section_uid=f"b1_{i}",
                book_slug="kitab",
                book_title="كتاب البلاغة",
                author="المؤلف",
                source_type="markdown",
                section_index=i,
                section_title=f"باب {i}",
                citations=[f"ص {i + 1}"],
                text="إلا أنا إلا أنا ومصطلح والتمام ومصطلح والتمام البلاغة العربية " * 5,
                content_sha256=f"sha_{i}",
            )
            for i in range(4)
        ]
        embs = np.ones((4, 8), dtype=np.float32)
        clusters = obsidian_semantics.cluster_sections_into_themes(sections, embs, num_themes=1, min_cluster_size=2)
        self.assertEqual(len(clusters), 1)
        label = clusters[0].label
        tokens = [t.strip() for t in label.split("—")]
        self.assertNotIn("إلا", tokens)
        self.assertNotIn("أنا", tokens)
        self.assertFalse(any(t.startswith(("ومصطلح", "والتمام")) for t in tokens))
        self.assertTrue(any(t in ("مصطلح", "التمام") for t in tokens))


if __name__ == "__main__":
    unittest.main()
