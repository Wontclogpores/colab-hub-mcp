"""Regression test suite for Patch V3.2 (Meja F, H, G, E & Obsidian Vault Builder)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (
    str(REPO_ROOT),
    str(REPO_ROOT / "runner"),
    str(REPO_ROOT / "recipes"),
    str(REPO_ROOT / "runner" / "workers"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import lab_balaghah_rhetoric as meja_f  # noqa: E402
import lab_comparative_semitic as meja_h  # noqa: E402
import lab_diachronic_lexicon as meja_e  # noqa: E402
import lab_nahwu_syntax_profiler as meja_g  # noqa: E402
import obsidian_ingest  # noqa: E402
import obsidian_render  # noqa: E402
import obsidian_semantics  # noqa: E402
import reporting  # noqa: E402
import vllm_batch_worker as vbw  # noqa: E402

_HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class TestPaket1MejaF(unittest.TestCase):
    def test_no_unilateral_istiarah_to_tasybih_overwrite_and_short_explanation_rejected(self) -> None:
        page_text = (
            "كشف لك قناع المعنى، كأن شعره حلل منشورة، شعر كبعر الكبش، "
            "وكان نور اليقين يضيء القلوب."
        )
        items = [
            # Valid istiarah where both words happen to appear in tenor/vehicle -> MUST STAY istiarah
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "كشف لك قناع المعنى",
                "tenor_mushabbah": "المعنى",
                "vehicle_mushabbah_bih": "قناع",
                "explanation": "استعارة مكنية شبه فيها المعنى بإنسان مقنع وحذف المشبه به.",
                "confidence": 0.92,
            },
            # Explicit adat tasybih (كأن) with matching tasybih explanation -> MUST be تشبيه مرسل (not تشبيه بليغ)
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة",
                "phrase": "كأن شعره حلل منشورة",
                "tenor_mushabbah": "شعره",
                "vehicle_mushabbah_bih": "حلل منشورة",
                "explanation": "تشبيه صريح لشعره بالحلل المنشورة باستعمال أداة التشبيه كأن.",
                "confidence": 0.90,
            },
            # Explicit adat tasybih (كبعر) but explanation contradicts by claiming istiarah only -> MUST BE DROPPED
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "شعر كبعر الكبش",
                "tenor_mushabbah": "شعر",
                "vehicle_mushabbah_bih": "بعر الكبش",
                "explanation": "استعارة مكنية في وصف الشعر بخشونة البعر.",
                "confidence": 0.85,
            },
            # Short / empty explanation (":") -> MUST BE REJECTED
            {
                "majaz_type": "tasybih",
                "subtype": "تشبيه بليغ",
                "phrase": "نور اليقين",
                "tenor_mushabbah": "اليقين",
                "vehicle_mushabbah_bih": "النور",
                "explanation": ":",
                "confidence": 0.80,
            },
        ]
        cleaned, counts = meja_f.postprocess_majaz_items(items, page_text=page_text)
        self.assertEqual(len(cleaned), 2)
        by_phrase = {it["phrase"]: it for it in cleaned}
        self.assertEqual(by_phrase["كشف لك قناع المعنى"]["majaz_type"], "istiarah")
        self.assertEqual(by_phrase["كأن شعره حلل منشورة"]["majaz_type"], "tasybih")
        self.assertEqual(by_phrase["كأن شعره حلل منشورة"]["subtype"], "تشبيه مرسل")
        self.assertNotIn("شعر كبعر الكبش", by_phrase)
        self.assertNotIn("نور اليقين", by_phrase)
        self.assertGreaterEqual(counts["device_explanation_dropped_count"], 1)
        self.assertGreaterEqual(counts["persian_or_short_filtered_count"], 1)

    def test_language_leak_checked_across_all_fields_and_prompt_hardened(self) -> None:
        page_text = "كان نور اليقين يضيء القلوب وكشف لك قناع المعنى."
        cjk_in_tenor = {
            "majaz_type": "tasybih",
            "subtype": "تشبيه بليغ",
            "phrase": "نور اليقين",
            "tenor_mushabbah": "اليقين 中文",
            "vehicle_mushabbah_bih": "النور",
            "explanation": "تشبيه بليغ لليقين بالنور في الهداية.",
        }
        persian_in_context = {
            "majaz_type": "istiarah",
            "subtype": "استعارة مكنية",
            "phrase": "كشف لك قناع المعنى",
            "context": "پنجره في النص",
            "explanation": "استعارة مكنية شبه فيها المعنى بذي قناع.",
        }
        cleaned, counts = meja_f.postprocess_majaz_items([cjk_in_tenor, persian_in_context], page_text=page_text)
        self.assertEqual(cleaned, [])
        self.assertEqual(counts["language_leak_filtered_count"], 2)

        # Worker-level check must also catch leaks in tenor_mushabbah / context / Persian chars
        self.assertTrue(vbw.has_language_leak_in_parsed({"has_majaz": True, "items": [cjk_in_tenor]}))
        self.assertTrue(vbw.has_language_leak_in_parsed({"has_majaz": True, "items": [persian_in_context]}))

        # System prompt includes V3.2 negative rules & examples
        self.assertIn("النجم واحد وجمع", meja_f.MAJAZ_SYSTEM_PROMPT)
        self.assertIn("المتوفى سنة", meja_f.MAJAZ_SYSTEM_PROMPT)
        self.assertIn("ميل زنكي بمستي", meja_f.MAJAZ_SYSTEM_PROMPT)
        self.assertIn("بايخست", meja_f.MAJAZ_SYSTEM_PROMPT)

    def test_jinas_naqis_rejects_isytiqaq_and_saj_rejects_ha_dhamir(self) -> None:
        # الممثلة / الماثلة share root م-ث-ل -> MUST be rejected from jinas_naqis
        res_jinas = meja_f.detect_jinas("وهذه الصورة الممثلة هي الحقيقة الماثلة أمام الناظر.", morph_analyzer=None)
        self.assertEqual(res_jinas["jinas_naqis_count"], 0)
        self.assertEqual(meja_f._extract_jinas_morph_stem("الممثلة"), meja_f._extract_jinas_morph_stem("الماثلة"))

        # Saj': same-root -ه (يفهمه / فهمه) and weak-vowel + -ه (يليه / يؤديه) -> MUST be rejected
        res_saj_root = meja_f.detect_saj("العاقل يتأمل الكلام حتى يفهمه، ثم يعمل بما قد فهمه.")
        self.assertEqual(res_saj_root["rhymed_clauses"], 0)

        res_saj_weak = meja_f.detect_saj("ينظر في الأمر وما يليه، ثم يقوم بالحق الذي يؤديه.")
        self.assertEqual(res_saj_weak["rhymed_clauses"], 0)


class TestPaket2MejaH(unittest.TestCase):
    def test_proclitic_stripping_prevents_false_root_permutations(self) -> None:
        # وقولا / وقال / بقوله MUST map to قول (never وقل / بقل)
        for tok in ("وقُولا", "وقولا", "وقال", "بقوله", "وقيل"):
            self.assertEqual(
                meja_h.extract_arabic_root(tok, extra_valid_roots={"قول", "وقل", "بقل"}, use_camel=False),
                "قول",
                msg=f"Expected قول for {tok}",
            )

        # والمَعنى / العامة / الأبق MUST NOT leak into لمع / لعم / لبق
        forbidden_perms = {"لمع", "لعم", "لبق", "علم", "عمل", "قلب", "قبل", "بقل", "بلق"}
        self.assertNotEqual(
            meja_h.extract_arabic_root("والمعنى", extra_valid_roots=forbidden_perms, use_camel=False),
            "لمع",
        )
        self.assertNotEqual(
            meja_h.extract_arabic_root("العامة", extra_valid_roots=forbidden_perms, use_camel=False),
            "لعم",
        )
        self.assertNotEqual(
            meja_h.extract_arabic_root("الأبق", extra_valid_roots=forbidden_perms, use_camel=False),
            "لبق",
        )

        # Bare 3-letter roots & genuine و/ك-initial words remain intact
        self.assertEqual(meja_h.extract_arabic_root("الوقل", use_camel=False), "وقل")
        self.assertEqual(meja_h.extract_arabic_root("وقل", use_camel=False), "قلل")
        self.assertEqual(meja_h.extract_arabic_root("بقل", use_camel=False), "بقل")
        self.assertEqual(meja_h.extract_arabic_root("كتاب", use_camel=False), "كتب")
        self.assertEqual(meja_h.extract_arabic_root("واقف", use_camel=False), "وقف")

    def test_reporting_strips_backticks_and_renders_matplotlib_table_per_cell(self) -> None:
        self.assertEqual(reporting._strip_inline_markdown("Mode `both` for `قول` and **bold**."), "Mode both for قول and bold.")

        body = (
            "| Root | Active Perms | Cohesion | p-value | Citation |\n"
            "| :--- | :---: | :---: | :---: | :--- |\n"
            "| `قول` | 4 | 0.8123 | 0.0120 | [البيان، ص 12] |\n"
        )
        with tempfile.TemporaryDirectory() as td:
            # Test minimal PDF strips backticks
            min_pdf = reporting._write_minimal_pdf(
                Path(td) / "min.pdf",
                "Report",
                [("Summary", "Mode `both` for `قول`"), ("Stats", body)],
            )
            raw_min = min_pdf.read_bytes().decode("latin-1", errors="ignore")
            self.assertNotIn("`both`", raw_min)
            self.assertNotIn("`", raw_min)

            if _HAS_MATPLOTLIB:
                # Force matplotlib PdfPages fallback and verify per-cell rendering (not single joined row)
                captured_texts: list[tuple[float, str]] = []
                orig_fig_text = None
                import matplotlib.figure  # type: ignore

                orig_fig_text = matplotlib.figure.Figure.text

                def spy_text(self_fig, x, y, s, *args, **kwargs):
                    captured_texts.append((float(x), str(s)))
                    return orig_fig_text(self_fig, x, y, s, *args, **kwargs)

                with mock.patch.object(reporting, "_render_pdf_fpdf2", side_effect=RuntimeError("force_mpl")):
                    with mock.patch.object(matplotlib.figure.Figure, "text", spy_text):
                        out_pdf = reporting.render_report_pdf(
                            Path(td),
                            title="Meja H Test",
                            sections=[
                                ("Summary", "Mode `both` across `ar, he`."),
                                ("Ishtiqaaq Akbar Permutation Statistics", body),
                            ],
                            rtl=True,
                            filename="report.pdf",
                        )
                self.assertTrue(out_pdf.exists() and out_pdf.stat().st_size > 100)
                all_rendered = [s for _, s in captured_texts]
                self.assertTrue(all("`" not in s for s in all_rendered), msg=f"Backtick leaked: {all_rendered}")
                # Row cells are placed at distinct x positions (not merged into a single string with '0.8123' and 'قول')
                self.assertFalse(any("0.8123" in s and "0.0120" in s for s in all_rendered))
                x_positions_for_vals = {
                    round(x, 3) for x, s in captured_texts if s.strip() in ("4", "0.8123", "0.0120")
                }
                self.assertEqual(len(x_positions_for_vals), 3)


class TestPaket3MejaG(unittest.TestCase):
    def test_ism_syart_rejects_ma_maushulah_and_catches_man_syarthiyyah(self) -> None:
        # 1. Positive: من عرف أنس ومن جهل استوحش (even when Stanza tags من as ADP)
        s_man1 = [
            {"id": 1, "text": "من", "lemma": "من", "upos": "ADP", "deprel": "case", "head": 2},
            {"id": 2, "text": "عرف", "lemma": "عرف", "upos": "VERB", "deprel": "root", "head": 0},
            {"id": 3, "text": "أنس", "lemma": "انس", "upos": "VERB", "deprel": "ccomp", "head": 2},
            {"id": 4, "text": "ومن", "lemma": "من", "upos": "ADP", "deprel": "case", "head": 5},
            {"id": 5, "text": "جهل", "lemma": "جهل", "upos": "VERB", "deprel": "conj", "head": 2},
            {"id": 6, "text": "استوحش", "lemma": "استوحش", "upos": "VERB", "deprel": "ccomp", "head": 5},
        ]
        hits1 = meja_g.detect_constructions(s_man1, enabled=("syart",))
        self.assertTrue(any(h["subtype"] == "ism_syart" for h in hits1))

        # 2. Positive: من كفي مئونة لقلقه ... دخل الجنة (passive fi'il syart)
        s_man2 = [
            {"id": 1, "text": "من", "lemma": "من", "upos": "ADP", "deprel": "case", "head": 2},
            {"id": 2, "text": "كفي", "lemma": "كفى", "upos": "VERB", "feats": "Voice=Pass", "deprel": "obl", "head": 6},
            {"id": 3, "text": "مئونة", "lemma": "مئونة", "upos": "NOUN", "deprel": "obj", "head": 2},
            {"id": 4, "text": "لقلقه", "lemma": "لقلق", "upos": "NOUN", "deprel": "nmod", "head": 3},
            {"id": 5, "text": "وقبقبه", "lemma": "قبقب", "upos": "NOUN", "deprel": "conj", "head": 4},
            {"id": 6, "text": "دخل", "lemma": "دخل", "upos": "VERB", "deprel": "root", "head": 0},
            {"id": 7, "text": "الجنة", "lemma": "جنة", "upos": "NOUN", "deprel": "obj", "head": 6},
        ]
        hits2 = meja_g.detect_constructions(s_man2, enabled=("syart", "taqdim"))
        self.assertTrue(any(h["type"] == "syart" and h["subtype"] == "ism_syart" for h in hits2))
        self.assertFalse(any(h["type"] == "taqdim" for h in hits2))

        # 3. Negative FPs: فيما بعد، مما ذكر، بما يقوم، فلما كثرت، ما لا ينصرف، إلا ما
        fp_sentences = [
            [
                {"id": 1, "text": "في", "lemma": "في", "upos": "SCONJ", "deprel": "mark", "head": 2, "start_char": 0, "end_char": 2},
                {"id": 2, "text": "ما", "lemma": "ما", "upos": "DET", "deprel": "nsubj", "head": 3, "start_char": 2, "end_char": 4},
                {"id": 3, "text": "يأتي", "lemma": "أتى", "upos": "VERB", "deprel": "advcl", "head": 4},
                {"id": 4, "text": "نذكر", "lemma": "ذكر", "upos": "VERB", "deprel": "root", "head": 0},
            ],
            [
                {"id": 1, "text": "من", "lemma": "من", "upos": "ADP", "deprel": "case", "head": 2, "start_char": 0, "end_char": 2},
                {"id": 2, "text": "ما", "lemma": "ما", "upos": "DET", "deprel": "obl", "head": 3, "start_char": 2, "end_char": 4},
                {"id": 3, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "deprel": "acl", "head": 2},
                {"id": 4, "text": "يظهر", "lemma": "ظهر", "upos": "VERB", "deprel": "root", "head": 0},
            ],
            [
                {"id": 1, "text": "فلما", "lemma": "ما", "upos": "SCONJ", "deprel": "mark", "head": 2},
                {"id": 2, "text": "كثرت", "lemma": "كثر", "upos": "VERB", "deprel": "advcl", "head": 3},
                {"id": 3, "text": "ألفوا", "lemma": "ألف", "upos": "VERB", "deprel": "root", "head": 0},
            ],
            [
                {"id": 1, "text": "ما", "lemma": "ما", "upos": "DET", "deprel": "nsubj", "head": 3},
                {"id": 2, "text": "لا", "lemma": "لا", "upos": "PART", "deprel": "advmod", "head": 3},
                {"id": 3, "text": "ينصرف", "lemma": "انصرف", "upos": "VERB", "deprel": "acl", "head": 1},
            ],
            [
                {"id": 1, "text": "إلا", "lemma": "إلا", "upos": "PART", "deprel": "mark", "head": 2},
                {"id": 2, "text": "ما", "lemma": "ما", "upos": "DET", "deprel": "nsubj", "head": 3},
                {"id": 3, "text": "ثبت", "lemma": "ثبت", "upos": "VERB", "deprel": "advcl", "head": 4},
                {"id": 4, "text": "ذكره", "lemma": "ذكر", "upos": "VERB", "deprel": "root", "head": 0},
            ],
        ]
        for sent in fp_sentences:
            h = meja_g.detect_constructions(sent, enabled=("syart",))
            self.assertFalse(
                any(x["subtype"] == "ism_syart" for x in h),
                msg=f"Unexpected ism_syart FP on {[w['text'] for w in sent]}: {h}",
            )

    def test_taqdim_rejects_verb_leading_obl_and_hal_rejects_anna_clauses(self) -> None:
        # taqdim: passive VERB كفي misparsed as obl before دخل (even without syart enabled)
        s_taq = [
            {"id": 1, "text": "ب", "lemma": "ب", "upos": "ADP", "deprel": "case", "head": 2},
            {"id": 2, "text": "كفي", "lemma": "كفى", "upos": "VERB", "deprel": "obl", "head": 3},
            {"id": 3, "text": "دخل", "lemma": "دخل", "upos": "VERB", "deprel": "root", "head": 0},
        ]
        self.assertEqual(meja_g.detect_constructions(s_taq, enabled=("taqdim",)), [])

        # hal FP 1: isim أن mu'akhkhar (لأن عليه عائدا)
        s_hal1 = [
            {"id": 1, "text": "وجب", "lemma": "وجب", "upos": "VERB", "deprel": "root", "head": 0},
            {"id": 2, "text": "لأن", "lemma": "لأن", "upos": "SCONJ", "deprel": "mark", "head": 4},
            {"id": 3, "text": "عليه", "lemma": "على", "upos": "ADP", "deprel": "obl", "head": 4},
            {"id": 4, "text": "عائدا", "lemma": "عائد", "upos": "ADJ", "feats": "Case=Acc", "deprel": "advcl", "head": 1},
        ]
        self.assertEqual(meja_g.detect_constructions(s_hal1, enabled=("hal",)), [])

        # hal FP 2: khabar أن (لأنه في الكلام يصلح)
        s_hal2 = [
            {"id": 1, "text": "جاز", "lemma": "جاز", "upos": "VERB", "deprel": "root", "head": 0},
            {"id": 2, "text": "لأنه", "lemma": "لأن", "upos": "SCONJ", "deprel": "mark", "head": 6},
            {"id": 3, "text": "في", "lemma": "في", "upos": "ADP", "deprel": "case", "head": 4},
            {"id": 4, "text": "هذا", "lemma": "هذا", "upos": "DET", "deprel": "obl", "head": 6},
            {"id": 5, "text": "الموضع", "lemma": "موضع", "upos": "NOUN", "deprel": "nmod", "head": 4},
            {"id": 6, "text": "يصلح", "lemma": "صلح", "upos": "VERB", "feats": "Aspect=Imp", "deprel": "advcl", "head": 1},
        ]
        self.assertEqual(meja_g.detect_constructions(s_hal2, enabled=("hal",)), [])


class TestPaket4MejaE(unittest.TestCase):
    def test_umap_legend_capped_and_placed_outside_when_many_senses(self) -> None:
        if not _HAS_MATPLOTLIB:
            self.skipTest("matplotlib not installed")
        # 12 senses -> should cap to 8 + 'Other senses' and place legend outside with bbox_to_anchor
        cluster_rows = []
        for sid in range(12):
            for k in range(sid + 2):
                cluster_rows.append(
                    {
                        "term": "مجاز",
                        "sense_id": sid,
                        "umap_x": float(sid) + 0.05 * k,
                        "umap_y": float(k % 4),
                    }
                )
        term_metrics = [
            {
                "term": "مجاز",
                "total_occurrences": len(cluster_rows),
                "max_jsd": 0.35,
                "max_cosine_drift": 0.28,
                "chronological_order_verified": True,
            }
        ]
        legend_calls: list[dict] = []
        import matplotlib.axes  # type: ignore

        orig_legend = matplotlib.axes.Axes.legend

        def spy_legend(self_ax, *args, **kwargs):
            legend_calls.append(dict(kwargs))
            return orig_legend(self_ax, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.object(matplotlib.axes.Axes, "legend", spy_legend):
                chart = meja_e._render_diachronic_chart(cluster_rows, term_metrics, Path(td))
            self.assertIsNotNone(chart)
            self.assertTrue(chart is not None and chart.exists() and chart.stat().st_size > 100)
            self.assertTrue(
                any(
                    c.get("bbox_to_anchor") == (1.02, 1.0) and c.get("loc") == "upper left"
                    for c in legend_calls
                ),
                msg=f"Expected external legend placement, got: {legend_calls}",
            )

    def test_surface_normalization_and_mask_worker_support(self) -> None:
        self.assertEqual(meja_e._normalize_target_surface_token("المجاز"), "مجاز")
        self.assertEqual(meja_e._normalize_target_surface_token("مجازًا"), "مجاز")
        self.assertEqual(meja_e._normalize_target_surface_token("ومجازه"), "مجاز")
        self.assertIn("mask_target_surface", meja_e._EXTRACT_WORKER)
        self.assertIn("[MASK]", meja_e._EXTRACT_WORKER)


class TestPaket5ObsidianVault(unittest.TestCase):
    def test_nfc_normalization_empty_quotes_and_tfidf_stoplist(self) -> None:
        # Empty quotes «» stripped in sanitize_turats_title (YAML & Heading)
        clean_title = obsidian_ingest.sanitize_turats_title("باب في ذكر المعلمين «»")
        self.assertNotIn("«", clean_title)
        self.assertNotIn("»", clean_title)
        self.assertEqual(clean_title, "باب في ذكر المعلمين")

        # NFD input slug -> 100% NFC across folder, manifest.json, graph.json, and 00_Peta_Visual.canvas
        nfd_slug = unicodedata.normalize("NFD", "أصول_الشاشي")
        self.assertFalse(unicodedata.is_normalized("NFC", nfd_slug))
        sec = obsidian_ingest.SectionRecord(
            section_uid=f"{nfd_slug}::0001",
            book_slug=nfd_slug,
            book_title=unicodedata.normalize("NFD", "أصول الشاشي"),
            author=unicodedata.normalize("NFD", "أحمد الشاشي"),
            source_type="shamela",
            section_index=1,
            section_title=clean_title,
            citations=[],
            text="الأمر والنهي والعام والخاص في أصول الفقه.",
            content_sha256="abc123",
        )
        book = obsidian_ingest.BookDocument(
            book_slug=nfd_slug,
            book_title=sec.book_title,
            author=sec.author,
            source_type="shamela",
            sections=[sec],
        )
        theme = obsidian_semantics.ThemeCluster(
            theme_id=1,
            label="الأمر — النهي",
            slug="tema_01_الأمر",
            member_uids=[sec.section_uid],
            representative_uid=sec.section_uid,
        )
        stems = {sec.section_uid: f"{nfd_slug}_01_باب"}

        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td) / "Vault"
            obsidian_render.render_vault(
                vault_dir=vdir,
                vault_name=unicodedata.normalize("NFD", "خزانة أصول"),
                books=[book],
                themes=[theme],
                related_links={},
                note_stems=stems,
            )
            manifest = json.loads((vdir / ".colab_hub" / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(unicodedata.is_normalized("NFC", manifest["vault_name"]))
            self.assertTrue(unicodedata.is_normalized("NFC", manifest["books"][0]["book_slug"]))

            canvas = json.loads((vdir / "00_Peta_Visual.canvas").read_text(encoding="utf-8"))
            for node in canvas["nodes"]:
                self.assertTrue(unicodedata.is_normalized("NFC", node["file"]), msg=f"NFD in canvas: {node['file']}")

            graph = json.loads((vdir / ".obsidian" / "graph.json").read_text(encoding="utf-8"))
            for cg in graph["colorGroups"]:
                self.assertTrue(unicodedata.is_normalized("NFC", cg["query"]))

        # Stoplist filters V3.2 function words and numbered heading ordinals
        for sw in ("وقال", "فلما", "بأنها", "وإما", "المسألة", "الأولى", "الثانية", "الثالثة"):
            self.assertTrue(obsidian_semantics._is_stopword_token(sw), msg=f"Expected stopword: {sw}")


if __name__ == "__main__":
    unittest.main()
