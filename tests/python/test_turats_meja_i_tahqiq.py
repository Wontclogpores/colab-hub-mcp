"""Unit and end-to-end tests for Zone 3 (Turats) Meja I (lab_tahqiq_stemma)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "runner"))
if str(REPO_ROOT / "recipes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "recipes"))

import lab_tahqiq_stemma  # noqa: E402


def _make_ctx(tmp: Path, params: dict):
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
        job_id="job_meja_i_01",
        recipe="lab_tahqiq_stemma",
        params=params,
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        tokens={},
        cache_hf_to_drive=False,
        drive_io=None,
        report_progress=report_progress,
        load_checkpoint=lambda: {},
        save_checkpoint=lambda _d: None,
    )
    return ctx, progress


class TestMejaITahqiqStemma(unittest.TestCase):
    def test_rasm_and_tashif_classification(self):
        # Classic dotless rasm identity: نبت / بنت / ثبت -> identical rasm ٮٮٮ
        self.assertEqual(lab_tahqiq_stemma.extract_rasm("نبت"), lab_tahqiq_stemma.extract_rasm("بنت"))
        self.assertEqual(lab_tahqiq_stemma.extract_rasm("نبت"), lab_tahqiq_stemma.extract_rasm("ثبت"))

        c1 = lab_tahqiq_stemma.classify_variant("نبت", "بنت")
        self.assertEqual(c1["variant_type"], "tashif")
        self.assertEqual(c1["edit_distance"], 0)

        c2 = lab_tahqiq_stemma.classify_variant("نبت", "ثبت")
        self.assertEqual(c2["variant_type"], "tashif")

        c3 = lab_tahqiq_stemma.classify_variant("فيل", "قيل")
        self.assertEqual(c3["variant_type"], "tashif")

    def test_tahrif_saqt_homoeoteleuton_ziyadah_and_ibdal(self):
        # Tahrif: small rasm divergence (edit distance <= 2, comparable length)
        c_tahrif = lab_tahqiq_stemma.classify_variant("الكتاب", "الكتات")
        self.assertEqual(c_tahrif["variant_type"], "tashif")  # ب/ت same rasm -> tashif
        c_tahrif2 = lab_tahqiq_stemma.classify_variant("المسجد", "المجد")
        self.assertEqual(c_tahrif2["variant_type"], "tahrif")
        self.assertLessEqual(c_tahrif2["edit_distance"], 2)

        # Saqt with homoeoteleuton (intiqal al-nazar): boundary word repeats
        c_homoeo = lab_tahqiq_stemma.classify_variant(
            "وهو أصل عظيم في العلم",
            "",
            context_before="قال المصنف في العلم",
            context_after="ثم انتقل إلى الباب الثاني",
        )
        self.assertEqual(c_homoeo["variant_type"], "saqt")
        self.assertEqual(c_homoeo["sub_label"], "homoeoteleuton")

        # Plain saqt without repeated boundary word
        c_saqt = lab_tahqiq_stemma.classify_variant(
            "الحكيم البصير",
            "",
            context_before="قال الشيخ",
            context_after="في أول الرسالة",
        )
        self.assertEqual(c_saqt["variant_type"], "saqt")
        self.assertEqual(c_saqt["sub_label"], "")

        # Ziyadah
        c_ziyadah = lab_tahqiq_stemma.classify_variant("", "رحمه الله تعالى")
        self.assertEqual(c_ziyadah["variant_type"], "ziyadah")

        # Taqdim wa-ta'khir (transposition)
        c_taqdim = lab_tahqiq_stemma.classify_variant("الكتاب والسنة", "والسنة الكتاب")
        self.assertEqual(c_taqdim["variant_type"], "ibdal_taqdim")
        self.assertEqual(c_taqdim["sub_label"], "taqdim_wa_takhir")

        # Lexical ibdal
        c_ibdal = lab_tahqiq_stemma.classify_variant("السلطان", "الأمير")
        self.assertEqual(c_ibdal["variant_type"], "ibdal_taqdim")
        self.assertEqual(c_ibdal["sub_label"], "ibdal")

    def test_orthography_normalization_toggle(self):
        # With normalize_orthography=True, harakat/alif/alif maqsurah differences are ignored
        c_norm = lab_tahqiq_stemma.classify_variant("إِلَى الإِسْلَامِ", "الي الاسلام", normalize_orthography=True)
        self.assertEqual(c_norm["variant_type"], "identical")

        # With normalize_orthography=False, they are surfaced as variants
        c_strict = lab_tahqiq_stemma.classify_variant("إِلَى", "الي", normalize_orthography=False)
        self.assertNotEqual(c_strict["variant_type"], "identical")

    def test_end_to_end_four_witnesses_stemma_topology_and_typst_export(self):
        """End-to-end collation of 4 synthetic manuscript witnesses (3 .md + 1 OCR .jsonl).

        Genealogy engineered into synthetic witnesses:
          - أ (ms_top.md): base witness (al-umm)
          - ب (ms_cairo.md): close to أ, 1 tashif (بنت vs نبت) + 1 tahrif (المجد vs المسجد)
          - ج (ms_esc.md) & د (ms_damascus.jsonl): share a hyparchetype with:
              (1) shared homoeoteleuton saqt ("في العلم وهو أصل عظيم")
              (2) shared ziyadah ("رحمه الله تعالى")
              plus individual variants: ج has tashif (ثبت vs نبت), د has lexical ibdal.
        """
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, progress = _make_ctx(
                tmp,
                {
                    "base_witness": "ms_top.md",
                    "witness_labels": {
                        "ms_top.md": "أ",
                        "ms_cairo.md": "ب",
                        "ms_esc.md": "ج",
                        "ms_damascus.jsonl": "د",
                    },
                    "normalize_orthography": True,
                    "enable_llm_ocr_cleanup": False,
                    "export_apparatus_format": ["typst", "xelatex", "markdown"],
                    "max_sections": 500,
                },
            )

            sec1_base = "قال الإمام في المسجد وقد نبت الزرع في الأرض المباركة بالخير والبركة"
            sec2_base = "وذكر المصنف في العلم وهو أصل عظيم في العلم ثم شرح المسألة بدقة"
            sec3_base = "وختم السلطان كلامه بالحمد والشكر على تمام الكتاب المبين"

            # أ (base)
            (ctx.input_dir / "ms_top.md").write_text(
                f"{sec1_base}\n\n{sec2_base}\n\n{sec3_base}\n",
                encoding="utf-8",
            )

            # ب (close to أ: tahrif المسجد->المجد, tashif نبت->بنت)
            sec1_b = "قال الإمام في المجد وقد بنت الزرع في الأرض المباركة بالخير والبركة"
            (ctx.input_dir / "ms_cairo.md").write_text(
                f"{sec1_b}\n\n{sec2_base}\n\n{sec3_base}\n",
                encoding="utf-8",
            )

            # ج (hyparchetype with د: tashif نبت->ثبت, shared homoeoteleuton saqt, shared ziyadah)
            sec1_c = "قال الإمام في المسجد وقد ثبت الزرع في الأرض المباركة بالخير والبركة"
            sec2_c = "وذكر المصنف في العلم ثم شرح المسألة بدقة"
            sec3_c = "وختم السلطان كلامه رحمه الله تعالى بالحمد والشكر على تمام الكتاب المبين"
            (ctx.input_dir / "ms_esc.md").write_text(
                f"{sec1_c}\n\n{sec2_c}\n\n{sec3_c}\n",
                encoding="utf-8",
            )

            # د (OCR JSONL from kraken/surya; shares homoeoteleuton saqt & ziyadah with ج, plus ibdal)
            sec1_d = "قال الإمام في المسجد وقد نبت الزرع في الأرض المباركة بالخير والبركة"
            sec2_d = "وذكر المصنف في العلم ثم شرح المسألة بدقة"
            sec3_d = "وختم الأمير كلامه رحمه الله تعالى بالحمد والشكر على تمام الكتاب المبين"
            jsonl_lines = [
                json.dumps({"page": 1, "text": sec1_d}, ensure_ascii=False),
                json.dumps({"page": 2, "text": sec2_d}, ensure_ascii=False),
                json.dumps({"page": 3, "text": sec3_d}, ensure_ascii=False),
            ]
            (ctx.input_dir / "ms_damascus.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

            lab_tahqiq_stemma.run(ctx)

            # 1. Verify all expected output artifacts exist
            expected_files = [
                "collation_table.parquet",
                "variants.jsonl",
                "stemma.nwk",
                "stemma.graphml",
                "stemma_metrics.json",
                "critical_edition.md",
                "critical_edition.typ",
                "critical_edition.tex",
                "preview_chart.png",
                "report.pdf",
                "SUMMARY_FOR_GEMINI.md",
            ]
            for fname in expected_files:
                fpath = ctx.output_dir / fname
                self.assertTrue(fpath.exists(), f"Missing output file: {fname}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty output file: {fname}")

            # preview_chart.png must be <= 256 KB
            self.assertLessEqual((ctx.output_dir / "preview_chart.png").stat().st_size, 256 * 1024)

            # 2. Verify philological variant classifications in stemma_metrics.json & variants.jsonl
            metrics = json.loads((ctx.output_dir / "stemma_metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["base_witness"], "أ")
            self.assertEqual(metrics["algorithm"], "neighbor_joining")
            totals = metrics["variant_totals"]
            self.assertGreaterEqual(totals.get("tashif", 0), 2)  # بنت in ب, ثبت in ج
            self.assertGreaterEqual(totals.get("tahrif", 0), 1)  # المجد in ب
            self.assertGreaterEqual(totals.get("saqt", 0), 2)    # shared saqt in ج & د
            self.assertGreaterEqual(metrics["homoeoteleuton_count"], 2)
            self.assertGreaterEqual(totals.get("ziyadah", 0), 2) # shared ziyadah in ج & د
            self.assertGreaterEqual(totals.get("ibdal_taqdim", 0), 1)  # الأمير in د

            variants = [
                json.loads(line)
                for line in (ctx.output_dir / "variants.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(variants), 4)

            # 3. Verify Stemma Codicum topology: ج and د must be closest pair & share clade in Newick
            dm = metrics["distance_matrix"]
            d_cd = dm["ج"]["د"]
            self.assertLess(d_cd, dm["ج"]["أ"])
            self.assertLess(d_cd, dm["ج"]["ب"])
            self.assertLess(d_cd, dm["د"]["أ"])
            self.assertLess(d_cd, dm["د"]["ب"])
            self.assertGreaterEqual(metrics["shared_innovations"]["ج"]["د"], 2)

            newick = (ctx.output_dir / "stemma.nwk").read_text(encoding="utf-8").strip()
            self.assertTrue(newick.endswith(";"))
            for sig in ("أ", "ب", "ج", "د"):
                self.assertIn(sig, newick)
            # Verify (ج:...,د:...) or (د:...,ج:...) clade in Newick
            self.assertTrue(
                ("(ج:" in newick and ",د:" in newick) or ("(د:" in newick and ",ج:" in newick),
                f"Expected ج and د to form a sister clade in stemma.nwk, got: {newick}",
            )

            # Verify valid GraphML XML with all witness sigla
            graphml_root = ET.fromstring((ctx.output_dir / "stemma.graphml").read_text(encoding="utf-8"))
            graphml_text = ET.tostring(graphml_root, encoding="unicode")
            for sig in ("أ", "ب", "ج", "د"):
                self.assertIn(sig, graphml_text)

            # 4. Verify Typst (.typ) critical edition & Arabic apparatus format
            typ_text = (ctx.output_dir / "critical_edition.typ").read_text(encoding="utf-8")
            self.assertIn('#set text(font: "Amiri", dir: rtl, lang: "ar"', typ_text)
            self.assertIn("#footnote[", typ_text)
            self.assertIn("سقط", typ_text)
            self.assertIn("انتقال نظر", typ_text)
            self.assertIn("بنت", typ_text)
            self.assertIn("ثبت", typ_text)
            self.assertIn("رحمه الله تعالى", typ_text)

            # Verify Markdown & XeLaTeX exports
            md_text = (ctx.output_dir / "critical_edition.md").read_text(encoding="utf-8")
            self.assertIn("حاشية التحقيق", md_text)
            self.assertIn("[^1]", md_text)
            tex_text = (ctx.output_dir / "critical_edition.tex").read_text(encoding="utf-8")
            self.assertIn(r"\footnote{", tex_text)
            self.assertTrue(any(p[0] >= 95 for p in progress))

    def test_validation_errors_on_insufficient_witnesses_or_unknown_base(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _ = _make_ctx(tmp, {})
            (ctx.input_dir / "only_one.md").write_text("نص واحد فقط", encoding="utf-8")
            with self.assertRaises(ValueError):
                lab_tahqiq_stemma.run(ctx)

            (ctx.input_dir / "second.md").write_text("نص ثانٍ للمقابلة", encoding="utf-8")
            ctx.params = {"base_witness": "nonexistent.md"}
            with self.assertRaises(ValueError):
                lab_tahqiq_stemma.run(ctx)

    def test_three_witness_distance_matrix_and_stemma_grouping(self):
        """Regression for job_k8cyKmDg: 3 witnesses where أ and ج differ on 5/532 loci while ب differs on ~235 loci."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _ = _make_ctx(
                tmp,
                {
                    "base_witness": "ms_a.md",
                    "witness_labels": {
                        "ms_a.md": "أ",
                        "ms_b.md": "ب",
                        "ms_c.md": "ج",
                    },
                    "normalize_orthography": True,
                    "export_apparatus_format": ["markdown"],
                    "max_sections": 500,
                },
            )
            # Build 532 words across 19 sections (28 words each)
            base_words_pool = [
                "قال", "الإمام", "العالم", "في", "كتابه", "المبارك", "عن", "أصول",
                "الفقه", "ومسائل", "العلم", "الشرعي", "الذي", "ينفع", "الناس", "في",
                "الدنيا", "والآخرة", "بإذن", "الله", "تعالى", "ورحمته", "الواسعة", "على",
                "عباده", "الصالحين", "في", "كل",
            ]
            paras_a, paras_b, paras_c = [], [], []
            c_diff_indices = {(0, 3), (4, 10), (8, 15), (12, 20), (16, 25)}
            b_count = 0
            for sec_i in range(19):
                wa = list(base_words_pool)
                wb = list(base_words_pool)
                wc = list(base_words_pool)
                for tok_i in range(len(wa)):
                    if (sec_i, tok_i) in c_diff_indices:
                        wc[tok_i] = "قول" if wa[tok_i] == "قال" else "كلام"
                    if b_count < 235 and (tok_i % 2 == 0 or sec_i < 10):
                        wb[tok_i] = "مختلف" + str(b_count % 7)
                        b_count += 1
                paras_a.append(" ".join(wa))
                paras_b.append(" ".join(wb))
                paras_c.append(" ".join(wc))

            (ctx.input_dir / "ms_a.md").write_text("\n\n".join(paras_a), encoding="utf-8")
            (ctx.input_dir / "ms_b.md").write_text("\n\n".join(paras_b), encoding="utf-8")
            (ctx.input_dir / "ms_c.md").write_text("\n\n".join(paras_c), encoding="utf-8")

            lab_tahqiq_stemma.run(ctx)

            metrics = json.loads((ctx.output_dir / "stemma_metrics.json").read_text(encoding="utf-8"))
            dm = metrics["distance_matrix"]
            for s in ("أ", "ب", "ج"):
                self.assertEqual(dm[s][s], 0.0)
            self.assertLess(dm["أ"]["ج"], 0.05)
            self.assertLess(dm["أ"]["ج"], dm["أ"]["ب"] / 10.0)
            self.assertGreater(dm["أ"]["ب"], 0.30)

            newick = (ctx.output_dir / "stemma.nwk").read_text(encoding="utf-8").strip()
            upgma = metrics["upgma_newick"].strip()
            for tree_str in (newick, upgma):
                self.assertTrue(
                    ("(أ:" in tree_str and ",ج:" in tree_str) or ("(ج:" in tree_str and ",أ:" in tree_str),
                    f"Expected (أ, ج) to group together, got: {tree_str}",
                )

    def test_apparatus_lemma_strips_arabic_latin_punctuation_and_brackets(self):
        """Punctuation and brackets must not stick to lemmas in variants.jsonl, critical_edition.md, or .typ."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _ = _make_ctx(
                tmp,
                {
                    "base_witness": "ms_a.md",
                    "witness_labels": {"ms_a.md": "أ", "ms_b.md": "ب"},
                    "normalize_orthography": True,
                    "export_apparatus_format": ["markdown", "typst"],
                },
            )
            (ctx.input_dir / "ms_a.md").write_text(
                'قال الإمام "الغطاء،" في كتابه [اربقاء] عن (نص)؛ وهو هل؟ ثم "الانقياذ"!\n',
                encoding="utf-8",
            )
            (ctx.input_dir / "ms_b.md").write_text(
                'قال الإمام "الغطا،" في كتابه [الابقاء] عن (فص)؛ وهو بل؟ ثم "غليين."!\n',
                encoding="utf-8",
            )

            lab_tahqiq_stemma.run(ctx)

            forbidden_chars = set('،.؛:؟!"()[]«»')
            variants = [
                json.loads(line)
                for line in (ctx.output_dir / "variants.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(variants), 3)
            for v in variants:
                self.assertFalse(any(ch in forbidden_chars for ch in v["base_reading"]), v["base_reading"])
                for sig, r in v["readings"].items():
                    self.assertFalse(any(ch in forbidden_chars for ch in r), f"{sig}: {r}")
                for lemma_span in re_findall_guillemets(v["apparatus_note"]):
                    self.assertFalse(any(ch in forbidden_chars for ch in lemma_span), lemma_span)

            md_text = (ctx.output_dir / "critical_edition.md").read_text(encoding="utf-8")
            typ_text = (ctx.output_dir / "critical_edition.typ").read_text(encoding="utf-8")
            apparatus_section = md_text.split("## حاشية التحقيق", 1)[1]
            for lemma_span in re_findall_guillemets(apparatus_section):
                self.assertFalse(any(ch in forbidden_chars for ch in lemma_span), lemma_span)
            for lemma_span in re_findall_guillemets(typ_text):
                self.assertFalse(any(ch in forbidden_chars for ch in lemma_span), lemma_span)


def re_findall_guillemets(text: str) -> list[str]:
    import re
    return re.findall(r"«([^»]*)»", text)


if __name__ == "__main__":
    unittest.main()
