"""Regression & golden-case test suite for lab_arudh_stylometry (Bugs 1-5)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import lab_arudh_stylometry as ar  # noqa: E402
import reporting  # noqa: E402


def _make_ctx(in_dir: Path, out_dir: Path, cache_dir: Path, params: dict) -> SimpleNamespace:
    return SimpleNamespace(
        job_id="j_reg_test",
        recipe="lab_arudh_stylometry",
        params=params,
        input_dir=in_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        drive_io=None,
        tokens={},
        checkpoint={},
        cache_hf_to_drive=False,
        save_checkpoint=lambda d: None,
        report_progress=lambda pct, msg, lvl="info": None,
    )


def _build_al_hulwani_sample_markdown(min_words: int = 200) -> str:
    """Build a realistic OCR markdown sample modeled on al_hulwani_ushul_nahw.md."""
    header_and_noise = [
        "---",
        'title: "أصول النحو العربي"',
        'author: "محمد خير الحلواني"',
        "---",
        "",
        "# أصول النحو العربي",
        "",
        "- **المصدر**: al_hulwani_ushul_nahw.pdf",
        "- **محرك OCR**: tesseract_ara_ocr",
        "",
        "## صفحة 1",
        "0 0 7 : 0 0 3 ال ١",
        "ّ 1 202 ا لدم",
        "12345 67890 ---",
        "",
        "## صفحة 2",
        "والنحو علم بأصول يعرف بها أحوال أواخر الكلم إعرابا وبناء في كلام العرب الفصحاء عند النحاة المتقدمين والمتأخرين.",
        "قال ابن جني في كتابه الخصائص إن اللغة أصوات يعبر بها كل قوم عن أغراضهم ومقاصدهم في الخطاب والمشافهة.",
        "الباب الأول في الكلام وما يتألف منه من الاسم والفعل والحرف عند أهل البصرة والكوفة.",
        "قال الشاعر:",
        "وأبيض يستسقى الغمام بوجهه- ثمال اليتامى عصمة للأرامل ٠",
        "ومن شواهد النحاة في باب الابتداء قول امرئ القيس:",
        "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ *** بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
        "وقال أبو الطيب المتنبي في الحكمة:",
        "عَلَى قَدْرِ أَهْلِ العَزْمِ تَأْتِي العَزَائِمُ *** وَتَأْتِي عَلَى قَدْرِ الكِرَامِ المَكَارِمُ",
        "فهنا| هو اساس الاعتراف العلمي عند جمهرة اللغويين في القرن الرابع الهجري.",
        "",
    ]

    prose_paragraphs = [
        "## صفحة 3",
        "المبحث الثاني في السماع والقياس والإجماع واستصحاب الحال وهي أصول الاستدلال النحوي عند سيبويه والأخفش والمبرد.",
        "فإن القياس حمل غير المنقول على المنقول إذا كان في معناه، وقد أجمع البصريون على اطراد العلة النحوية في باب الفاعل والمفعول.",
        "ثم إن الحرف قد يأتي لمعنى في غيره كما في من وإلى وعن وعلى وفي، ولكل حرف من حروف المعاني دلالة سياقية دقيقة.",
        "أما الاستحسان فهو ترك القياس والأخذ بما هو أوفق للاستعمال العربي الفصيح، وقد كثر ذلك في كلام الكوفيين دون البصريين.",
        "بل قد يختلف النحويون في توجيه الشاهد الشعري، لكنهم يتفقون على صحة الرواية إذا ثبت نقلها عن الثقات من رواة اللغة.",
        "وإذا تأملت في شواهد كتاب سيبويه وجدت أن كثيراً منها يوضح القاعدة النحوية ويؤكد اطرادها في أساليب العرب.",
        "وقد ذكر السيوطي في الاقتراح أن أصول النحو تشبه أصول الفقه في اعتمادها على السماع والقياس والاستصحاب.",
    ]

    lines = list(header_and_noise)
    page_no = 4
    idx = 0
    while len(" ".join(lines).split()) < min_words or len(lines) < 200:
        if idx % 6 == 0:
            lines.append(f"## صفحة {page_no}")
            page_no += 1
        lines.append(prose_paragraphs[idx % (len(prose_paragraphs) - 1) + 1])
        idx += 1
    return "\n".join(lines) + "\n"


class TestBug1ArabicPdfRendering(unittest.TestCase):
    def test_find_arabic_font_prefers_env_and_cache_without_network(self):
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "cache"
            fdir = cdir / "fonts"
            fdir.mkdir(parents=True)
            fake_ttf = fdir / "Amiri-Regular.ttf"
            fake_ttf.write_bytes(b"\x00\x01\x00\x00" + (b"\x00" * 12000))
            found = reporting.find_arabic_font(cache_dir=cdir, allow_download=False)
            self.assertEqual(found, fake_ttf)

            env_ttf = Path(td) / "custom_arabic.ttf"
            env_ttf.write_bytes(b"\x00\x01\x00\x00" + (b"\x00" * 12000))
            with mock.patch.dict(os.environ, {"COLAB_HUB_ARABIC_FONT": str(env_ttf)}):
                self.assertEqual(reporting.find_arabic_font(cache_dir=cdir, allow_download=False), env_ttf)

    def test_pdf_renders_and_extracts_arabic_glyphs(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            pdf_path = reporting.render_report_pdf(
                out,
                title="Meja C — Arabic 'Arudh & Stylometry Report",
                sections=[
                    ("Key Findings", "dominant meter = الطويل (1/1)"),
                    ("'Arudh Scansion Sample", "- الطويل (0.8636): وأبيض يستسقى الغمام بوجهه -> 1101011010"),
                ],
                rtl=True,
                cache_dir=out / "cache",
            )
            self.assertTrue(pdf_path.exists())
            raw = pdf_path.read_bytes()
            self.assertTrue(raw.startswith(b"%PDF-"))

            has_fpdf = importlib.util.find_spec("fpdf") is not None
            has_pypdf = importlib.util.find_spec("pypdf") is not None
            if has_fpdf and has_pypdf:
                from pypdf import PdfReader  # type: ignore

                reader = PdfReader(str(pdf_path))
                extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
                self.assertIn("الطويل", extracted)
                self.assertIn("وأبيض", extracted)


class TestBug2SingleDocumentStylometry(unittest.TestCase):
    def test_single_short_document_emits_stylometry_profile_and_skips_cross_delta(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir, out_dir, cache_dir = root / "in", root / "out", root / "cache"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "kitab_short.md").write_text(
                "## صفحة 1\n"
                "في من على إلى عن إن أن ما لا قد ثم بل لكن إذ إذا.\n"
                "وأبيض يستسقى الغمام بوجهه *** ثمال اليتامى عصمة للأرامل\n",
                encoding="utf-8",
            )

            ctx = _make_ctx(in_dir, out_dir, cache_dir, {"task": "both", "n_mfw": 100})
            ar.run(ctx)

            analysis = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
            self.assertIn("stylometry", analysis)
            stylo = analysis["stylometry"]
            self.assertEqual(stylo["mode"], "single_document")
            self.assertEqual(stylo["cross_document_delta"]["status"], "skipped")
            self.assertIn("univariate_profile", stylo)
            uni = stylo["univariate_profile"]
            self.assertGreater(uni["total_tokens"], 10)
            self.assertGreater(uni["type_token_ratio"], 0.0)
            self.assertGreaterEqual(uni["hapax_legomena_ratio"], 0.0)
            self.assertGreater(uni["avg_sentence_length_words"], 0.0)
            self.assertTrue(any("rel_per_1000" in item and "count" in item for item in uni["top_function_words"]))
            self.assertEqual(stylo["intra_document_rolling_delta"]["status"], "skipped")

            summary = (out_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("single-document fallback", summary.lower())
            self.assertIn("stylometry_mode", summary)

    def test_single_long_document_computes_intra_document_rolling_delta(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir, out_dir, cache_dir = root / "in", root / "out", root / "cache"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "al_hulwani_ushul_nahw.md").write_text(
                _build_al_hulwani_sample_markdown(min_words=4500),
                encoding="utf-8",
            )

            ctx = _make_ctx(in_dir, out_dir, cache_dir, {"task": "stylometry", "n_mfw": 100})
            ar.run(ctx)

            analysis = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
            self.assertIn("stylometry", analysis)
            stylo = analysis["stylometry"]
            self.assertEqual(stylo["mode"], "single_document")
            self.assertEqual(stylo["cross_document_delta"]["status"], "skipped")
            rolling = stylo["intra_document_rolling_delta"]
            self.assertEqual(rolling["status"], "computed")
            self.assertGreaterEqual(rolling["segment_count"], 5)
            segs = rolling["segments"]
            self.assertEqual(len(segs), rolling["segment_count"])
            self.assertIn(segs[0], rolling["distance_matrix"])
            self.assertEqual(rolling["distance_matrix"][segs[0]][segs[0]], 0.0)
            self.assertTrue(rolling["most_divergent_segment"]["segment"])


class TestBug3SanitizerPoetryGateAndSampling(unittest.TestCase):
    def test_sanitize_line_rejects_markdown_and_ocr_noise(self):
        rejected = [
            "# كتاب أصول النحو العربي",
            "## صفحة 1",
            "- **المصدر**: al_hulwani.pdf",
            "- محرك OCR: tesseract_ara_ocr",
            "0 0 7 : 0 0 3 ال ١",
            "ّ 1 202 ا لدم",
            "صفحة 12",
            "---",
        ]
        for line in rejected:
            self.assertIsNone(ar.sanitize_line(line), msg=f"Should reject: {line}")

        cleaned = ar.sanitize_line("\u200fوأبيض يستسقى الغمام بوجهه- ثمال اليتامى عصمة للأرامل ٠\u202e")
        self.assertEqual(cleaned, "وأبيض يستسقى الغمام بوجهه- ثمال اليتامى عصمة للأرامل")

    def test_poetry_gate_and_post_gate_even_sampling(self):
        sample_md = _build_al_hulwani_sample_markdown(min_words=400)
        raw_lines = [ln.strip() for ln in sample_md.splitlines() if ln.strip()]
        sanitized = [c for c in (ar.sanitize_line(ln) for ln in raw_lines) if c]
        self.assertEqual(ar.detect_input_mode(raw_lines, sanitized), "mixed_prose")

        candidates = ar.extract_candidate_verses(sanitized)
        self.assertTrue(any("وأبيض يستسقى الغمام بوجهه" in c for c in candidates))
        self.assertTrue(any("قِفَا نَبْكِ" in c for c in candidates))
        self.assertFalse(any("المبحث الثاني" in c for c in candidates))
        self.assertFalse(any("فهنا| هو اساس" in c for c in candidates))

        items = [f"verse_{i:02d}" for i in range(30)]
        sampled = ar.sample_evenly(items, 5)
        self.assertEqual(len(sampled), 5)
        self.assertEqual(sampled[0], "verse_00")
        self.assertEqual(sampled[-1], "verse_29")
        self.assertNotEqual(sampled, items[:5])


class TestBug4PhonologicalRules(unittest.TestCase):
    def test_non_al_tarif_words_not_reduced(self):
        non_al = [
            "الى", "إلى", "الا", "إلا", "اليه", "اليها", "اليهم", "اليك", "الينا",
            "الي", "الوان", "الفاظ", "القاء", "الحان", "الهام", "الله", "اللهم",
        ]
        for word in non_al:
            # Place as second word so hamzah-washl reduction would strip 'ا' if misclassified
            k = ar._kitabah_arudhiyyah(f"قال {word}")
            second = k.split()[1]
            self.assertTrue(
                second[0] in ("ا", "إ", "أ"),
                msg=f"Word '{word}' was wrongly reduced to '{second}' in '{k}'",
            )

    def test_ism_maushul_geminates_lam(self):
        k_start = ar._kitabah_arudhiyyah("الذي قال")
        self.assertTrue(k_start.startswith("أَلْلَذِي"), msg=k_start)
        k_mid = ar._kitabah_arudhiyyah("قال الذي حضر")
        self.assertIn("لْلَذِي", k_mid)
        self.assertNotIn("ذْذ", k_mid)

        k_ti = ar._kitabah_arudhiyyah("قالت التي حضرت")
        self.assertIn("لْلَتِي", k_ti)
        self.assertNotIn("تْت", k_ti)

        k_na = ar._kitabah_arudhiyyah("جاء الذين آمنوا")
        self.assertIn("لْلَذِينَ", k_na)

    def test_tanwin_manshub_deletes_orthographic_alif(self):
        k1 = ar._kitabah_arudhiyyah("كثيراً")
        self.assertNotIn("ا", k1)
        self.assertIn("نْ", k1)

        k2 = ar._kitabah_arudhiyyah("رحمةً")
        self.assertEqual(k2, "رحمتَنْ")

        k3 = ar._kitabah_arudhiyyah("سماءً")
        self.assertEqual(k3, "سماءَنْ")

    def test_non_arabic_stripped_and_pattern_never_starts_with_zero(self):
        noisy_inputs = [
            "ّ 1 202 ا لدم",
            "ْ 999 ABC الكتاب",
            "٠١٢٣ test نص عربي سليم",
        ]
        for txt in noisy_inputs:
            res = ar.scan_arabic_verse(txt)
            pat = res["pattern"].replace(" ", "")
            self.assertTrue(pat)
            self.assertFalse(pat.startswith("0"), msg=f"Pattern started with 0 for '{txt}': {pat}")

    def test_rawi_extraction_pure_arabic_letters_only(self):
        self.assertEqual(ar._extract_rawi("للأرامل"), "ل")
        self.assertEqual(ar._extract_rawi("بوجهها"), "ه")
        self.assertEqual(ar._extract_rawi("ثمال اليتامى عصمة للأرامل ٠١"), "ل")
        self.assertEqual(ar._extract_rawi("اس اوسرام يسوي ار سا اتير 5 f e"), "ر")

    def test_hemistich_splitter_rejects_ocr_pipe_in_prose_and_splits_true_verses(self):
        s, a, split_flag = ar.split_hemistichs("فهنا| هو اساس الاعتراف")
        self.assertFalse(split_flag)
        self.assertEqual(a, "")

        s2, a2, split_flag2 = ar.split_hemistichs("وأبيض يستسقى الغمام بوجهه- ثمال اليتامى عصمة للأرامل")
        self.assertTrue(split_flag2)
        self.assertEqual(s2, "وأبيض يستسقى الغمام بوجهه")
        self.assertEqual(a2, "ثمال اليتامى عصمة للأرامل")


class TestBug5ConfidenceCalibration(unittest.TestCase):
    def test_abu_talib_vs_ocr_noise_calibration(self):
        abu_talib_split = ar.scan_arabic_verse("وأبيض يستسقى الغمام بوجهه- ثمال اليتامى عصمة للأرامل")
        self.assertEqual(abu_talib_split["bahr"], "الطويل")
        self.assertEqual(abu_talib_split["rawi"], "ل")
        self.assertEqual(abu_talib_split["evaluation_mode"], "split_hemistich")
        self.assertEqual(abu_talib_split["vocalized_ratio"], 0.0)
        self.assertGreaterEqual(abu_talib_split["confidence"], 0.75)

        abu_talib_unsplit = ar.scan_arabic_verse("وأبيض يستسقى الغمام بوجهه ثمال اليتامى عصمة للأرامل")
        self.assertEqual(abu_talib_unsplit["bahr"], "الطويل")
        self.assertEqual(abu_talib_unsplit["evaluation_mode"], "midpoint_inferred")
        self.assertGreaterEqual(abu_talib_unsplit["confidence"], 0.75)

        abu_talib_voc = ar.scan_arabic_verse(
            "وَأَبْيَضُ يُسْتَسْقَى الغَمَامُ بِوَجْهِهِ *** ثِمَالُ اليَتَامَى عِصْمَةٌ لِلْأَرَامِلِ"
        )
        self.assertEqual(abu_talib_voc["bahr"], "الطويل")
        self.assertGreater(abu_talib_voc["confidence"], abu_talib_split["confidence"])

        ocr_noise = ar.scan_arabic_verse("اس اوسرام يسوي ار سا اتير 5")
        self.assertLess(ocr_noise["confidence"], 0.70)
        self.assertLess(ocr_noise["confidence"], abu_talib_split["confidence"])


class TestEndToEndAlHulwaniDryRun(unittest.TestCase):
    def test_end_to_end_al_hulwani_mixed_prose_and_single_doc_stylometry(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir, out_dir, cache_dir = root / "in", root / "out", root / "cache"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "al_hulwani_ushul_nahw.md").write_text(
                _build_al_hulwani_sample_markdown(min_words=4500),
                encoding="utf-8",
            )

            ctx = _make_ctx(in_dir, out_dir, cache_dir, {"task": "both", "n_mfw": 100})
            ar.run(ctx)

            analysis = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
            arudh = analysis["arudh"]
            self.assertEqual(arudh["input_mode_effective"], "mixed_prose")
            self.assertGreater(arudh["lines_total"], 200)
            self.assertGreater(arudh["verses_scanned"], 0)

            for v in arudh["verses"]:
                self.assertNotIn("## صفحة", v["original"])
                self.assertNotIn("0 0 7", v["original"])
                self.assertFalse(v["pattern"].replace(" ", "").startswith("0"))
                if v["rawi"]:
                    self.assertRegex(v["rawi"], r"^[\u0621-\u063A\u0641-\u064A]$")

            abu = [v for v in arudh["verses"] if "وأبيض يستسقى الغمام بوجهه" in v["original"]]
            self.assertTrue(abu)
            self.assertEqual(abu[0]["bahr"], "الطويل")
            self.assertEqual(abu[0]["rawi"], "ل")
            self.assertGreaterEqual(abu[0]["confidence"], 0.75)

            stylo = analysis["stylometry"]
            self.assertEqual(stylo["mode"], "single_document")
            self.assertEqual(stylo["cross_document_delta"]["status"], "skipped")
            self.assertEqual(stylo["intra_document_rolling_delta"]["status"], "computed")

            pdf_path = out_dir / "report.pdf"
            self.assertTrue(pdf_path.exists())
            if importlib.util.find_spec("fpdf") is not None and importlib.util.find_spec("pypdf") is not None:
                from pypdf import PdfReader  # type: ignore

                txt = "\n".join(p.extract_text() or "" for p in PdfReader(str(pdf_path)).pages)
                self.assertIn("الطويل", txt)
                self.assertIn("وأبيض", txt)


if __name__ == "__main__":
    unittest.main()
