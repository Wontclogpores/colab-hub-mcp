"""Regression test suite for Patch V3.1 (Meja F, G, H, I, J & shared reporting/metadata)."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "runner"))
if str(REPO_ROOT / "recipes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "recipes"))

import corpus_utils  # noqa: E402
import lab_balaghah_rhetoric  # noqa: E402
import lab_comparative_semitic  # noqa: E402
import lab_nahwu_syntax_profiler  # noqa: E402
import lab_qiraat_phonology  # noqa: E402
import lab_tahqiq_stemma  # noqa: E402
import reporting  # noqa: E402


def _make_ctx(tmp: Path, recipe: str, params: dict):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    progress: list[tuple] = []
    ctx = SimpleNamespace(
        job_id=f"job_v31_{recipe}",
        recipe=recipe,
        params=params,
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        tokens={},
        cache_hf_to_drive=False,
        drive_io=None,
        report_progress=lambda pct, msg, level="info": progress.append((pct, msg, level)),
        load_checkpoint=lambda: {},
        save_checkpoint=lambda _d: None,
    )
    return ctx, progress


class TestPatchV31MejaH(unittest.TestCase):
    def test_morph_stemmer_catches_common_arabic_derivations(self):
        cases = {
            "العلم": "علم",
            "يعلم": "علم",
            "عالم": "علم",
            "معلوم": "علم",
            "العلماء": "علم",
            "عمل": "عمل",
            "يعمل": "عمل",
            "مستعمل": "عمل",
            "قلب": "قلب",
            "ينقلب": "قلب",
            "يتقلب": "قلب",
            "تقاليب": "قلب",
            "قبل": "قبل",
            "مقابل": "قبل",
            "استقبال": "قبل",
            "كتب": "كتب",
            "كتاب": "كتب",
            "مكتوب": "كتب",
            "قالوا": "قول",
            "وقيل": "قول",
            "كتبت": "كتب",
        }
        for tok, expected in cases.items():
            self.assertEqual(
                lab_comparative_semitic.extract_arabic_root(tok, use_camel=False),
                expected,
                msg=f"Failed root extraction for {tok}",
            )

    def test_per_root_extraction_avoids_qwl_starvation_and_runs_monte_carlo(self):
        records = []
        # 20 pages where 'قول' (قال) co-occurs with 'قلب'/'قبل' and 'علم'/'عمل'
        for i in range(6):
            records.append(
                {
                    "page_id": f"p_qlb_{i}",
                    "citation": f"[مقاييس، ص {i + 1}]",
                    "text": f"قال ابن فارس: القلب يدل على التحويل، والقبول من قبل، والشمس والقمر في السماء {i}",
                }
            )
            records.append(
                {
                    "page_id": f"p_qbl_{i}",
                    "citation": f"[مقاييس، ص {i + 20}]",
                    "text": f"قال ابن فارس: المقابل والاستقبال من قبل، والجبل والبحر والنجم {i}",
                }
            )
            records.append(
                {
                    "page_id": f"p_ilm_{i}",
                    "citation": f"[مقاييس، ص {i + 40}]",
                    "text": f"قال ابن فارس: العلم والمعلوم والعلماء، والذهب والفضة والماء {i}",
                }
            )
            records.append(
                {
                    "page_id": f"p_aml_{i}",
                    "citation": f"[مقاييس، ص {i + 60}]",
                    "text": f"قال ابن فارس: العمل ويعمل والمستعمل، والسيف والرمح والطير {i}",
                }
            )
        for i in range(12):
            records.append(
                {
                    "page_id": f"p_bg_{i}",
                    "citation": f"[مقاييس، ص {i + 80}]",
                    "text": f"باب الحرف واللفظ والنحو والصرف والليل والنهار والنور والظلام {i}",
                }
            )

        grouped, _counts, _bg = lab_comparative_semitic._extract_contexts_from_corpus(
            records, target_roots=["قول", "قلب", "علم"]
        )
        # Verify per-root passage dedup (no passage_id repeated within a single root's permutations)
        for root in ("قول", "قلب", "علم"):
            pids = [it["passage_id"] for items in grouped[root].values() for it in items]
            self.assertEqual(len(pids), len(set(pids)), msg=f"Duplicate passage_id in root {root}")
        self.assertGreaterEqual(len(grouped["قلب"]["قلب"]), 5)
        self.assertGreaterEqual(len(grouped["قلب"]["قبل"]), 5)
        self.assertGreaterEqual(len(grouped["علم"]["علم"]), 5)
        self.assertGreaterEqual(len(grouped["علم"]["عمل"]), 5)

        with tempfile.TemporaryDirectory() as td:
            ctx, progress = _make_ctx(
                Path(td),
                "lab_comparative_semitic",
                {"mode": "ishtiqaaq_akbar", "target_roots": ["قلب", "علم", "كتب"], "n_permutations": 100},
            )
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

            def fake_embed(texts: list[str], _m: str, _c: Path) -> np.ndarray:
                rng = np.random.default_rng(11)
                return lab_comparative_semitic._l2_normalize_rows(
                    rng.normal(size=(len(texts), 16)).astype(np.float32)
                )

            lab_comparative_semitic.run(ctx, embed_fn=fake_embed)
            analysis = json.loads((ctx.output_dir / "semitic_analysis.json").read_text(encoding="utf-8"))
            self.assertIn("t_model_load_s", analysis["timings"])
            self.assertTrue(any("تقاليب الاشتقاق الأكبر" in m for _, m, _ in progress))
            self.assertFalse(any("تقاليد الاشتقاق الأكبر" in m for _, m, _ in progress))

            by_root = {r["root"]: r for r in analysis["ishtiqaaq_akbar"]["roots"]}
            self.assertEqual(by_root["قلب"]["status"], "evaluated")
            self.assertGreaterEqual(by_root["قلب"]["active_permutations"], 2)
            self.assertIsNotNone(by_root["قلب"]["cohesion_score"])
            self.assertIsNotNone(by_root["قلب"]["p_value"])

            # Root with 0 contexts -> insufficient_data + null metrics (never 0.0 / 1.0)
            self.assertEqual(by_root["كتب"]["status"], "insufficient_data")
            self.assertEqual(by_root["كتب"]["active_permutations"], 0)
            for k in ("cohesion_score", "null_mean", "null_std", "z_score", "cohens_d", "p_value"):
                self.assertIsNone(by_root["كتب"][k], msg=f"Expected None for {k} when insufficient_data")

    def test_jalur_a_excludes_loanwords_from_distance_matrix_and_null_mean_similarity(self):
        # Empty cognate entry -> mean_similarity is None
        _, empty_summary = lab_comparative_semitic.run_cognate_alignment([], ["ar", "gez"])
        self.assertIsNone(empty_summary["mean_similarity"])

        # Entry with loanword Ge'ez (ዓለም, ከተበ) -> excluded from language_distance_matrix
        entries = [
            lab_comparative_semitic.project_arabic_root_to_semitic("علم", ["ar", "he", "gez"]),
            lab_comparative_semitic.project_arabic_root_to_semitic("كتب", ["ar", "he", "gez"]),
        ]
        _, summary = lab_comparative_semitic.run_cognate_alignment(entries, ["ar", "he", "gez"])
        mat = summary["language_distance_matrix"]
        self.assertIsNotNone(mat["ar"]["he"])
        self.assertIsNone(mat["ar"]["gez"])
        self.assertIsNone(mat["he"]["gez"])

    def test_markdown_table_parser_and_fpdf_native_table_rendering(self):
        body = (
            "| Root | Active Perms | Cohesion | p-value |\n"
            "| :--- | :---: | :---: | :---: |\n"
            "| `قلب` | 2 | 0.8123 | 0.0120 |\n"
            "| `كتب` | 0 | N/A | N/A |\n"
        )
        blocks = reporting._parse_markdown_body_blocks(body)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0][0], "table")
        tbl = blocks[0][1]
        self.assertEqual(tbl["headers"], ["Root", "Active Perms", "Cohesion", "p-value"])
        self.assertEqual(tbl["rows"][0], ["قلب", "2", "0.8123", "0.0120"])
        self.assertEqual(tbl["rows"][1], ["كتب", "0", "N/A", "N/A"])

        # Minimal stdlib PDF fallback also must not leak raw '| :--- |' separator lines
        with tempfile.TemporaryDirectory() as td:
            out_pdf = reporting._write_minimal_pdf(Path(td) / "minimal.pdf", "Test", [("Table", body)])
            raw_pdf = out_pdf.read_bytes().decode("latin-1", errors="ignore")
            self.assertNotIn(":---", raw_pdf)

        # Mocked fpdf2 native table rendering: draws rects, shapes Arabic cells, zero raw '| :--- |'
        rendered_cells: list[str] = []
        drawn_rects: list[tuple] = []

        class _FakeFPDF:
            def __init__(self, format="A4"):
                self.epw = 180.0
                self.l_margin = 15.0
                self.page_break_trigger = 270.0
                self.auto_page_break = True
                self.b_margin = 15.0
                self._y = 20.0

            def set_auto_page_break(self, auto, margin=15.0):
                self.auto_page_break = auto
                self.b_margin = margin

            def set_margins(self, *_a):
                pass

            def add_page(self):
                self._y = 20.0

            def add_font(self, *_a, **_k):
                pass

            def set_font(self, *_a, **_k):
                pass

            def set_fallback_fonts(self, *_a):
                pass

            def set_x(self, *_a):
                pass

            def set_xy(self, *_a):
                pass

            def get_y(self):
                return self._y

            def set_y(self, y):
                self._y = y

            def ln(self, h=5.0):
                self._y += h

            def set_draw_color(self, *_a):
                pass

            def set_fill_color(self, *_a):
                pass

            def rect(self, *args, **kwargs):
                drawn_rects.append((args, kwargs))

            def multi_cell(self, _w, _h, txt="", dry_run=False, split_only=False, **_k):
                if dry_run or split_only:
                    return [txt]
                rendered_cells.append(txt)
                return []

            def output(self, path):
                Path(path).write_bytes(b"%PDF-1.4\n")

        fake_fpdf_mod = types.ModuleType("fpdf")
        fake_fpdf_mod.FPDF = _FakeFPDF
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "report.pdf"
            with (
                mock.patch.dict(sys.modules, {"fpdf": fake_fpdf_mod}),
                mock.patch.object(reporting, "shape_arabic_text", side_effect=lambda s: f"SHAPED({s})") as mock_shape,
            ):
                ok = reporting._render_pdf_fpdf2(out_p, "Meja H", [("Stats", body)], None, True, Path(td) / "Amiri.ttf")
            self.assertTrue(ok)
            self.assertGreaterEqual(len(drawn_rects), 12)  # 3 rows x 4 cols
            self.assertTrue(any("SHAPED(قلب)" in c for c in rendered_cells))
            self.assertFalse(any(":---" in c or "| Root |" in c for c in rendered_cells))
            self.assertTrue(mock_shape.called)


class TestPatchV31MejaG(unittest.TestCase):
    def test_shamela_metadata_fixes_9986_and_14246(self):
        m_khasais = corpus_utils.lookup_classical_book_metadata(book_id="9986", title="الخصائص")
        self.assertEqual(m_khasais["author"], "أبو الفتح عثمان بن جني")
        self.assertEqual(m_khasais["death_ah"], 392)
        self.assertEqual(m_khasais["century_h"], 4)

        m_iqtirah = corpus_utils.lookup_classical_book_metadata(book_id="14246", title="الاقتراح في أصول النحو")
        self.assertEqual(m_iqtirah["author"], "جلال الدين السيوطي")
        self.assertEqual(m_iqtirah["death_ah"], 911)
        self.assertEqual(m_iqtirah["century_h"], 10)

        rec = corpus_utils.normalize_corpus_record({"book_id": "14246", "author": "unknown_author", "text": "أصول النحو"})
        self.assertEqual(rec["author"], "جلال الدين السيوطي")
        self.assertEqual(rec["century_h"], 10)

    def test_hal_filters_naqisah_mashdar_inna_haythu_and_lexical_quotes(self):
        detect = lab_nahwu_syntax_profiler.detect_constructions

        # 1. Khabar mashdar كون/صيرورة/أصباح (لكونه مختصا)
        w_kawn = [
            {"id": 1, "text": "وذلك", "lemma": "ذلك", "upos": "DET", "head": 2, "deprel": "nsubj"},
            {"id": 2, "text": "لكونه", "lemma": "كون", "upos": "NOUN", "head": 0, "deprel": "root"},
            {"id": 3, "text": "مختصا", "lemma": "مختص", "upos": "ADJ", "head": 2, "deprel": "xcomp"},
        ]
        self.assertEqual(detect(w_kawn, enabled=("hal",)), [])

        # 2. Isim/khabar إنّ/أنّ (عائدا)
        w_inna = [
            {"id": 1, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "أن", "lemma": "أن", "upos": "SCONJ", "head": 4, "deprel": "mark"},
            {"id": 3, "text": "الضمير", "lemma": "ضمير", "upos": "NOUN", "head": 4, "deprel": "nsubj"},
            {"id": 4, "text": "عائدا", "lemma": "عائد", "upos": "ADJ", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_inna, enabled=("hal",)), [])

        # 3. Verb right after حيث/إذ (حيث يجب)
        w_haythu = [
            {"id": 1, "text": "يقع", "lemma": "وقع", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "حيث", "lemma": "حيث", "upos": "SCONJ", "head": 3, "deprel": "mark"},
            {"id": 3, "text": "يجب", "lemma": "وجب", "upos": "VERB", "feats": "Aspect=Imp", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_haythu, enabled=("hal",)), [])

        # 4. Quoted lexical citation ("بزا يبزو")
        w_quote = [
            {"id": 1, "text": "يقال", "lemma": "قال", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": '"بزا', "lemma": "بزا", "upos": "VERB", "head": 1, "deprel": "ccomp"},
            {"id": 3, "text": 'يبزو"', "lemma": "بزا", "upos": "VERB", "feats": "Aspect=Imp", "head": 2, "deprel": "advcl"},
        ]
        self.assertEqual(detect(w_quote, enabled=("hal",)), [])

    def test_ism_syart_recall_and_taqdim_syart_blocking(self):
        detect = lab_nahwu_syntax_profiler.detect_constructions

        # من عرف أنس ومن جهل استوحش (without Stanza advcl attachment)
        w_arafa = [
            {"id": 1, "text": "من", "lemma": "من", "upos": "DET", "head": 2, "deprel": "nsubj"},
            {"id": 2, "text": "عرف", "lemma": "عرف", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 3, "text": "أنس", "lemma": "أنس", "upos": "VERB", "head": 2, "deprel": "parataxis"},
        ]
        syart_hits = detect(w_arafa, enabled=("syart",))
        self.assertEqual(len(syart_hits), 1)
        self.assertEqual(syart_hits[0]["subtype"], "ism_syart")

        # من كفي مؤونة الدنيا دخل الجنة -> syart hit, taqdim BLOCKED even standalone
        w_kufiya = [
            {"id": 1, "text": "من", "lemma": "من", "upos": "DET", "head": 2, "deprel": "nsubj"},
            {"id": 2, "text": "كفي", "lemma": "كفى", "upos": "VERB", "head": 5, "deprel": "obl"},
            {"id": 3, "text": "مؤونة", "lemma": "مؤونة", "upos": "NOUN", "head": 2, "deprel": "obj"},
            {"id": 4, "text": "الدنيا", "lemma": "دنيا", "upos": "NOUN", "head": 3, "deprel": "nmod"},
            {"id": 5, "text": "دخل", "lemma": "دخل", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 6, "text": "الجنة", "lemma": "جنة", "upos": "NOUN", "head": 5, "deprel": "obj"},
        ]
        self.assertEqual(detect(w_kufiya, enabled=("syart",))[0]["subtype"], "ism_syart")
        self.assertEqual(detect(w_kufiya, enabled=("taqdim",)), [])


class TestPatchV31MejaF(unittest.TestCase):
    def test_jinas_rejects_v3_isytiqaq_and_identical_voice_or_typo_pairs(self):
        fp_text = (
            "يشبه الشبه في المقام، ويعلم العلم في الكلام، والخبر عند المخبر، "
            "يتحرك كل متحرك، وجمع وتجمع القوم، ويشدد الشديد، ويجمع جميع الناس، "
            "فَلَقِيَ مثل لَقَي، وفيَتَصَوَّر كما يُتَصَوَّر."
        )
        res = lab_balaghah_rhetoric.detect_jinas(fp_text)
        self.assertEqual(res["jinas_tamm_count"], 0, msg=res["tamm_examples"])
        self.assertEqual(res["jinas_naqis_count"], 0, msg=res["naqis_examples"])

    def test_saj_rejects_li_proclitic_identical_pair(self):
        res = lab_balaghah_rhetoric.detect_saj("العقل ينطلق، واللسان لينطلق.")
        self.assertEqual(res["rhymed_clauses"], 0)

    def test_tibaq_rejects_shifa_marid_and_inline_footnote_before_muqabalah(self):
        text = "كان شفاء المريض قريبا. (١) راجع ٨٠/ ١ سيبويه: العلم والجهل والليل والنهار."
        res = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah(text)
        self.assertEqual(res["tibaq_count"], 0)
        self.assertEqual(res["muqabalah_count"], 0)

    def test_chart_hides_majaz_column_when_enable_majaz_llm_false(self):
        xtick_calls: list[list[str]] = []

        class _FakeAx:
            def bar(self, *_a, **_k):
                return []

            def barh(self, *_a, **_k):
                return []

            def set_xticks(self, *_a, **_k):
                pass

            def set_xticklabels(self, labels, **_k):
                xtick_calls.append(list(labels))

            def set_yticks(self, *_a, **_k):
                pass

            def set_yticklabels(self, *_a, **_k):
                pass

            def invert_yaxis(self):
                pass

            def set_ylim(self, *_a, **_k):
                pass

            def set_xlim(self, *_a, **_k):
                pass

            def set_ylabel(self, *_a, **_k):
                pass

            def set_xlabel(self, *_a, **_k):
                pass

            def set_title(self, *_a, **_k):
                pass

            def legend(self, *_a, **_k):
                pass

            def text(self, *_a, **_k):
                pass

        fake_fig = SimpleNamespace(tight_layout=lambda: None, colorbar=lambda *_a, **_k: None)
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_k: None
        fake_mpl.rcParams = {}
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = lambda *_a, **_k: (fake_fig, (_FakeAx(), _FakeAx()))
        fake_fm = types.ModuleType("matplotlib.font_manager")
        fake_fm.FontProperties = lambda **_k: None
        fake_mpl.pyplot = fake_plt

        rows = [
            {
                "group_key": "البيان والتبيين",
                "saj_density": 0.25,
                "jinas_per_100w": 1.1,
                "tibaq_per_100w": 0.8,
                "majaz_per_100w": 0.0,
                "matbu_score": 0.7,
                "masnu_score": 0.3,
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            expected = out_dir / "preview_chart.png"
            expected.write_bytes(b"PNG")
            with (
                mock.patch.dict(
                    sys.modules,
                    {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt, "matplotlib.font_manager": fake_fm},
                ),
                mock.patch.object(lab_balaghah_rhetoric, "configure_arabic_matplotlib", return_value="Amiri"),
                mock.patch.object(lab_balaghah_rhetoric, "find_arabic_font", return_value=None),
                mock.patch.object(lab_balaghah_rhetoric, "save_figure_safely", return_value=expected),
            ):
                lab_balaghah_rhetoric.render_balaghah_preview_chart(rows, out_dir, enable_majaz_llm=False)

        self.assertTrue(xtick_calls)
        self.assertEqual(len(xtick_calls[0]), 3)
        self.assertFalse(any("Majaz" in lbl for lbl in xtick_calls[0]))


class TestPatchV31MejaIJ(unittest.TestCase):
    def test_meja_i_apparatus_lemma_strips_attached_footnote_numbers(self):
        self.assertEqual(lab_tahqiq_stemma._clean_apparatus_lemma("محطوطاً(٢"), "محطوطاً")
        self.assertEqual(lab_tahqiq_stemma._clean_apparatus_lemma("الكلمة(١٢)."), "الكلمة")
        self.assertEqual(lab_tahqiq_stemma._clean_apparatus_lemma("النص[٣]،"), "النص")

    def test_meja_j_ibn_mujahid_negative_lookbehind_and_negated_attributions(self):
        # 1. ابن مجاهد must NOT count standalone مجاهد
        passages_q = [
            {
                "page_id": "qj_1",
                "book_title": "المحتسب",
                "page": 5,
                "text": "حكى ابن مجاهد في لغة تميم الإدغام.",
            }
        ]
        res_q = lab_qiraat_phonology.extract_lahajat_from_passages(passages_q)
        self.assertGreaterEqual(res_q["qurra_totals"].get("ابن مجاهد", 0), 1)
        self.assertEqual(res_q["qurra_totals"].get("مجاهد", 0), 0)

        # Standalone مجاهد still matches when accompanied by qiraat cue
        passages_q2 = [
            {
                "page_id": "qj_2",
                "book_title": "المحتسب",
                "page": 6,
                "text": "قرأ مجاهد بالهمز في لغة هذيل.",
            }
        ]
        res_q2 = lab_qiraat_phonology.extract_lahajat_from_passages(passages_q2)
        self.assertGreaterEqual(res_q2["qurra_totals"].get("مجاهد", 0), 1)

        # 2. Negated attribution clauses must NOT record active dialect
        passages_neg = [
            {
                "page_id": "neg_1",
                "book_title": "المحتسب",
                "page": 10,
                "text": "لا نعلم أنها رويت عن تميم في الإمالة. ولم يرو عن أهل الحجاز الإمالة.",
            },
            {
                "page_id": "neg_2",
                "book_title": "المحتسب",
                "page": 11,
                "text": "لم يرو عن قيس، بل هي لغة تميم في الإمالة.",
            },
        ]
        res_neg = lab_qiraat_phonology.extract_lahajat_from_passages(passages_neg)
        self.assertEqual(res_neg["tribe_totals"].get("حجاز", 0), 0)
        self.assertEqual(res_neg["tribe_totals"].get("قيس", 0), 0)
        self.assertEqual(res_neg["tribe_totals"].get("تميم", 0), 1)


if __name__ == "__main__":
    unittest.main()
