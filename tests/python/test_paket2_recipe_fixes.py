"""Comprehensive Paket 2 regression & synthetic benchmark tests for:
1. recipes/lab_tahqiq_stemma.py
2. recipes/lab_text_alignment.py
3. recipes/obsidian_vault_builder.py (+ obsidian_ingest, obsidian_semantics, obsidian_render)
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "runner"), str(REPO_ROOT / "recipes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lab_tahqiq_stemma  # noqa: E402
import lab_text_alignment  # noqa: E402
import obsidian_ingest  # noqa: E402
import obsidian_render  # noqa: E402
import obsidian_semantics  # noqa: E402
import obsidian_vault_builder  # noqa: E402


def _make_ctx(tmp: Path, recipe: str, params: dict):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    events = []

    def report_progress(pct, msg, level="info"):
        events.append((pct, msg, level))

    ctx = SimpleNamespace(
        job_id=f"job_{recipe}_paket2",
        recipe=recipe,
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
    return ctx, events


class TestLabTahqiqStemmaPaket2(unittest.TestCase):
    def test_3_witnesses_middle_saqt_paragraphs_50_tashif_and_no_ghost_witness(self):
        """Synthetic 3-witness test: 2-3 middle saqt paragraphs, 50 tashif words, Page N/HTML/URL, ghost files."""
        # 50 distinct tashif pairs (identical rasm, differing ijam dots)
        tashif_pairs = [
            ("نبت", "بنت"), ("ثبت", "نبت"), ("فيل", "قيل"), ("جبل", "حبل"), ("خبز", "جبر"),
            ("درس", "ذرس"), ("ربح", "زبح"), ("سعد", "شعد"), ("صبر", "ضبر"), ("طرب", "ظرب"),
            ("علم", "غلم"), ("فجر", "قجر"), ("بيت", "بين"), ("تاج", "ثاج"), ("حلم", "خلم"),
            ("دور", "ذور"), ("رمل", "زمل"), ("سمع", "شمع"), ("صدر", "ضدر"), ("طهر", "ظهر"),
            ("عسل", "غسل"), ("فرد", "قرد"), ("نجم", "بجم"), ("تعب", "ثعب"), ("جمل", "حمل"),
            ("حضر", "خضر"), ("دفع", "ذفع"), ("رسم", "زسم"), ("سحر", "شحر"), ("صرف", "ضرف"),
            ("طلب", "ظلب"), ("عمر", "غمر"), ("فهم", "قهم"), ("نهر", "بهر"), ("تجر", "ثجر"),
            ("جرح", "حرح"), ("حكم", "خكم"), ("دمع", "ذمع"), ("رفض", "زفض"), ("سفر", "شفر"),
            ("صنع", "ضنع"), ("طمس", "ظمس"), ("عهد", "غهد"), ("فصل", "قصل"), ("نشر", "بشر"),
            ("تلف", "ثلف"), ("جمع", "حمع"), ("حفظ", "خفظ"), ("دعا", "ذعا"), ("ركب", "زكب"),
        ]
        self.assertEqual(len(tashif_pairs), 50)

        # Build 7 paragraphs (~12-16 words each) where:
        # - Para 0, 1, 5, 6 carry the 50 tashif words in witness ب
        # - Para 2, 3, 4 are middle paragraphs dropped (saqt) in ب (3 saqt) and Para 2, 4 dropped in ج (2 saqt)
        base_words_for_tashif = [b for b, _ in tashif_pairs]
        wit_b_words_for_tashif = [w for _, w in tashif_pairs]

        def _make_para(chunk_words: list[str], prefix: str, suffix: str) -> str:
            return f"{prefix} " + " و ".join(chunk_words) + f" {suffix}"

        p0_base = _make_para(base_words_for_tashif[0:13], "قال الشيخ الأول في المسجد", "والسلام عليكم")
        p1_base = _make_para(base_words_for_tashif[13:26], "ثم ذكر المصنف الثاني في الكتاب", "بالحق المبين")
        p2_base = "الفصل الثالث في أصول الفقه والقياس الشرعي والاستدلال الصحيح عند الجمهور من العلماء الأوائل"
        p3_base = "الفصل الرابع في بيان القواعد الكلية والأحكام العملية المأخوذة من النصوص الشرعية القطعية"
        p4_base = "الفصل الخامس في مسائل الإجماع والاختلاف بين الفقهاء المتقدمين والمتأخرين في الأمصار"
        p5_base = _make_para(base_words_for_tashif[26:38], "وقال الفقيه السادس في الرسالة", "على الدوام")
        p6_base = _make_para(base_words_for_tashif[38:50], "وختم الإمام السابع كلامه في العلم", "والحمد لله")

        p0_b = _make_para(wit_b_words_for_tashif[0:13], "قال الشيخ الأول في المسجد", "والسلام عليكم")
        p1_b = _make_para(wit_b_words_for_tashif[13:26], "ثم ذكر المصنف الثاني في الكتاب", "بالحق المبين")
        p5_b = _make_para(wit_b_words_for_tashif[26:38], "وقال الفقيه السادس في الرسالة", "على الدوام")
        p6_b = _make_para(wit_b_words_for_tashif[38:50], "وختم الإمام السابع كلامه في العلم", "والحمد لله")

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, events = _make_ctx(
                tmp,
                "lab_tahqiq_stemma",
                {
                    "base_witness": "ms_a.md",
                    "witness_labels": {
                        "ms_a.md": "أ",
                        "ms_b.md": "ب",
                        "ms_c.md": "ج",
                    },
                    "export_apparatus_format": ["typst", "markdown"],
                },
            )

            # Base witness (أ) with <br>, <sup>, Page 50, and URL
            (ctx.input_dir / "ms_a.md").write_text(
                "\n\n".join(
                    [
                        f"Page 50\n{p0_base}<br>انظر https://example.org/ms<sup>1</sup>",
                        p1_base,
                        p2_base,
                        p3_base,
                        p4_base,
                        p5_base,
                        p6_base,
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            # Witness ب: 3 middle saqt paragraphs (p2, p3, p4 omitted) + 50 tashif words
            (ctx.input_dir / "ms_b.md").write_text(
                "\n\n".join([f"{p0_b}<br>انظر https://example.org/ms<sup>1</sup>", p1_b, p5_b, p6_b]) + "\n",
                encoding="utf-8",
            )
            # Witness ج: 2 middle saqt paragraphs (p2, p4 omitted) + Page 51 (must NOT trigger tahrif)
            (ctx.input_dir / "ms_c.md").write_text(
                "\n\n".join(
                    [
                        f"Page 51\n{p0_base}<br>انظر https://example.org/ms<sup>1</sup>",
                        p1_base,
                        p3_base,
                        p5_base,
                        p6_base,
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # Ghost / system files that MUST be excluded
            (ctx.input_dir / "ERROR_LOG.txt").write_text("Traceback error log text", encoding="utf-8")
            (ctx.input_dir / "SUMMARY_FOR_GEMINI.md").write_text("# Summary", encoding="utf-8")
            (ctx.input_dir / "run_debug.log").write_text("log line", encoding="utf-8")
            (ctx.input_dir / "_internal_notes.md").write_text("internal note", encoding="utf-8")
            (ctx.input_dir / "unlisted_extra.md").write_text("هذا ملف إضافي غير مدرج في القائمة", encoding="utf-8")

            lab_tahqiq_stemma.run(ctx)

            metrics = json.loads((ctx.output_dir / "stemma_metrics.json").read_text(encoding="utf-8"))
            # 1. Zero ghost witnesses
            self.assertEqual(len(metrics["witnesses"]), 3)
            self.assertEqual({w["siglum"] for w in metrics["witnesses"]}, {"أ", "ب", "ج"})
            self.assertTrue(any(lvl == "warn" and "unlisted_extra.md" in msg for _, msg, lvl in events))

            # 2. Tashif recall > 95% (>= 48 / 50)
            tashif_b = metrics["variant_counts_by_witness"]["ب"]["tashif"]
            self.assertGreaterEqual(tashif_b, 48, f"Expected >= 48/50 tashif recall, got {tashif_b}")

            # 3. Zero alignment drift & no giant 80-188 token loci in word-level variants
            variants = [
                json.loads(line)
                for line in (ctx.output_dir / "variants.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            word_loci = [
                v for v in variants
                if not any(c.get("sub_label") == "paragraph_saqt" for c in v["classifications"].values())
            ]
            for wl in word_loci:
                self.assertLessEqual(wl["token_end"] - wl["token_start"], 5)

            # Verify saqt paragraphs detected cleanly (3 for ب, 2 for ج)
            self.assertEqual(metrics["variant_counts_by_witness"]["ب"]["saqt"], 3)
            self.assertEqual(metrics["variant_counts_by_witness"]["ج"]["saqt"], 2)

            # 4. Page 50 vs Page 51 must NOT trigger tahrif
            self.assertEqual(metrics["variant_counts_by_witness"]["ج"]["tahrif"], 0)

            # 5. Typst critical edition formatting
            typ = (ctx.output_dir / "critical_edition.typ").read_text(encoding="utf-8")
            self.assertIn("بدل «", typ)
            self.assertIn("#linebreak()", typ)
            self.assertIn("#super[1]", typ)
            self.assertIn("#text(dir: ltr)[https:", typ)
            self.assertIn("example.org/ms", typ)
            self.assertIn("Page 50", typ)

            # 6. SUMMARY_FOR_GEMINI.md sample lines <= 220 chars
            summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            in_sample = False
            for ln in summary.splitlines():
                if ln.startswith("## Sampel"):
                    in_sample = True
                    continue
                if in_sample and ln.startswith("- "):
                    self.assertLessEqual(len(ln), 220)

    def test_strict_classification_and_denylist_without_whitelist(self):
        # Tashif must never fall through to taqdim_wa_takhir
        c = lab_tahqiq_stemma.classify_variant("مفرج", "مفرح")
        self.assertEqual(c["variant_type"], "tashif")
        self.assertNotEqual(c["sub_label"], "taqdim_wa_takhir")

        # Partial overlap lexical substitution is ibdal, NOT taqdim_wa_takhir
        c2 = lab_tahqiq_stemma.classify_variant("في المسجد الكبير", "في الجامع الكبير")
        self.assertEqual(c2["variant_type"], "ibdal_taqdim")
        self.assertEqual(c2["sub_label"], "ibdal")

        # Exact multiset permutation >= 2 words is taqdim_wa_takhir
        c3 = lab_tahqiq_stemma.classify_variant("الكتاب والسنة", "والسنة الكتاب")
        self.assertEqual(c3["sub_label"], "taqdim_wa_takhir")

        # Page 50 vs Page 51 ignored
        c4 = lab_tahqiq_stemma.classify_variant("Page 50", "Page 51")
        self.assertEqual(c4["variant_type"], "identical")
        self.assertEqual(c4["sub_label"], "ignored_metadata")

        # Denylist works even when witness_labels is None
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "a.md").write_text("النص الأول", encoding="utf-8")
            (d / "b.md").write_text("النص الثاني", encoding="utf-8")
            (d / "ERROR_LOG.txt").write_text("err", encoding="utf-8")
            (d / "SUMMARY_FOR_GEMINI.md").write_text("sum", encoding="utf-8")
            (d / "x.log").write_text("log", encoding="utf-8")
            (d / "_tmp.txt").write_text("tmp", encoding="utf-8")
            wits, _ = lab_tahqiq_stemma.load_witnesses(d)
            self.assertEqual([w["filename"] for w in wits], ["a.md", "b.md"])


class TestLabTextAlignmentPaket2(unittest.TestCase):
    def test_sliding_windows_default_threshold_and_stage1_semantic_sim(self):
        self.assertEqual(lab_text_alignment.DEFAULT_MIN_SEMANTIC_SIM, 0.60)

        # 220 words -> splits into 3 sliding windows of 120 words with 30-word overlap (stride 90)
        long_text = " ".join(f"كلمة{i}" for i in range(220))
        wins = lab_text_alignment.split_into_paragraph_windows(long_text, window_words=120, overlap_words=30)
        self.assertEqual(len(wins), 3)
        self.assertEqual(len(wins[0].split()), 120)
        # Overlap check: last 30 words of window 0 == first 30 words of window 1
        self.assertEqual(wins[0].split()[-30:], wins[1].split()[:30])

        # Stage 1 MinHash hit whose semantic_sim is below threshold (0.60 < 0.72) must STILL record actual 0.60, not 0.0
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _ = _make_ctx(
                tmp,
                "lab_text_alignment",
                {"min_ngram_jaccard": 0.35, "match_mode": "or"},
            )
            txt = "حدثنا عيسى بن هشام قال دخلنا بغداد في طلب العلم والأدب والبيان"
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"book_id": "b1", "title": "كتاب أ", "page": 1, "text": txt}, ensure_ascii=False),
                        json.dumps({"book_id": "b2", "title": "كتاب ب", "page": 1, "text": txt}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            def fake_embed(texts, model, cache):
                # Cosine similarity = 0.50 (< 0.60 threshold, so not in semantic_hits!)
                return np.array([[1.0, 0.0], [0.5, 0.8660254]], dtype=np.float32)

            lab_text_alignment.run(ctx, embed_fn=fake_embed)
            data = json.loads((ctx.output_dir / "alignments.json").read_text(encoding="utf-8"))
            self.assertEqual(data["min_semantic_sim"], 0.60)
            self.assertEqual(data["total_alignments"], 1)
            self.assertAlmostEqual(data["alignments"][0]["semantic_sim"], 0.5, places=4)

    def test_small_pair_chart_uses_horizontal_bar_and_ar_helper(self):
        barh_calls = []

        class _FakeAx:
            def __init__(self):
                self.transAxes = object()

            def barh(self, *args, **kwargs):
                barh_calls.append((args, kwargs))

            def axvline(self, *args, **kwargs):
                pass

            def set_yticks(self, *args, **kwargs):
                pass

            def set_yticklabels(self, *args, **kwargs):
                pass

            def set_xlim(self, *args, **kwargs):
                pass

            def set_xlabel(self, *args, **kwargs):
                pass

            def set_title(self, *args, **kwargs):
                pass

            def legend(self, *args, **kwargs):
                pass

            def grid(self, *args, **kwargs):
                pass

        class _FakeFig:
            def tight_layout(self):
                pass

        fake_ax = _FakeAx()
        fake_fig = _FakeFig()
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_k: None
        fake_mpl.rcParams = {}
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = lambda *a, **k: (fake_fig, fake_ax)
        fake_mpl.pyplot = fake_plt

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            expected_png = out_dir / "preview_chart.png"
            expected_png.write_bytes(b"PNG_OK")
            with (
                patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}),
                patch.object(lab_text_alignment, "configure_arabic_matplotlib", return_value="Amiri"),
                patch.object(lab_text_alignment, "save_figure_safely", return_value=expected_png) as mock_save,
                patch.object(lab_text_alignment, "ar", side_effect=lambda s, **_k: f"AR({s})") as mock_ar,
            ):
                res = lab_text_alignment._render_alignment_matrix_chart(
                    [
                        {
                            "source_book": "كتاب أ",
                            "target_book": "كتاب ب",
                            "source_citation": "[ص 1]",
                            "ngram_jaccard": 0.45,
                            "semantic_sim": 0.81,
                            "combined_score": 0.88,
                        }
                    ],
                    ["كتاب أ", "كتاب ب"],
                    out_dir,
                )
            self.assertEqual(res, expected_png)
            self.assertEqual(len(barh_calls), 2)
            self.assertTrue(mock_save.called)
            self.assertTrue(mock_ar.called)


class TestObsidianVaultBuilderPaket2(unittest.TestCase):
    def test_turats_headings_sanitization_stopwords_min_link_sim_and_rtl_css(self):
        # 1. All 10 Turats heading prefixes detected
        prefixes = ["باب", "فصل", "كتاب", "مقدمة", "المسألة", "مسألة", "مبحث", "تنبيه", "فائدة", "خاتمة"]
        for pfx in prefixes:
            self.assertIsNotNone(
                obsidian_ingest._ARABIC_CHAPTER_HEADING_RE.match(f"{pfx} في الأصول١٢:؟."),
                msg=f"Heading prefix not matched: {pfx}",
            )

        # 2. Sanitize Arabic-Indic footnote digits and punctuation from title and slug
        clean_title = obsidian_ingest.sanitize_turats_title("باب القياس١٢:؟.،")
        self.assertEqual(clean_title, "باب القياس")
        clean_slug = obsidian_ingest.sanitize_obsidian_slug("باب القياس١٢:؟.،")
        self.assertEqual(clean_slug, "باب_القياس")

        # 3. Turats stopwords excluded from TF-IDF theme names
        secs = [
            obsidian_ingest.SectionRecord(
                "b1::0001", "b1", "كتاب أ", "", "shamela", 1, "Bagian 1", [],
                "قال الله تعالى رحمه الله صلى الله عليه وسلم قوله بيتا باب فصل البلاغة والبيان", "s1"
            ),
            obsidian_ingest.SectionRecord(
                "b2::0001", "b2", "كتاب ب", "", "shamela", 1, "Bagian 1", [],
                "قال الله تعالى رحمه الله صلى الله عليه وسلم قوله بيتا باب فصل البلاغة والفصاحة", "s2"
            ),
        ]
        emb = np.array([[1.0, 0.0], [0.99, 0.14]], dtype=np.float32)
        emb = obsidian_semantics._l2_normalize(emb)
        themes = obsidian_semantics.cluster_sections_into_themes(secs, emb, num_themes=1)
        label = themes[0].label
        for sw in ("الله", "تعالى", "رحمه", "صلى", "عليه", "وسلم", "قال", "قوله", "بيتا", "باب", "فصل"):
            self.assertNotIn(sw, label.split())
        self.assertIn("البلاغة", label)

        # 4. min_link_sim default >= 0.65 filters out links below floor (0.45)
        self.assertEqual(obsidian_semantics.DEFAULT_MIN_LINK_SIM, 0.65)
        emb_low = np.array([[1.0, 0.0], [0.45, 0.893]], dtype=np.float32)
        emb_low = obsidian_semantics._l2_normalize(emb_low)
        stems = {"b1::0001": "b1_01", "b2::0001": "b2_01"}
        links_filtered = obsidian_semantics.build_cross_book_links(secs, emb_low, stems)
        self.assertEqual(links_filtered["b1::0001"], [])

        # 5. cssclasses: ["colab-hub-rtl"] in 00_Peta_Utama.md and 02_Peta_Tema/*.md
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td) / "Vault"
            books = [
                obsidian_ingest.BookDocument("b1", "كتاب أ", "", "shamela", [secs[0]]),
                obsidian_ingest.BookDocument("b2", "كتاب ب", "", "shamela", [secs[1]]),
            ]
            obsidian_render.render_vault(vdir, "Vault", books, themes, links_filtered, stems, rtl=True)
            home_md = (vdir / "00_Peta_Utama.md").read_text(encoding="utf-8")
            self.assertIn('cssclasses: ["colab-hub-rtl"]', home_md)
            tema_files = list((vdir / "02_Peta_Tema").glob("*.md"))
            self.assertTrue(tema_files)
            self.assertIn('cssclasses: ["colab-hub-rtl"]', tema_files[0].read_text(encoding="utf-8"))

    def test_obsidian_preview_chart_calls_plot_utils_ar(self):
        fake_ax = SimpleNamespace(
            imshow=lambda *a, **k: None,
            barh=lambda *a, **k: None,
            set_xticks=lambda *a, **k: None,
            set_yticks=lambda *a, **k: None,
            set_xticklabels=lambda *a, **k: None,
            set_yticklabels=lambda *a, **k: None,
            set_title=lambda *a, **k: None,
            set_xlabel=lambda *a, **k: None,
        )
        fake_fig = SimpleNamespace(suptitle=lambda *a, **k: None, colorbar=lambda *a, **k: None, tight_layout=lambda: None)
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_k: None
        fake_mpl.rcParams = {}
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = lambda *a, **k: (fake_fig, (fake_ax, fake_ax))
        fake_mpl.pyplot = fake_plt

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "preview_chart.png"
            out_png.write_bytes(b"PNG")
            books = [obsidian_ingest.BookDocument("b1", "كتاب الأصول", "", "shamela", [])]
            themes = [obsidian_semantics.ThemeCluster(1, "الفقه", "Tema_01", ["u1"])]
            with (
                patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}),
                patch.object(obsidian_vault_builder, "configure_arabic_matplotlib", return_value="Amiri"),
                patch.object(obsidian_vault_builder, "save_figure_safely", return_value=out_png),
                patch.object(obsidian_vault_builder, "ar", side_effect=lambda s, **_k: f"AR({s})") as mock_ar,
            ):
                obsidian_vault_builder._generate_preview_chart(out_png, "Vault", books, themes, 0)
            self.assertTrue(mock_ar.called)


if __name__ == "__main__":
    unittest.main()
