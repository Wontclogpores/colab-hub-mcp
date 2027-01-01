"""Unit tests for shared infrastructure fixes across merge_corpora, corpus_utils, plot_utils, and labs."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import time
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

import corpus_loader  # noqa: E402
import corpus_utils  # noqa: E402
import lab_diachronic_lexicon  # noqa: E402
import lab_text_alignment  # noqa: E402
import merge_corpora  # noqa: E402
import plot_utils  # noqa: E402
import reporting  # noqa: E402
from drive_io import DriveIO  # noqa: E402


def _make_ctx(tmp: Path, recipe: str, params=None, drive_io=None):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    events = []
    stages = []

    def report_progress(pct, msg, level="info"):
        events.append((pct, msg, level))

    def log_stage(stage, **kwargs):
        ev = {"stage": stage, **kwargs}
        stages.append(ev)
        return ev

    ctx = SimpleNamespace(
        job_id=f"job_{recipe}",
        recipe=recipe,
        params=params or {},
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        drive_io=drive_io,
        tokens={},
        cache_hf_to_drive=bool(drive_io is not None),
        report_progress=report_progress,
        log_stage=log_stage,
    )
    return ctx, events, stages


class TestMergeCorporaSharedFixes(unittest.TestCase):
    def test_markdown_and_text_ingestion_adapter_splits_headings_and_paragraphs(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _, _ = _make_ctx(tmp, "merge_corpora")

            # 1. Markdown file with YAML frontmatter and headings
            md_path = ctx.input_dir / "source_01" / "risalat_al_ghufran.md"
            md_path.parent.mkdir(parents=True)
            md_path.write_text(
                "---\n"
                'title: "رسالة الغفران"\n'
                'author: "أبو العلاء المعري"\n'
                "death_ah: 449\n"
                "---\n\n"
                "# رسالة الغفران\n\n"
                "## الباب الأول\n"
                "هذا نص القسم الأول من رسالة الغفران.\n\n"
                "## الباب الثاني\n"
                "هذا نص القسم الثاني وفيه فوائد لغوية.\n",
                encoding="utf-8",
            )

            # 2. Plain .txt file without headings (paragraph split, book_id from filename)
            txt_path = ctx.input_dir / "source_02" / "kitab_al_bayan.txt"
            txt_path.parent.mkdir(parents=True)
            txt_path.write_text(
                "الفقرة الأولى من كتاب البيان والتبيين للجاحظ.\n\n"
                "الفقرة الثانية في البلاغة والفصاحة العربية.\n",
                encoding="utf-8",
            )

            merge_corpora.run(ctx)

            lines = (ctx.output_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
            records = [json.loads(ln) for ln in lines]
            self.assertEqual(len(records), 4)

            by_book = {}
            for r in records:
                by_book.setdefault(r["book_id"], []).append(r)

            self.assertIn("risalat_al_ghufran", by_book)
            self.assertIn("kitab_al_bayan", by_book)
            self.assertEqual(len(by_book["risalat_al_ghufran"]), 2)
            self.assertEqual(by_book["risalat_al_ghufran"][0]["author"], "أبو العلاء المعري")
            self.assertEqual(by_book["risalat_al_ghufran"][0]["death_ah"], 449)
            self.assertEqual(by_book["risalat_al_ghufran"][0]["century_h"], 5)
            self.assertEqual(by_book["risalat_al_ghufran"][0]["chapter"], "الباب الأول")

            self.assertEqual(len(by_book["kitab_al_bayan"]), 2)
            self.assertEqual(by_book["kitab_al_bayan"][0]["page_id"], 1)
            self.assertEqual(by_book["kitab_al_bayan"][1]["page_id"], 2)

    def test_zero_record_source_logs_warning_and_strict_mode_raises(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, events, _ = _make_ctx(tmp, "merge_corpora")

            s1 = ctx.input_dir / "source_01"
            s2 = ctx.input_dir / "source_02"
            s1.mkdir(parents=True)
            s2.mkdir(parents=True)
            (s1 / "book_a.md").write_text("# كتاب أ\n\nهذا نص عربي صحيح من الكتاب الأول.\n", encoding="utf-8")
            # source_02 is empty -> 0 records!
            (ctx.input_dir / ".drive_sources.json").write_text(
                json.dumps(
                    [
                        {"source_dir": "source_01", "drive_ref": "drv_ok"},
                        {"source_dir": "source_02", "drive_ref": "drv_empty"},
                    ]
                ),
                encoding="utf-8",
            )

            merge_corpora.run(ctx)

            manifest = json.loads((ctx.output_dir / "index_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["zero_record_sources"]), 1)
            self.assertEqual(manifest["zero_record_sources"][0]["drive_ref"], "drv_empty")
            self.assertTrue(any("drv_empty" in w for w in manifest["warnings"]))

            summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("## Warnings", summary)
            self.assertIn("drv_empty", summary)
            self.assertTrue(any(lvl == "warn" and "drv_empty" in msg for _, msg, lvl in events))

            # strict_sources=True must raise ValueError
            ctx_strict, _, _ = _make_ctx(tmp / "strict", "merge_corpora", {"strict_sources": True})
            (ctx_strict.input_dir / "source_01").mkdir(parents=True)
            (ctx_strict.input_dir / "source_02").mkdir(parents=True)
            (ctx_strict.input_dir / "source_01" / "book_a.md").write_text("هذا نص عربي صحيح من الكتاب الأول", encoding="utf-8")
            (ctx_strict.input_dir / ".drive_sources.json").write_text(
                json.dumps(
                    [
                        {"source_dir": "source_01", "drive_ref": "drv_ok"},
                        {"source_dir": "source_02", "drive_ref": "drv_empty"},
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                merge_corpora.run(ctx_strict)

    def test_preserves_metadata_and_ignores_partials_when_corpus_jsonl_exists(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _, _ = _make_ctx(tmp, "merge_corpora")

            s1 = ctx.input_dir / "source_01"
            s1.mkdir(parents=True)
            # Folder has BOTH corpus.jsonl and partial_100.jsonl -> partial must be ignored!
            (s1 / "corpus.jsonl").write_text(
                json.dumps(
                    {
                        "book_id": "100",
                        "page_id": 1,
                        "title": "البيان والتبيين",
                        "author": "الجاحظ",
                        "death_ah": 255,
                        "century_h": 3,
                        "text": "هذا نص عربي محفوظ من ملف corpus.jsonl",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            (s1 / "partial_100.jsonl").write_text(
                json.dumps(
                    {
                        "book_id": "100",
                        "page_id": 99,
                        "author": "",
                        "death_ah": None,
                        "text": "يجب تجاهل هذا الملف الجزئي",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            # source_02 has book 100 page 2 with null/empty metadata + sidecar manifest
            s2 = ctx.input_dir / "source_02"
            s2.mkdir(parents=True)
            (s2 / "corpus.jsonl").write_text(
                json.dumps(
                    {
                        "book_id": "100",
                        "page_id": 2,
                        "author": "",
                        "death_ah": None,
                        "century_h": None,
                        "text": "هذه صفحة ثانية كاملة بلا ميتاداتا قديمة",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            merge_corpora.run(ctx)

            records = [
                json.loads(ln)
                for ln in (ctx.output_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            # Only 2 pages (partial_100.jsonl page 99 was ignored!)
            self.assertEqual([r["page_id"] for r in records], [1, 2])
            for r in records:
                self.assertEqual(r["author"], "الجاحظ")
                self.assertEqual(r["death_ah"], 255)
                self.assertEqual(r["century_h"], 3)

            manifest = json.loads((ctx.output_dir / "index_manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("source_01/partial_100.jsonl", manifest["source_files"])
            self.assertEqual(manifest["books_metadata"]["100"]["author"], "الجاحظ")
            self.assertEqual(manifest["books_metadata"]["100"]["death_ah"], 255)
            self.assertEqual(manifest["books_metadata"]["100"]["century_h"], 3)

    def test_drive_io_deduplicates_4x_drive_inputs(self):
        primary, extras = DriveIO.deduplicate_drive_refs(
            "https://drive.google.com/drive/folders/ABC123",
            [
                "ABC123",
                "https://drive.google.com/drive/folders/DEF456",
                "DEF456",
                "https://drive.google.com/file/d/GHI789/view",
                "GHI789",
            ],
        )
        self.assertEqual(primary, "https://drive.google.com/drive/folders/ABC123")
        self.assertEqual(
            extras,
            [
                "https://drive.google.com/drive/folders/DEF456",
                "https://drive.google.com/file/d/GHI789/view",
            ],
        )


class TestCorpusUtilsAndLoader(unittest.TestCase):
    def test_clean_shamela_text_removes_attached_footnotes_preserves_numbers(self):
        raw = "قال الجاحظ١٢ في البيان\u00A0والتبيين\u200B سنة ٥١٦ هـ (١/ ٣)   بلفظٍ٣."
        cleaned = corpus_utils.clean_shamela_text(raw)
        self.assertEqual(cleaned, "قال الجاحظ في البيان والتبيين سنة ٥١٦ هـ (١/ ٣) بلفظٍ.")

    def test_stratified_sample_pages_preserves_all_books(self):
        records = (
            [{"book_id": "b1", "page": i, "text": f"b1-{i}"} for i in range(1, 51)]
            + [{"book_id": "b2", "page": i, "text": f"b2-{i}"} for i in range(1, 21)]
            + [{"book_id": "b3", "page": i, "text": f"b3-{i}"} for i in range(1, 11)]
        )
        sampled = corpus_utils.stratified_sample_pages(records, max_pages=9, group_key="book_id")
        self.assertEqual(len(sampled), 9)
        counts = {}
        for r in sampled:
            counts[r["book_id"]] = counts.get(r["book_id"], 0) + 1
        self.assertEqual(counts, {"b1": 3, "b2": 3, "b3": 3})

    def test_corpus_loader_skip_frontmatter_and_stratified_sampling(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [
                {"book_id": "10", "page": 1, "chapter": "مقدمة المحقق", "text": "مقدمة المحقق حول المخطوطة."},
                {"book_id": "10", "page": 2, "text": "تصدير بقلم المحقق المعاصر."},
                {"book_id": "10", "page": 3, "text": "قال المؤلف١ في كتابه الأصلي هذا باب البلاغة."},
                {"book_id": "10", "page": 4, "text": "تابع المؤلف حديثه عن الفصاحة."},
                {"book_id": "20", "page": 1, "text": "ترجمة المؤلف بقلم الناشر الحديث."},
                {"book_id": "20", "page": 2, "text": "الحمد لله رب العالمين هذا متن الكتاب الثاني."},
                {"book_id": "20", "page": 3, "text": "فصل في المعاني والبيان."},
            ]
            (root / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

            loaded = corpus_loader.load_corpus_records(root, max_pages=2, skip_frontmatter=True)
            self.assertEqual(len(loaded), 2)
            self.assertEqual({r["book_id"] for r in loaded}, {"10", "20"})
            self.assertNotIn("١", loaded[0]["text"])
            self.assertTrue(all("مقدمة المحقق" not in r["text"] for r in loaded))


class TestPlotUtilsAndBottlenecks(unittest.TestCase):
    def test_ar_truncates_before_reshaping_and_bidi(self):
        calls = []
        fake_reshaper = types.ModuleType("arabic_reshaper")

        def fake_reshape(txt):
            calls.append(("reshape", txt))
            return f"R({txt})"

        fake_reshaper.reshape = fake_reshape

        fake_bidi = types.ModuleType("bidi")
        fake_bidi_alg = types.ModuleType("bidi.algorithm")

        def fake_get_display(txt):
            calls.append(("bidi", txt))
            return f"B({txt})"

        fake_bidi_alg.get_display = fake_get_display
        fake_bidi.algorithm = fake_bidi_alg

        with patch.dict(
            sys.modules,
            {
                "arabic_reshaper": fake_reshaper,
                "bidi": fake_bidi,
                "bidi.algorithm": fake_bidi_alg,
            },
        ):
            out = plot_utils.ar("مقامات بديع الزمان الهمذاني", max_len=10)

        self.assertEqual(calls[0][0], "reshape")
        self.assertTrue(calls[0][1].endswith("…"))
        self.assertLessEqual(len(calls[0][1]), 10)
        self.assertEqual(calls[1][0], "bidi")
        self.assertEqual(out, f"B(R({calls[0][1]}))")

    def test_configure_arabic_matplotlib_sets_amiri_and_dejavu(self):
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.rcParams = {}
        fake_fm = types.ModuleType("matplotlib.font_manager")
        fake_fm.fontManager = SimpleNamespace(addfont=lambda _p: None)
        fake_fm.FontProperties = lambda fname=None: SimpleNamespace(get_name=lambda: "Amiri")
        fake_mpl.font_manager = fake_fm

        with patch.dict(
            sys.modules,
            {"matplotlib": fake_mpl, "matplotlib.font_manager": fake_fm},
        ):
            with patch.object(reporting, "find_arabic_font", return_value=None):
                family = plot_utils.configure_arabic_matplotlib()

        self.assertEqual(family, "Amiri")
        self.assertEqual(fake_mpl.rcParams["font.sans-serif"], ["Amiri", "DejaVu Sans"])
        self.assertGreaterEqual(fake_mpl.rcParams["font.size"], 10)

    def test_ar_cleans_underscores_html_and_word_boundary_truncates(self):
        # Pure ASCII / Latin with underscore and HTML tags
        self.assertEqual(
            plot_utils.ar("<b>Kitab_al_Bayan</b> <math><mi>x</mi></math>"),
            "Kitab al Bayan x",
        )
        # Word-boundary truncation with Unicode ellipsis (never mid-Arabic word)
        calls = []
        fake_reshaper = types.ModuleType("arabic_reshaper")
        fake_reshaper.reshape = lambda s: (calls.append(("reshape", s)), f"R({s})")[1]
        fake_bidi = types.ModuleType("bidi")
        fake_bidi_alg = types.ModuleType("bidi.algorithm")
        fake_bidi_alg.get_display = lambda s, base_dir=None: (calls.append(("bidi", s, base_dir)), f"B({s})")[1]
        fake_bidi.algorithm = fake_bidi_alg

        with patch.dict(
            sys.modules,
            {"arabic_reshaper": fake_reshaper, "bidi": fake_bidi, "bidi.algorithm": fake_bidi_alg},
        ):
            out = plot_utils.ar("كتاب_البيان_والتبيين للجاحظ", max_len=14)
        self.assertTrue(calls[0][1].endswith("…"))
        self.assertEqual(calls[0][1], "كتاب البيان…")
        self.assertNotIn("_", calls[0][1])
        self.assertEqual(calls[1][2], "R")
        self.assertTrue(out.startswith("B(R("))

    def test_ar_mixed_ltr_leading_isolates_arabic_runs(self):
        fake_reshaper = types.ModuleType("arabic_reshaper")
        fake_reshaper.reshape = lambda s: f"R({s})"
        fake_bidi = types.ModuleType("bidi")
        fake_bidi_alg = types.ModuleType("bidi.algorithm")
        fake_bidi_alg.get_display = lambda s, base_dir=None: f"B({s})"
        fake_bidi.algorithm = fake_bidi_alg

        with patch.dict(
            sys.modules,
            {"arabic_reshaper": fake_reshaper, "bidi": fake_bidi, "bidi.algorithm": fake_bidi_alg},
        ):
            out = plot_utils.ar("Obsidian Vault: الفقه_الإسلامي (3 books)")
        self.assertEqual(out, "Obsidian Vault: B(R(الفقه الإسلامي)) (3 books)")

    def test_ar_skips_double_shaping_when_matplotlib_has_native_bidi(self):
        with patch.object(plot_utils, "_matplotlib_has_native_bidi", return_value=True):
            out = plot_utils.ar("قريش_العرب (14)")
        self.assertEqual(out, "قريش العرب (14)")

    def test_no_1x1_png_placeholder_on_plot_failure(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            stderr_buf = io.StringIO()
            with patch.dict(sys.modules, {"matplotlib": None}):
                with patch("sys.stderr", stderr_buf):
                    res = lab_text_alignment._render_alignment_matrix_chart(
                        [], ["كتاب"], out_dir
                    )
            self.assertIsNone(res)
            self.assertFalse((out_dir / "preview_chart.png").exists())
            self.assertIn("[plot_error]", stderr_buf.getvalue())

    def test_bge_m3_local_cache_skips_drive_sync(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            synced = []

            class _StubDriveIO:
                def sync_cache_bundle(self, bundle_name, dst_dir):
                    synced.append(bundle_name)
                    return True

            ctx, events, _ = _make_ctx(tmp, "lab_text_alignment", drive_io=_StubDriveIO())
            corpus = [
                {"book_id": "b1", "book_title": "الكتاب الأول", "page": 1, "text": "إن البيان في كلام العرب."},
                {"book_id": "b2", "book_title": "الكتاب الثاني", "page": 1, "text": "البيان في لسان العرب واضح."},
            ]
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in corpus) + "\n",
                encoding="utf-8",
            )
            # Pre-populate local Qwen3-Embedding-4B HF cache
            snap = ctx.cache_dir / "hf" / "hub" / "models--Qwen--Qwen3-Embedding-4B" / "snapshots" / "main"
            snap.mkdir(parents=True)
            (snap / "model.safetensors").write_bytes(b"weights")

            def fake_embed(texts, model_name, cache_dir):
                return np.array([[1.0, 0.0], [0.99, 0.1]], dtype=np.float32)

            lab_text_alignment.run(ctx, embed_fn=fake_embed)

            self.assertEqual(synced, [])
            self.assertTrue(any("Cache lokal" in msg for _, msg, _ in events))

    def test_pdf_render_timeout_and_no_webfont_fetch(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)

            def slow_fpdf(*_args, **_kwargs):
                time.sleep(0.5)
                return True

            with (
                patch.object(reporting, "_render_pdf_fpdf2", side_effect=slow_fpdf),
                patch.object(reporting, "find_arabic_font", return_value=out_dir / "Amiri.ttf"),
                patch("urllib.request.urlopen", side_effect=AssertionError("Must not fetch webfonts!")),
            ):
                pdf_path = reporting.render_report_pdf(
                    out_dir,
                    title="Test Timeout PDF",
                    sections=[("Sec", "Body text")],
                    rtl=True,
                    timeout_sec=0.1,
                )
            self.assertTrue(pdf_path.exists())
            self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF-"))

    def test_diachronic_lexicon_logs_savefig_and_pdf_separately(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, events, stages = _make_ctx(
                tmp,
                "lab_diachronic_lexicon",
                {"target_terms": ["عشق"], "group_by": "book", "min_cluster_size": 2},
            )
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"book_id": "b1", "book_title": "الزهرة", "page": 1, "text": "العشق داء يصيب القلب."}, ensure_ascii=False),
                        json.dumps({"book_id": "b1", "book_title": "الزهرة", "page": 2, "text": "العاشق ينشد في العشق."}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            fake_extract = lambda occ, _m, _d: np.ones((len(occ), 8), dtype=np.float32)
            with patch("urllib.request.urlopen", side_effect=AssertionError("Must not fetch webfonts!")):
                lab_diachronic_lexicon.run(ctx, extract_fn=fake_extract)

            stage_names = [s["stage"] for s in stages]
            self.assertIn("chart_savefig", stage_names)
            self.assertIn("pdf_render", stage_names)
            self.assertTrue(any("savefig" in msg for _, msg, _ in events))
            self.assertTrue(any("PDF" in msg for _, msg, _ in events))


if __name__ == "__main__":
    unittest.main()
