"""Regression tests for Bagian A (Phase 0), Bagian B (Obsidian Vault), and Bagian C (Text Alignment)."""

from __future__ import annotations

import http.server
import json
import sys
import tempfile
import threading
import types
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "runner"), str(REPO_ROOT / "recipes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import colab_runner  # noqa: E402
import corpus_utils  # noqa: E402
import lab_text_alignment  # noqa: E402
import merge_corpora  # noqa: E402
import obsidian_ingest  # noqa: E402
import obsidian_render  # noqa: E402
import obsidian_semantics  # noqa: E402
import obsidian_vault_builder  # noqa: E402
import plot_utils  # noqa: E402
import shamela_bulk_export  # noqa: E402


class _FakeDriveIO:
    def __init__(self) -> None:
        self.drive_folder_ids = {"job_output": "fld_out"}
        self.files: dict[str, dict] = {}
        self._seq = 0
        self.deleted_ids: list[str] = []

    def upload_file_resumable(self, local_path: Path, parent_id: str, name: str | None = None, **kwargs):
        self._seq += 1
        fid = f"fid_{self._seq}"
        fname = name or local_path.name
        self.files[fid] = {"id": fid, "name": fname, "parent_id": parent_id, "bytes": local_path.read_bytes()}
        return {"id": fid, "name": fname}

    def list_files(self, parent_id: str, name_equals: str | None = None, page_size: int = 50):
        return [
            {"id": f["id"], "name": f["name"]}
            for f in self.files.values()
            if f["parent_id"] == parent_id and (name_equals is None or f["name"] == name_equals)
        ][:page_size]

    def delete_file(self, file_id: str):
        self.deleted_ids.append(file_id)
        self.files.pop(file_id, None)


class TestBagianAPhase0(unittest.TestCase):
    def test_shamela_metadata_fallback_empty_page_skip_frontmatter_and_cleanup(self):
        pages = {
            (23018, 1): {
                "text": "مقدمة المحقق في وصف النسخ الخطية المعتمدة في هذا الكتاب النحوي الجليل.",
                "citation": {"markdown": "[الكتاب لسيبويه (١/ ١)](https://shamela.ws/book/23018/1)"},
                "navigation": {"next_page_id": 2},
            },
            (23018, 2): {
                "text": "...........",
                "citation": {"markdown": "[الكتاب لسيبويه (١/ ٢)](https://shamela.ws/book/23018/2)"},
                "navigation": {"next_page_id": 3},
            },
            (23018, 3): {
                "text": "هذا باب علم ما الكلم من العربية فالكلم اسم وفعل وحرف جاء لمعنى.",
                "citation": {"markdown": "[الكتاب لسيبويه (١/ ٣)](https://shamela.ws/book/23018/3)"},
                "navigation": {"next_page_id": None},
            },
        }

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                args = body["params"]["arguments"]
                key = (int(args["book_id"]), int(args["page_id"]))
                resp = {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": pages[key]}}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode("utf-8"))

            def log_message(self, fmt, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                dio = _FakeDriveIO()
                out_dir = root / "output"
                out_dir.mkdir()
                (out_dir / "_checkpoint.json").write_text("{}", encoding="utf-8")
                ctx = SimpleNamespace(
                    job_id="job_a1",
                    recipe="shamela_bulk_export",
                    params={
                        "source": "shamela_mcp",
                        "book_ids": ["23018"],
                        "max_pages": 10,
                        "formats": ["jsonl", "markdown"],
                    },
                    input_dir=root / "input",
                    output_dir=out_dir,
                    cache_dir=root / "cache",
                    drive_io=dio,
                    tokens={"shamela_mcp_url": f"http://127.0.0.1:{srv.server_port}/mcp"},
                    checkpoint={},
                    save_checkpoint=lambda d: None,
                    report_progress=lambda pct, msg, lvl="info": None,
                )
                with patch.object(shamela_bulk_export, "DEFAULT_DELAY_MIN_SEC", 0.0), patch.object(
                    shamela_bulk_export, "DEFAULT_DELAY_MAX_SEC", 0.0
                ):
                    shamela_bulk_export.run(ctx)

                rows = [json.loads(ln) for ln in (out_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
                # Dot-only page 2 skipped, pagination continued to page 3
                self.assertEqual([r["page"] for r in rows], [1, 3])
                self.assertEqual(rows[0]["author"], "سيبويه")
                self.assertEqual(rows[0]["death_ah"], 180)
                self.assertEqual(rows[0]["century_h"], 2)
                self.assertTrue(rows[0]["is_frontmatter"])
                self.assertFalse(rows[1]["is_frontmatter"])
                self.assertEqual(set(rows[0].keys()), set(corpus_utils.UNIFIED_CORPUS_FIELDS))

                # Transient checkpoint files moved to .tmp/ and cleaned from Drive job_output root
                self.assertFalse((out_dir / "_checkpoint.json").exists())
                self.assertEqual(list(out_dir.glob("partial_*.jsonl")), [])
                self.assertTrue((out_dir / ".tmp" / "_checkpoint.json").exists())
                self.assertTrue((out_dir / ".tmp" / "partial_23018.jsonl").exists())
                self.assertEqual(dio.files, {})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_colab_runner_skips_drive_input_for_shamela_mcp(self):
        self.assertTrue(colab_runner._should_skip_drive_input_download("shamela_bulk_export", {"source": "shamela_mcp"}))
        self.assertTrue(colab_runner._should_skip_drive_input_download("shamela_bulk_export", {}))
        self.assertFalse(colab_runner._should_skip_drive_input_download("shamela_bulk_export", {"source": "drive_dump"}))
        self.assertFalse(colab_runner._should_skip_drive_input_download("merge_corpora", {"source": "shamela_mcp"}))

    def test_merge_corpora_arabic_md_unique_nfc_schema_cleaning_and_repetition_warning(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "input"
            out_dir = root / "output"
            (in_dir / "source_01").mkdir(parents=True)
            (in_dir / "source_02").mkdir(parents=True)

            # Shamela JSONL source
            (in_dir / "source_01" / "corpus.jsonl").write_text(
                json.dumps(
                    {
                        "book_id": "23018",
                        "page_id": 1,
                        "juz": 1,
                        "page": 1,
                        "title": "الكتاب لسيبويه",
                        "text": "هذا باب علم ما الكلم من العربية فالكلم اسم وفعل وحرف.",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            # Two NFD Arabic .md files with trailing underscore + HTML/MathML + Telegram URL + repetition loop + dot page
            nfd_name_1 = unicodedata.normalize("NFD", "أدب_الكاتب_.md")
            nfd_name_2 = unicodedata.normalize("NFD", "أسرار_البلاغة_.md")
            (in_dir / "source_02" / nfd_name_1).write_text(
                "---\n"
                f'book_id: "{unicodedata.normalize("NFD", "أدب_الكاتب_")}"\n'
                'title: "أدب الكاتب"\n'
                "---\n\n"
                "## [ج 1 / ص 1]\n"
                "<math><mi>x</mi></math><b>باب معرفة</b> اللغة<sup>1</sup> https://t.me/turats_books في كلام العرب.\n\n"
                "## [ج 1 / ص 2]\n"
                "...........\n",
                encoding="utf-8",
            )
            rep_words = " ".join(["الكلمة"] * 12)
            (in_dir / "source_02" / nfd_name_2).write_text(
                "---\n"
                'title: "أسرار البلاغة"\n'
                "---\n\n"
                f"في علم البيان والمعاني {rep_words} عند عبد القاهر الجرجاني.\n",
                encoding="utf-8",
            )

            ctx = SimpleNamespace(
                job_id="job_merge_fix",
                recipe="merge_corpora",
                params={"formats": ["jsonl", "markdown"]},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                report_progress=lambda pct, msg, level="info": None,
            )
            out_dir.mkdir()
            merge_corpora.run(ctx)

            self.assertFalse((out_dir / "book_unknown.md").exists())
            md_files = sorted(p.name for p in out_dir.glob("book_*.md"))
            self.assertEqual(len(md_files), 3)
            for name in md_files:
                self.assertEqual(name, unicodedata.normalize("NFC", name))

            rows = [json.loads(ln) for ln in (out_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 3)
            # Zero schema drift: identical keys for Shamela & .md
            key_sets = {frozenset(r.keys()) for r in rows}
            self.assertEqual(len(key_sets), 1)
            self.assertEqual(next(iter(key_sets)), frozenset(corpus_utils.UNIFIED_CORPUS_FIELDS))

            for r in rows:
                self.assertEqual(r["book_id"], unicodedata.normalize("NFC", r["book_id"]))
                self.assertFalse(r["book_id"].endswith("_"))
                self.assertNotIn("<math", r["text"])
                self.assertNotIn("<sup", r["text"])
                self.assertNotIn("<b>", r["text"])
                self.assertNotIn("t.me/", r["text"])
                self.assertTrue(r["author"])
                self.assertIsNotNone(r["death_ah"])

            manifest = json.loads((out_dir / "index_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["filtered_short_pages"], 1)
            self.assertTrue(any("repetition loop" in w for w in manifest["warnings"]))


class TestBagianBObsidianVault(unittest.TestCase):
    def test_strip_html_stopwords_nfc_word_boundary_slug_manifest_and_adaptive_links(self):
        # 1. NFD -> NFC and word-boundary truncation (never cuts mid-Arabic-word)
        nfd_title = unicodedata.normalize("NFD", "أصول الفقه العربي الميسر في القواعد الأصولية")
        slug = obsidian_ingest.sanitize_obsidian_slug(nfd_title, max_len=36)
        self.assertEqual(slug, unicodedata.normalize("NFC", slug))
        allowed_words = set(unicodedata.normalize("NFC", nfd_title).split())
        for part in slug.split("_"):
            self.assertIn(part, allowed_words)

        # 2. Manifest source_type ('markdown_ocr' vs 'shamela') and author preserved
        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td)
            (src_dir / "index_manifest.json").write_text(
                json.dumps(
                    {
                        "books_metadata": {
                            "b_ocr": {
                                "book_id": "b_ocr",
                                "book_title": "البيان في اللغة",
                                "author": "أبو بكر الكاتب",
                                "source_type": "markdown_ocr",
                            }
                        }
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (src_dir / "corpus.jsonl").write_text(
                json.dumps(
                    {
                        "book_id": "b_ocr",
                        "page_id": 1,
                        "juz": 1,
                        "page": 1,
                        "title": "البيان في اللغة",
                        "author": "",
                        "text": "<math><mi>x</mi></math> كيف الذي التي في على من إلى هذا ذلك البلاغة والفصاحة.",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            books = obsidian_ingest.ingest_sources([src_dir], split_strategy="auto", max_section_chars=4000)
            self.assertEqual(len(books), 1)
            self.assertEqual(books[0].source_type, "markdown_ocr")
            self.assertEqual(books[0].author, "أبو بكر الكاتب")
            self.assertNotIn("<math", books[0].sections[0].text)

        # 3. Theme labels exclude <math> and Arabic stopwords
        secs = [
            obsidian_ingest.SectionRecord(
                "b1::0001", "b1", "كتاب أ", "", "markdown_ocr", 1, "Bagian 1", [],
                "<math><mi>x</mi></math> كيف الذي التي في على من إلى هذا ذلك البلاغة والبيان العربي", "s1",
            ),
            obsidian_ingest.SectionRecord(
                "b2::0001", "b2", "كتاب ب", "", "shamela", 1, "Bagian 1", [],
                "<math>y</math> كيف الذي التي في على من إلى هذا ذلك البلاغة والفصاحة العربية", "s2",
            ),
        ]
        emb = obsidian_semantics._l2_normalize(np.array([[1.0, 0.0], [0.60, 0.80]], dtype=np.float32))
        themes = obsidian_semantics.cluster_sections_into_themes(secs, emb, num_themes=1)
        label = themes[0].label
        for bad in ("math", "كيف", "الذي", "التي", "في", "على", "من", "إلى", "هذا", "ذلك"):
            self.assertNotIn(bad, label.lower())
        self.assertIn("البلاغة", label)

        # 4. Default min_similarity == 0.65 & adaptive fallback connects >= 20% of notes above 0.50 floor
        self.assertEqual(obsidian_semantics.DEFAULT_MIN_LINK_SIM, 0.65)
        stems = {"b1::0001": "b1_01", "b2::0001": "b2_01"}
        links = obsidian_semantics.build_cross_book_links(secs, emb, stems)
        self.assertEqual(len(links["b1::0001"]), 1)
        self.assertAlmostEqual(links["b1::0001"][0].similarity, 0.60, places=2)

        # 5. _prepare_embed_input strips harakat
        voc_sec = obsidian_ingest.SectionRecord(
            "b1::0002", "b1", "الْكِتَابُ", "", "shamela", 2, "بَابٌ", [], "هَذَا بَابُ الْعِلْمِ", "s3"
        )
        prep = obsidian_semantics._prepare_embed_input(voc_sec)
        self.assertNotIn("\u064E", prep)
        self.assertNotIn("\u0650", prep)


class TestBagianCTextAlignment(unittest.TestCase):
    def test_skip_toc_and_strip_html_before_chunking(self):
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td)
            rows = [
                {
                    "book_id": "1",
                    "page_id": 1,
                    "title": "الكتاب الأول",
                    "text": "فهرس الموضوعات<br>1. باب الكلام ....... 5<br>2. باب الاسم ....... 10<br>3. باب الفعل ....... 15<br>4. باب الحرف ....... 20<br>5. باب الإعراب ....... 25",
                },
                {
                    "book_id": "1",
                    "page_id": 2,
                    "title": "الكتاب الأول",
                    "text": "قال سيبويه<sup>١</sup>: هذا باب علم ما الكلم من العربية<br>فالكلم اسم وفعل وحرف.",
                },
                {
                    "book_id": "2",
                    "page_id": 1,
                    "title": "الكتاب الثاني",
                    "text": "قال المبرد<sup>2</sup>: الكلام في العربية ينقسم إلى اسم وفعل وحرف.",
                },
            ]
            (in_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

            passages_filtered = lab_text_alignment.load_multibook_corpus(in_dir, skip_toc=True)
            self.assertEqual(len(passages_filtered), 2)
            for p in passages_filtered:
                self.assertNotIn("فهرس الموضوعات", p["text"])
                self.assertNotIn("<sup", p["text"])
                self.assertNotIn("<br", p["text"])

            passages_unfiltered = lab_text_alignment.load_multibook_corpus(in_dir, skip_toc=False)
            self.assertEqual(len(passages_unfiltered), 3)

    def test_heatmap_arabic_labels_use_reshaper_and_bidi(self):
        fake_reshaper = types.ModuleType("arabic_reshaper")
        fake_reshaper.reshape = lambda s: f"RESHAPED({s})"
        fake_bidi_algo = types.ModuleType("bidi.algorithm")
        fake_bidi_algo.get_display = lambda s: f"BIDI({s})"
        fake_bidi = types.ModuleType("bidi")
        fake_bidi.algorithm = fake_bidi_algo

        captured_xticks: list[list[str]] = []
        captured_yticks: list[list[str]] = []

        class _FakeAx:
            def imshow(self, *a, **k):
                return object()

            def set_xticks(self, *a, **k):
                pass

            def set_yticks(self, *a, **k):
                pass

            def set_xticklabels(self, labels, **k):
                captured_xticks.append(list(labels))

            def set_yticklabels(self, labels, **k):
                captured_yticks.append(list(labels))

            def set_title(self, *a, **k):
                pass

            def hist(self, *a, **k):
                pass

            def axvline(self, *a, **k):
                pass

            def set_xlim(self, *a, **k):
                pass

            def set_xlabel(self, *a, **k):
                pass

            def set_ylabel(self, *a, **k):
                pass

            def legend(self, *a, **k):
                pass

        class _FakeFig:
            def colorbar(self, *a, **k):
                pass

            def tight_layout(self):
                pass

        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *a, **k: None
        fake_mpl.rcParams = {}
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = lambda *a, **k: (_FakeFig(), (_FakeAx(), _FakeAx()))
        fake_mpl.pyplot = fake_plt

        alignments = [
            {
                "source_book": unicodedata.normalize("NFD", "أدب الكاتب"),
                "target_book": "الخصائص",
                "combined_score": 0.85,
            }
            for _ in range(6)
        ]

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            expected_png = out_dir / "preview_chart.png"
            expected_png.write_bytes(b"PNG")
            with (
                patch.dict(
                    sys.modules,
                    {
                        "arabic_reshaper": fake_reshaper,
                        "bidi": fake_bidi,
                        "bidi.algorithm": fake_bidi_algo,
                        "matplotlib": fake_mpl,
                        "matplotlib.pyplot": fake_plt,
                    },
                ),
                patch.object(lab_text_alignment, "ensure_arabic_shaping_libs", return_value=True) as mock_ensure,
                patch.object(lab_text_alignment, "configure_arabic_matplotlib", return_value="Amiri"),
                patch.object(lab_text_alignment, "save_figure_safely", return_value=expected_png),
            ):
                res = lab_text_alignment._render_alignment_matrix_chart(
                    alignments,
                    [unicodedata.normalize("NFD", "أدب الكاتب"), "الخصائص"],
                    out_dir,
                )
            self.assertEqual(res, expected_png)
            self.assertTrue(mock_ensure.called)
            self.assertEqual(len(captured_xticks), 1)
            self.assertEqual(len(captured_yticks), 1)
            for lbl in captured_xticks[0] + captured_yticks[0]:
                self.assertTrue(lbl.startswith("BIDI(RESHAPED("))


if __name__ == "__main__":
    unittest.main()
