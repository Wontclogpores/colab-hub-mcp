import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import drive_io  # noqa: E402


class _MockDriveState:
    def __init__(self):
        self.files = {}
        self.deleted = []
        self.created_folders = []
        self.next_id = 1


def _start_mock_drive(state: _MockDriveState):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code, obj):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            parsed = urlparse(self.path)
            if parsed.path.endswith("/tokens"):
                return self._send_json(200, {"drive_access_token": "at_mock"})
            if "/upload/drive/v3/files" in parsed.path:
                meta = json.loads(raw.decode("utf-8")) if raw else {}
                fid = f"f_{state.next_id}"
                state.next_id += 1
                state.files[fid] = {
                    "id": fid,
                    "name": meta.get("name", "file"),
                    "mimeType": meta.get("mimeType", "application/octet-stream"),
                    "parents": meta.get("parents", []),
                    "bytes": b"",
                }
                self.send_response(200)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/upload/{fid}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if parsed.path.endswith("/drive/v3/files"):
                meta = json.loads(raw.decode("utf-8")) if raw else {}
                fid = f"fld_{state.next_id}"
                state.next_id += 1
                entry = {
                    "id": fid,
                    "name": meta.get("name", "folder"),
                    "mimeType": meta.get("mimeType", "application/vnd.google-apps.folder"),
                    "parents": meta.get("parents", []),
                    "bytes": b"",
                }
                state.files[fid] = entry
                state.created_folders.append(entry)
                return self._send_json(200, {"id": fid, "name": entry["name"]})
            return self._send_json(404, {"error": "not found"})

        def do_PUT(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            fid = self.path.rsplit("/", 1)[-1]
            state.files[fid]["bytes"] = raw
            return self._send_json(200, {"id": fid, "name": state.files[fid]["name"], "size": str(len(raw))})

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path.endswith("/drive/v3/files"):
                q = qs.get("q", [""])[0]
                matched = []
                for f in state.files.values():
                    if any(f"'{p}' in parents" in q for p in f.get("parents", [])):
                        if "name = '" in q:
                            expected = q.split("name = '", 1)[1].split("'", 1)[0]
                            if f["name"] != expected:
                                continue
                        matched.append(
                            {
                                "id": f["id"],
                                "name": f["name"],
                                "mimeType": f["mimeType"],
                                "size": str(len(f.get("bytes", b""))),
                            }
                        )
                return self._send_json(200, {"files": matched})
            if "/drive/v3/files/" in parsed.path:
                fid = parsed.path.rsplit("/", 1)[-1]
                f = state.files.get(fid)
                if not f:
                    return self._send_json(404, {"error": "not found"})
                if qs.get("alt") == ["media"]:
                    data = f.get("bytes", b"")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self._send_json(
                    200,
                    {
                        "id": f["id"],
                        "name": f["name"],
                        "mimeType": f["mimeType"],
                        "trashed": False,
                    },
                )
            return self._send_json(404, {"error": "not found"})

        def do_DELETE(self):
            fid = self.path.rsplit("/", 1)[-1]
            state.deleted.append(fid)
            state.files.pop(fid, None)
            self.send_response(204)
            self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


class TestWave2BatchAEnablers(unittest.TestCase):
    def test_shape_arabic_text_fallback_safe(self):
        import reporting

        out = reporting.shape_arabic_text("كتاب الخصائص لابن جني")
        self.assertIsInstance(out, str)
        self.assertGreater(len(out), 0)

    def test_save_preview_chart_enforces_size_cap(self):
        import reporting

        class _StubFig:
            def savefig(self, path, dpi=150, bbox_inches="tight", **kwargs):
                # Higher DPI writes deliberately oversized bytes; lower DPI writes compact bytes
                size = int(dpi * 600)
                Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + (b"0" * size))

        with tempfile.TemporaryDirectory() as td:
            out_path = reporting.save_preview_chart(
                _StubFig(), Path(td), filename="preview_chart.png", max_bytes=50_000
            )
            self.assertTrue(out_path.exists())
            self.assertLessEqual(out_path.stat().st_size, 50_000)

    def test_render_report_pdf_emits_valid_pdf_header(self):
        import reporting

        with tempfile.TemporaryDirectory() as td:
            pdf_path = reporting.render_report_pdf(
                Path(td),
                title="Colab-Hub Wave 2 Report",
                sections=[("Overview", "Rows: 1200\nColumns: 8"), ("Arabic Sample", "بسم الله الرحمن الرحيم")],
                rtl=True,
            )
            self.assertTrue(pdf_path.exists())
            raw = pdf_path.read_bytes()
            self.assertTrue(raw.startswith(b"%PDF-"))
            self.assertIn(b"%%EOF", raw[-64:])

    def test_write_summary_markdown_formats_sections(self):
        import reporting

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            (out / "output.parquet").write_bytes(b"PAR1")
            md = reporting.write_summary_markdown(
                out,
                title="Data Crunch Report",
                metadata={"rows": 500, "sql_query": "SELECT * FROM data"},
                highlights=["Top category: Fiqh (42%)", "Null rate < 0.5%"],
                notes=["Charts generated at 150 DPI."],
            )
            txt = md.read_text(encoding="utf-8")
            self.assertIn("# Data Crunch Report", txt)
            self.assertIn("## Metadata", txt)
            self.assertIn("`rows`: `500`", txt)
            self.assertIn("## Key Findings", txt)
            self.assertIn("Top category: Fiqh (42%)", txt)
            self.assertIn("output.parquet", txt)
            self.assertIn("## Notes", txt)

    def test_drive_io_ensure_subfolder_reuses_or_creates(self):
        state = _MockDriveState()
        state.files["fld_existing"] = {
            "id": "fld_existing",
            "name": "existing-model",
            "mimeType": "application/vnd.google-apps.folder",
            "parents": ["models_root"],
            "bytes": b"",
        }
        srv, base = _start_mock_drive(state)
        try:
            dio = drive_io.DriveIO(
                worker_base_url=base,
                job_id="j1",
                job_secret="s1",
                drive_folder_ids={"models": "models_root", "job_output": "out_root"},
                drive_api_base=f"{base}/drive/v3",
                drive_upload_base=f"{base}/upload/drive/v3",
            )
            self.assertEqual(dio.ensure_subfolder("models_root", "existing-model"), "fld_existing")
            self.assertEqual(len(state.created_folders), 0)

            created_id = dio.ensure_subfolder("models_root", "arudh-byt5")
            self.assertTrue(created_id.startswith("fld_"))
            self.assertEqual(len(state.created_folders), 1)
            self.assertEqual(state.created_folders[0]["name"], "arudh-byt5")
            # Subsequent call reuses created folder
            self.assertEqual(dio.ensure_subfolder("models_root", "arudh-byt5"), created_id)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_drive_io_upload_dir_to_folder_replace_existing_deduplicates(self):
        state = _MockDriveState()
        srv, base = _start_mock_drive(state)
        try:
            dio = drive_io.DriveIO(
                worker_base_url=base,
                job_id="j1",
                job_secret="s1",
                drive_folder_ids={"models": "models_root", "job_output": "out_root"},
                drive_api_base=f"{base}/drive/v3",
                drive_upload_base=f"{base}/upload/drive/v3",
            )
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                (d / "adapter.safetensors").write_bytes(b"v1")
                first = dio.upload_dir_to_folder(d, "models_root", replace_existing=True)
                self.assertEqual(len(first), 1)
                first_id = first[0]["drive_id"]

                (d / "adapter.safetensors").write_bytes(b"v2")
                second = dio.upload_dir_to_folder(d, "models_root", replace_existing=True)
                self.assertEqual(len(second), 1)
                self.assertNotEqual(second[0]["drive_id"], first_id)
                self.assertIn(first_id, state.deleted)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_drive_io_resolve_input_downloads_one_level_subfolders(self):
        state = _MockDriveState()
        state.files["sub_a"] = {
            "id": "sub_a",
            "name": "AuthorA",
            "mimeType": "application/vnd.google-apps.folder",
            "parents": ["corpora_root"],
            "bytes": b"",
        }
        state.files["doc_1"] = {
            "id": "doc_1",
            "name": "doc1.txt",
            "mimeType": "text/plain",
            "parents": ["sub_a"],
            "bytes": "نص عربي".encode("utf-8"),
        }
        srv, base = _start_mock_drive(state)
        try:
            dio = drive_io.DriveIO(
                worker_base_url=base,
                job_id="j1",
                job_secret="s1",
                drive_folder_ids={"corpora": "corpora_root", "job_output": "out_root"},
                drive_api_base=f"{base}/drive/v3",
                drive_upload_base=f"{base}/upload/drive/v3",
            )
            with tempfile.TemporaryDirectory() as td:
                in_dir = Path(td) / "in"
                downloaded = dio.resolve_and_download_input("corpora", in_dir)
                self.assertEqual(len(downloaded), 1)
                self.assertTrue((in_dir / "AuthorA" / "doc1.txt").exists())
                self.assertEqual((in_dir / "AuthorA" / "doc1.txt").read_text(encoding="utf-8"), "نص عربي")
        finally:
            srv.shutdown()
            srv.server_close()


class TestDataCrunchRecipe(unittest.TestCase):
    def test_data_crunch_sanitize_table_name_handles_arabic_and_punctuation(self):
        import re
        import data_crunch

        for raw in ("مبيعات 2026-Q1.csv", "123-report", "my data (v2)!", ""):
            ident = data_crunch.sanitize_table_name(raw)
            self.assertRegex(ident, r"^[a-z_][a-z0-9_]*$")

    def test_data_crunch_raises_on_empty_input(self):
        import data_crunch
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = SimpleNamespace(
                job_id="j_dc_empty",
                recipe="data_crunch",
                params={},
                input_dir=root / "in",
                output_dir=root / "out",
                cache_dir=root / "cache",
                drive_io=None,
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )
            ctx.input_dir.mkdir()
            ctx.output_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                data_crunch.run(ctx)

    def test_data_crunch_run_orchestrates_venv_and_writes_summary(self):
        from types import SimpleNamespace
        from unittest import mock
        import data_crunch

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "مبيعات 2026.csv").write_text("col_a,col_b\n1,10\n2,20\n", encoding="utf-8")

            captured_cfg = {}

            def fake_subproc(cmd, check=True, **kwargs):
                # Last argument is worker config json path
                cfg_path = Path(cmd[-1])
                captured_cfg.update(json.loads(cfg_path.read_text(encoding="utf-8")))
                (out_dir / "output.parquet").write_bytes(b"PAR1")
                (out_dir / "preview_chart.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                (out_dir / "report.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
                (out_dir / "profile.json").write_text(
                    json.dumps(
                        {
                            "row_count": 2,
                            "column_count": 2,
                            "columns": ["col_a", "col_b"],
                            "tables_registered": ["data", captured_cfg["tables"][0]["name"]],
                            "highlights": ["2 rows processed across 2 columns"],
                        }
                    ),
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0)

            ctx = SimpleNamespace(
                job_id="j_dc_1",
                recipe="data_crunch",
                params={"sql_query": "SELECT * FROM data", "charts": True, "export_csv": True},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=None,
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )

            with mock.patch.object(data_crunch, "ensure_recipe_venv", return_value=Path("/fake/python")), mock.patch.object(
                data_crunch.subprocess, "run", side_effect=fake_subproc
            ):
                data_crunch.run(ctx)

            self.assertEqual(captured_cfg["sql_query"], "SELECT * FROM data")
            self.assertTrue(captured_cfg["charts"])
            self.assertTrue(captured_cfg["export_csv"])
            self.assertEqual(len(captured_cfg["tables"]), 1)
            self.assertTrue((out_dir / "SUMMARY_FOR_GEMINI.md").exists())
            summary = (out_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("SELECT * FROM data", summary)
            self.assertIn("2 rows processed", summary)


class TestPublishDocumentRecipe(unittest.TestCase):
    def test_publish_document_markdown_to_typst_sets_arabic_rtl_and_escapes_title(self):
        import publish_document

        typ = publish_document.markdown_to_typst(
            md_text="# مقدمة\n\nنص عربي **مهم** مع `كود`.\n\n> اقتباس من التراث",
            title="بحث #1 $100 <تراث> @2026",
            author="ابن جني #المؤلف",
            font="Amiri",
            rtl=True,
            paper_size="a4",
        )
        self.assertIn('#set text(font: "Amiri", dir: rtl, lang: "ar"', typ)
        self.assertIn('#set page(paper: "a4"', typ)
        self.assertIn(r"\#1", typ)
        self.assertIn(r"\$100", typ)
        self.assertIn(r"\<تراث\>", typ)
        self.assertIn(r"\@2026", typ)

    def test_publish_document_raises_on_empty_input(self):
        from types import SimpleNamespace
        import publish_document

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = SimpleNamespace(
                job_id="j_pub_empty",
                recipe="publish_document",
                params={"engine": "typst"},
                input_dir=root / "in",
                output_dir=root / "out",
                cache_dir=root / "cache",
                drive_io=None,
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )
            ctx.input_dir.mkdir()
            ctx.output_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                publish_document.run(ctx)

    def test_publish_document_typst_and_epub_invocations(self):
        from types import SimpleNamespace
        from unittest import mock
        import publish_document

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "risalah.md").write_text("# رسالة في النحو\n\nهذا نص تجريبي.", encoding="utf-8")

            cmds = []

            def fake_subproc(cmd, check=True, **kwargs):
                cmds.append(list(cmd))
                if "typst" in str(cmd[0]):
                    (out_dir / "report.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
                if "pandoc" in str(cmd[0]):
                    (out_dir / "book.epub").write_bytes(b"PK\x03\x04")
                return SimpleNamespace(returncode=0)

            ctx = SimpleNamespace(
                job_id="j_pub_1",
                recipe="publish_document",
                params={"engine": "typst", "font": "Amiri", "rtl": True, "export_epub": True},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=None,
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )

            with mock.patch.object(publish_document, "ensure_typst_binary", return_value=Path("/usr/local/bin/typst")), mock.patch.object(
                publish_document, "ensure_arabic_fonts", return_value=[root / "fonts"]
            ), mock.patch.object(
                publish_document, "ensure_pandoc_binary", return_value="/usr/bin/pandoc"
            ), mock.patch.object(
                publish_document.subprocess, "run", side_effect=fake_subproc
            ):
                publish_document.run(ctx)

            self.assertTrue((out_dir / "document.typ").exists())
            self.assertTrue((out_dir / "report.pdf").exists())
            self.assertTrue((out_dir / "book.epub").exists())
            self.assertTrue(any("typst" in str(c[0]) and "compile" in c for c in cmds))
            self.assertTrue(any("pandoc" in str(c[0]) for c in cmds))
            self.assertTrue((out_dir / "SUMMARY_FOR_GEMINI.md").exists())

    def test_publish_document_xelatex_passes_two_runs_for_tex(self):
        from types import SimpleNamespace
        from unittest import mock
        import publish_document

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "thesis.tex").write_text(r"\documentclass{article}\begin{document}Hi\end{document}", encoding="utf-8")

            xelatex_calls = []

            def fake_subproc(cmd, check=True, **kwargs):
                if "xelatex" in str(cmd[0]):
                    xelatex_calls.append(list(cmd))
                    (out_dir / "report.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
                return SimpleNamespace(returncode=0)

            ctx = SimpleNamespace(
                job_id="j_pub_2",
                recipe="publish_document",
                params={"engine": "xelatex", "font": "Amiri", "rtl": True},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=None,
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )

            with mock.patch.object(publish_document, "ensure_xelatex_toolchain", return_value="xelatex"), mock.patch.object(
                publish_document, "ensure_arabic_fonts", return_value=[]
            ), mock.patch.object(
                publish_document.subprocess, "run", side_effect=fake_subproc
            ):
                publish_document.run(ctx)

            self.assertEqual(len(xelatex_calls), 2)
            self.assertIn("-interaction=nonstopmode", xelatex_calls[0])

    def test_review_fixes_batch_a_drive_sanitization_and_escaping_and_data_crunch(self):
        import data_crunch
        import publish_document

        # Review Fix: DriveIO sanitizes traversal filenames from Drive metadata
        self.assertNotIn("..", drive_io._safe_local_name("../../evil.txt", "f1"))
        self.assertNotIn("/", drive_io._safe_local_name("a/b/c.txt", "f1"))
        self.assertEqual(drive_io._safe_local_name("..", "fallback_id"), "fallback_id")

        # Review Fix: Typst escapes '//' comment markers and LaTeX escapes #, $, %, &, _
        self.assertNotIn("//", publish_document.escape_typst("Title // Subtitle https://x.com"))
        esc_tex = publish_document.escape_latex("بحث #1 $100 50% a_b & {c}")
        for tok in (r"\#", r"\$", r"\%", r"\_", r"\&", r"\{", r"\}"):
            self.assertIn(tok, esc_tex)

        # Review Fix: publish_document pandoc engine avoids Pandoc 2.9 unsupported --pdf-engine=typst
        src_pub = Path(publish_document.__file__).read_text(encoding="utf-8")
        self.assertNotIn('--pdf-engine={pdf_engine}"', src_pub)
        self.assertIn("escape_latex", src_pub)

        # Review Fix: data_crunch worker uses engine="openpyxl", quoted SQL views, and value_counts(name="_freq")
        src_dc = Path(data_crunch.__file__).read_text(encoding="utf-8")
        self.assertIn('engine="openpyxl"', src_dc)
        self.assertIn('CREATE VIEW "{tname}"', src_dc)
        self.assertIn('value_counts(name="_freq")', src_dc)
        # Ensure second file named data.csv cannot collide with primary alias 'data'
        names = data_crunch.assign_table_names([Path("sales.csv"), Path("data.csv"), Path("order.csv")])
        self.assertEqual(len(set(names)), 3)
        self.assertNotIn("data", names[1:])


if __name__ == "__main__":
    unittest.main()
