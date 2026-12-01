import http.server
import importlib
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))


def make_ctx(tmp_dir: Path, params=None, tokens=None, checkpoint=None):
    input_dir = tmp_dir / "input"
    output_dir = tmp_dir / "output"
    cache_dir = tmp_dir / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    saved_cp = {}
    progress = []

    def save_cp(data):
        saved_cp.clear()
        saved_cp.update(data)

    def rep(pct, msg, level="info"):
        progress.append((pct, msg, level))

    ctx = SimpleNamespace(
        job_id="job_test",
        recipe="test",
        params=params or {},
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        drive_io=SimpleNamespace(drive_folder_ids={"root": "r", "corpora": "c", "cache": "ca"}),
        tokens=tokens or {},
        checkpoint=checkpoint or {},
        cache_hf_to_drive=False,
        save_checkpoint=save_cp,
        report_progress=rep,
    )
    return ctx, saved_cp, progress


class TestWave1Recipes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_all_6_wave1_recipes_expose_run_callable_and_pinned_constraints(self):
        names = [
            "bootstrap_hub",
            "shamela_bulk_export",
            "download_to_drive",
            "ocr_pdf_to_drive",
            "audio_lecture_pipeline",
            "custom_script",
        ]
        for name in names:
            mod = importlib.import_module(name)
            self.assertTrue(callable(getattr(mod, "run", None)), f"{name}.run missing")
            self.assertIsInstance(getattr(mod, "RECIPE_META", None), dict)

        for cfile in ("common.txt", "ocr.txt", "audio.txt"):
            p = REPO_ROOT / "recipes" / "constraints" / cfile
            self.assertTrue(p.exists(), f"Missing constraints/{cfile}")
            self.assertGreater(len(p.read_text(encoding="utf-8").strip()), 0)

    def test_shamela_mcp_3s_fail_fast_on_403_and_polite_defaults(self):
        import shamela_bulk_export

        self.assertEqual(shamela_bulk_export.DEFAULT_CONCURRENCY, 1)
        self.assertGreaterEqual(shamela_bulk_export.DEFAULT_DELAY_MIN_SEC, 1.0)
        self.assertLessEqual(shamela_bulk_export.DEFAULT_DELAY_MAX_SEC, 1.5)
        self.assertEqual(shamela_bulk_export.DEFAULT_MAX_PAGES, 300)

        # Start mock Shamela server returning 403
        class Block403(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b"Forbidden")

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Block403)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            ctx, _, _ = make_ctx(
                self.tmp_path,
                params={"source": "shamela_mcp", "book_ids": ["123"]},
                tokens={"shamela_mcp_url": f"http://127.0.0.1:{srv.server_port}/mcp"},
            )
            t0 = time.monotonic()
            with self.assertRaises(RuntimeError) as err_ctx:
                shamela_bulk_export.run(ctx)
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 3.0)
            msg = str(err_ctx.exception).lower()
            self.assertTrue("openiti" in msg or "drive_dump" in msg)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_shamela_drive_dump_extracts_jsonl_obsidian_citations_and_skips_checkpoint(self):
        import shamela_bulk_export

        ctx, saved_cp, _ = make_ctx(
            self.tmp_path,
            params={
                "source": "drive_dump",
                "formats": ["jsonl", "markdown", "obsidian"],
                "preserve_citations": True,
            },
            checkpoint={"completed_books": ["book_already_done"]},
        )
        dump = ctx.input_dir / "sample.jsonl"
        dump.write_text(
            "\n".join([
                json.dumps({"book_id": "book_already_done", "title": "Skip", "juz": 1, "page": 1, "text": "skip"}),
                json.dumps({"book_id": "99", "title": "الخصائص", "author": "ابن جني", "juz": 1, "page": 42, "text": "باب القول على اللغة"}),
            ]),
            encoding="utf-8",
        )

        shamela_bulk_export.run(ctx)

        jsonl_out = ctx.output_dir / "corpus.jsonl"
        self.assertTrue(jsonl_out.exists())
        rows = [json.loads(line) for line in jsonl_out.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["book_id"], "99")

        md_files = list(ctx.output_dir.glob("*.md"))
        combined_md = "\n".join(p.read_text(encoding="utf-8") for p in md_files)
        self.assertIn("[ج 1 / ص 42]", combined_md)
        self.assertIn("99", saved_cp.get("completed_books", []))
        self.assertTrue((ctx.output_dir / "SUMMARY_FOR_GEMINI.md").exists())

    def test_custom_script_strips_worker_secrets_and_writes_output(self):
        import custom_script

        os.environ["JOB_SECRET"] = "LEAK_ME_NOT"
        os.environ["TELEGRAM_BOT_TOKEN"] = "LEAK_TG_NOT"
        try:
            ctx, _, _ = make_ctx(
                self.tmp_path,
                params={
                    "custom_code": (
                        "import os, pathlib\n"
                        "assert 'JOB_SECRET' not in os.environ\n"
                        "assert 'TELEGRAM_BOT_TOKEN' not in os.environ\n"
                        "out = pathlib.Path(os.environ['JOB_OUTPUT_DIR']) / 'ok.txt'\n"
                        "out.write_text('hello-custom', encoding='utf-8')\n"
                    )
                },
            )
            custom_script.run(ctx)
            self.assertEqual((ctx.output_dir / "ok.txt").read_text(encoding="utf-8"), "hello-custom")
            self.assertTrue((ctx.output_dir / "SUMMARY_FOR_GEMINI.md").exists())
        finally:
            os.environ.pop("JOB_SECRET", None)
            os.environ.pop("TELEGRAM_BOT_TOKEN", None)


if __name__ == "__main__":
    unittest.main()
