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
                json.dumps({"book_id": "99", "title": "الخصائص", "author": "ابن جني", "juz": 1, "page": 42, "text": "باب القول على اللغة العربية"}),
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

    def test_custom_script_syncs_canonical_job_output_and_lists_in_summary(self):
        from unittest import mock
        import custom_script

        canonical_out = self.tmp_path / "canonical_job_output"
        ctx, _, _ = make_ctx(
            self.tmp_path,
            params={
                "custom_code": (
                    "import json, pathlib\n"
                    f"out = pathlib.Path({str(canonical_out)!r})\n"
                    "out.mkdir(parents=True, exist_ok=True)\n"
                    "for name in ('ms_a.md', 'ms_b.md', 'ms_c.md'):\n"
                    "    (out / name).write_text('# ' + name, encoding='utf-8')\n"
                    "(out / 'manifest.json').write_text(json.dumps({'count': 3}), encoding='utf-8')\n"
                    "(out / 'nested').mkdir(exist_ok=True)\n"
                    "(out / 'nested' / 'extra.md').write_text('nested', encoding='utf-8')\n"
                )
            },
        )
        with mock.patch.object(custom_script, "CANONICAL_OUTPUT_DIR", canonical_out):
            custom_script.run(ctx)

        for fname in ("ms_a.md", "ms_b.md", "ms_c.md", "manifest.json"):
            self.assertTrue((ctx.output_dir / fname).exists(), f"missing {fname} in ctx.output_dir")
        self.assertTrue((ctx.output_dir / "nested" / "extra.md").exists())
        summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertNotIn("- (none)", summary)
        for expected in ("ms_a.md", "ms_b.md", "ms_c.md", "manifest.json", "nested/extra.md"):
            self.assertIn(expected, summary)

    def test_custom_script_single_file_and_folder_input_consistent_paths(self):
        import json
        from unittest import mock
        import custom_script

        # Case 1: single file drive_input
        canonical_in = self.tmp_path / "canonical_job_input_single"
        ctx1, _, _ = make_ctx(
            self.tmp_path / "case_single",
            params={
                "custom_code": (
                    "import glob, json, os, pathlib\n"
                    f"matches = sorted(glob.glob({str(canonical_in / '**' / '*.md')!r}, recursive=True))\n"
                    "env_matches = sorted(str(p) for p in pathlib.Path(os.environ['JOB_INPUT_DIR']).rglob('*.md'))\n"
                    "out = pathlib.Path(os.environ['JOB_OUTPUT_DIR']) / 'found.json'\n"
                    "out.write_text(json.dumps({\n"
                    "    'canonical': [pathlib.Path(m).name for m in matches],\n"
                    "    'env': [pathlib.Path(m).name for m in env_matches],\n"
                    "    'job_input_file': os.environ.get('JOB_INPUT_FILE'),\n"
                    "}), encoding='utf-8')\n"
                )
            },
        )
        (ctx1.input_dir / "single_doc.md").write_text("# single", encoding="utf-8")
        with mock.patch.object(custom_script, "CANONICAL_INPUT_DIR", canonical_in):
            custom_script.run(ctx1)
        data1 = json.loads((ctx1.output_dir / "found.json").read_text(encoding="utf-8"))
        self.assertEqual(data1["canonical"], ["single_doc.md"])
        self.assertEqual(data1["env"], ["single_doc.md"])
        self.assertEqual(Path(data1["job_input_file"]).name, "single_doc.md")

        # Case 2: folder drive_input with nested file
        canonical_in2 = self.tmp_path / "canonical_job_input_folder"
        ctx2, _, _ = make_ctx(
            self.tmp_path / "case_folder",
            params={
                "custom_code": (
                    "import glob, json, os, pathlib\n"
                    f"matches = sorted(glob.glob({str(canonical_in2 / '**' / '*.md')!r}, recursive=True))\n"
                    "out = pathlib.Path(os.environ['JOB_OUTPUT_DIR']) / 'found.json'\n"
                    "out.write_text(json.dumps({\n"
                    "    'canonical': [pathlib.Path(m).name for m in matches],\n"
                    "    'has_job_input_file': 'JOB_INPUT_FILE' in os.environ,\n"
                    "}), encoding='utf-8')\n"
                )
            },
        )
        (ctx2.input_dir / "a.md").write_text("# a", encoding="utf-8")
        (ctx2.input_dir / "sub").mkdir()
        (ctx2.input_dir / "sub" / "b.md").write_text("# b", encoding="utf-8")
        with mock.patch.object(custom_script, "CANONICAL_INPUT_DIR", canonical_in2):
            custom_script.run(ctx2)
        data2 = json.loads((ctx2.output_dir / "found.json").read_text(encoding="utf-8"))
        self.assertEqual(sorted(data2["canonical"]), ["a.md", "b.md"])
        self.assertFalse(data2["has_job_input_file"])

    def test_e01_ocr_pins_transformers_v4_propagates_attribute_error_and_runs_script_file(self):
        import subprocess
        from unittest import mock
        import ocr_pdf_to_drive
        import uv_env

        ocr_constraints = (REPO_ROOT / "recipes" / "constraints" / "ocr.txt").read_text(encoding="utf-8")
        self.assertIn("transformers", ocr_constraints)
        self.assertIn("<5.0.0", ocr_constraints)
        nuqta_constraints = (REPO_ROOT / "recipes" / "constraints" / "ocr_nuqta.txt").read_text(encoding="utf-8")
        self.assertIn("transformers>=5.8.1,<6.0.0", nuqta_constraints)

        # Surya AttributeError inside video_vision_worker FoundationPredictor must NOT be masked as ModuleNotFoundError
        fake_site = self.tmp_path / "broken_surya"
        (fake_site / "surya").mkdir(parents=True)
        (fake_site / "surya" / "__init__.py").write_text("", encoding="utf-8")
        (fake_site / "surya" / "foundation.py").write_text(
            "class FoundationPredictor:\n"
            "    def __init__(self):\n"
            "        raise AttributeError(\"'SuryaDecoderConfig' object has no attribute 'pad_token_id'\")\n",
            encoding="utf-8",
        )
        (fake_site / "surya" / "detection.py").write_text("class DetectionPredictor: pass\n", encoding="utf-8")
        (fake_site / "surya" / "recognition.py").write_text(
            "class RecognitionPredictor:\n    def __init__(self, foundation_predictor): pass\n",
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{fake_site}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
        vision_worker_path = REPO_ROOT / "runner" / "workers" / "video_vision_worker.py"
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, inspect; sys.path.insert(0, sys.argv[1]); "
                "txt = open(sys.argv[2], encoding='utf-8').read(); "
                "block = txt.split('    def load_surya():', 1)[1].split('\\n    def ', 1)[0]; "
                "fn_src = 'def load_surya():' + '\\n'.join(ln[4:] if ln.startswith('    ') else ln for ln in block.splitlines()); "
                "ns = {'inspect': inspect, 'emit': lambda *a, **k: None}; exec(fn_src, ns); ns['load_surya']()",
                str(fake_site),
                str(vision_worker_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(probe.returncode, 0)
        self.assertIn("AttributeError", probe.stderr)
        self.assertIn("pad_token_id", probe.stderr)
        self.assertNotIn("surya.ocr", probe.stderr)

        # ocr_pdf_to_drive.run executes nuqta_ocr_worker.py (not -c) and surfaces stderr tail on failure
        ctx, _, _ = make_ctx(self.tmp_path / "ocr_run", params={"engine": "nuqta"})
        (ctx.input_dir / "page1.png").write_bytes(b"PNG")
        seen_cmds = []

        def fake_ocr_subproc(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            return SimpleNamespace(returncode=1, stdout="", stderr="Traceback...\nAttributeError: pad_token_id")

        with (
            mock.patch.object(ocr_pdf_to_drive, "ensure_recipe_venv", return_value=Path("/fake/py")),
            mock.patch.object(ocr_pdf_to_drive.subprocess, "run", side_effect=fake_ocr_subproc),
        ):
            with self.assertRaises(RuntimeError) as err_ctx:
                ocr_pdf_to_drive.run(ctx)

        self.assertNotIn("-c", seen_cmds[0])
        self.assertTrue(seen_cmds[0][1].endswith("nuqta_ocr_worker.py"))
        self.assertIn("pad_token_id", str(err_ctx.exception))

        # uv_env strips UV_SYSTEM_PYTHON before invoking uv
        seen_envs = []

        def fake_uv_run(cmd, **kwargs):
            seen_envs.append(kwargs.get("env"))
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        os.environ["UV_SYSTEM_PYTHON"] = "1"
        try:
            with (
                mock.patch.object(uv_env, "ensure_uv_installed", return_value="/usr/bin/uv"),
                mock.patch.object(uv_env.subprocess, "run", side_effect=fake_uv_run),
            ):
                uv_env.ensure_recipe_venv(
                    "test_uv_strip",
                    packages=["pillow"],
                    venv_root=self.tmp_path / "venvs",
                )
            self.assertTrue(all(e is not None and "UV_SYSTEM_PYTHON" not in e for e in seen_envs))
        finally:
            os.environ.pop("UV_SYSTEM_PYTHON", None)

    def test_e04_shamela_rejects_openiti_and_drive_dump_fails_fast_on_empty_input(self):
        import shamela_bulk_export

        ctx_openiti, _, _ = make_ctx(
            self.tmp_path / "openiti_removed",
            params={"source": "openiti", "book_ids": ["0310Tabari.Tarikh"]},
        )
        with self.assertRaises(ValueError) as openiti_err:
            shamela_bulk_export.run(ctx_openiti)
        self.assertIn("turath_mcp", str(openiti_err.exception))

        ctx_empty, _, _ = make_ctx(
            self.tmp_path / "drive_dump_empty",
            params={"source": "drive_dump"},
        )
        with self.assertRaises(FileNotFoundError):
            shamela_bulk_export.run(ctx_empty)

        ctx_zero, _, _ = make_ctx(
            self.tmp_path / "drive_dump_zero",
            params={"source": "drive_dump"},
        )
        (ctx_zero.input_dir / "random.bin").write_bytes(b"\x00\x01\x02")
        with self.assertRaises(RuntimeError) as err_ctx:
            shamela_bulk_export.run(ctx_zero)
        self.assertIn("0 record", str(err_ctx.exception))

    def test_e06_download_to_drive_uses_deno_and_falls_back_to_web_embedded(self):
        from unittest import mock
        import download_to_drive

        ctx, saved_cp, _ = make_ctx(
            self.tmp_path / "yt_fallback",
            params={
                "urls": ["https://www.youtube.com/watch?v=Ms_l8Ydv3Wg"],
                "mode": "video",
                "cookies_drive_id": "inbox/cookies.txt",
                "extract_metadata": False,
            },
        )
        ctx.drive_io.resolve_and_download_input = lambda d_in, dst: [
            (dst.mkdir(parents=True, exist_ok=True) or (dst / "cookies.txt")).write_text("# cookie\n", encoding="utf-8")
            and (dst / "cookies.txt")
        ]

        seen_cmds = []

        def fake_yt_run(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            if len(seen_cmds) == 1:
                return SimpleNamespace(
                    returncode=1,
                    stdout="",
                    stderr="ERROR: [youtube] Ms_l8Ydv3Wg: Requested format is not available. The provided YouTube account cookies are no longer valid.",
                )
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(download_to_drive, "ensure_recipe_venv", return_value=Path("/fake/py")),
            mock.patch.object(download_to_drive, "ensure_deno_runtime", return_value="/tmp/deno/deno"),
            mock.patch.object(download_to_drive.subprocess, "run", side_effect=fake_yt_run),
        ):
            download_to_drive.run(ctx)

        self.assertEqual(len(seen_cmds), 2)
        self.assertIn("deno:/tmp/deno/deno", seen_cmds[0])
        self.assertIn("youtube:player_client=web_embedded", seen_cmds[1])
        self.assertNotIn("--cookies", seen_cmds[1])
        self.assertEqual(saved_cp["completed_urls"], ["https://www.youtube.com/watch?v=Ms_l8Ydv3Wg"])

    def test_download_to_drive_direct_mode_never_falls_back_to_ytdlp_without_aria2c(self):
        from unittest import mock
        import download_to_drive

        ctx, _, saved_cp = make_ctx(
            self.tmp_path / "dl_direct",
            params={
                "urls": ["https://archive.org/download/fakihani/fakihani.pdf"],
                "mode": "direct",
                "extract_metadata": False,
            },
        )
        seen_cmds = []

        def fake_curl_run(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"%PDF-1.4 sample")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        def fake_which(name):
            return "/usr/bin/curl" if name == "curl" else None

        with (
            mock.patch.object(download_to_drive, "ensure_recipe_venv", side_effect=AssertionError("yt-dlp venv must not run in direct mode")),
            mock.patch.object(download_to_drive.shutil, "which", side_effect=fake_which),
            mock.patch.object(download_to_drive.subprocess, "run", side_effect=fake_curl_run),
        ):
            download_to_drive.run(ctx)

        self.assertEqual(len(seen_cmds), 1)
        self.assertEqual(seen_cmds[0][0], "curl")
        self.assertIn("--retry-all-errors", seen_cmds[0])
        self.assertTrue((ctx.output_dir / "fakihani.pdf").exists())
        self.assertEqual(saved_cp["completed_urls"], ["https://archive.org/download/fakihani/fakihani.pdf"])

    def test_e07_meja_a_filters_camel_pseudo_roots_and_pins_transformers(self):
        from unittest import mock
        import lab_morphology_semantics as meja_a

        c_txt = (REPO_ROOT / "recipes" / "constraints" / "lab_morphology_semantics.txt").read_text(encoding="utf-8")
        self.assertIn("transformers", c_txt)
        self.assertIn("<5.0.0", c_txt)

        for bad in ("PUNC", "O", "NTWS", "ntws", "DIGIT", "FOREIGN", "NA", "123", "...", ""):
            self.assertFalse(meja_a.is_valid_arabic_root(bad), f"Expected pseudo-root rejected: {bad}")
        for good in ("عقل", "كتب", "عل#", "ق.و.ل"):
            self.assertTrue(meja_a.is_valid_arabic_root(good), f"Expected Arabic root accepted: {good}")

        # Failing worker stage surfaces stderr tail instead of bare CalledProcessError
        ctx, _, _ = make_ctx(self.tmp_path / "meja_a_err", params={"mode": "morphology", "disambiguator": "mle"})
        (ctx.input_dir / "sample.txt").write_text("باب في العلم والعمل", encoding="utf-8")

        with (
            mock.patch.object(meja_a, "ensure_recipe_venv", return_value=Path("/fake/py")),
            mock.patch.object(
                meja_a.subprocess,
                "run",
                return_value=SimpleNamespace(returncode=1, stdout="", stderr="RuntimeError: VRAM OOM in Meja A"),
            ),
        ):
            with self.assertRaises(RuntimeError) as err_ctx:
                meja_a.run(ctx)
        self.assertIn("VRAM OOM in Meja A", str(err_ctx.exception))


if __name__ == "__main__":
    unittest.main()
