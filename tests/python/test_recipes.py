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

        ctx, saved_cp, _ = make_ctx(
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


def _create_dummy_multipage_pdf(path: Path, num_pages: int) -> None:
    """Create a deterministic valid multi-page PDF without network or GPU."""
    try:
        import pymupdf  # type: ignore[import-not-found]

        doc = pymupdf.open()
        try:
            for i in range(num_pages):
                page = doc.new_page(width=200, height=200)
                page.insert_text((20, 40), f"Page {i + 1}")
            doc.save(str(path))
        finally:
            doc.close()
        return
    except Exception:
        pass

    # Pure-Python minimal valid multi-page PDF-1.4 fallback
    objs: list[bytes] = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        f"2 0 obj\n<< /Type /Pages /Kids [{' '.join(f'{i + 3} 0 R' for i in range(num_pages))}] /Count {num_pages} >>\nendobj\n".encode("ascii"),
    ]
    for i in range(num_pages):
        objs.append(
            f"{i + 3} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] >>\nendobj\n".encode("ascii")
        )
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(buf))
        buf.extend(obj)
    xref = len(buf)
    buf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    path.write_bytes(bytes(buf))


class TestAuditBugFixes3To8(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_bug3_ocr_waraqa_enforces_max_pages_sanitizes_jsonl_and_reports_summary(self):
        from unittest import mock
        import ocr_pdf_to_drive

        ctx, _, _ = make_ctx(
            self.tmp_path / "bug3_waraqa",
            params={
                "engine": "waraqa",
                "outputs": ["markdown", "jsonl"],
                "max_pages": 10,
                "workers": 2,
            },
        )
        pdf_src = ctx.input_dir / "4438.pdf"
        _create_dummy_multipage_pdf(pdf_src, num_pages=15)

        fake_py = self.tmp_path / "fake_venv" / "bin" / "python"
        fake_waraqa = self.tmp_path / "fake_venv" / "bin" / "waraqa"
        fake_py.parent.mkdir(parents=True, exist_ok=True)
        fake_py.write_text("", encoding="utf-8")
        fake_waraqa.write_text("", encoding="utf-8")

        observed_input_pages: list[int] = []

        def fake_waraqa_run(cmd, **kwargs):
            in_pdf = Path(cmd[1])
            n_pages = ocr_pdf_to_drive._count_pdf_pages(in_pdf) or 0
            if "--pages" in cmd:
                rng = cmd[cmd.index("--pages") + 1]
                lo_s, hi_s = rng.split("-", 1)
                n_pages = min(n_pages, max(0, int(hi_s) - int(lo_s) + 1))
            observed_input_pages.append(n_pages)
            out_idx = cmd.index("-o") + 1
            work_out = Path(cmd[out_idx])
            work_out.mkdir(parents=True, exist_ok=True)

            rows = []
            for p_i in range(1, n_pages + 1):
                if p_i == 1:
                    # Simulate garbled calligraphic cover + punctuation-only printed_page '.'
                    text = "@#$%^&*!~`|\\// ٠٠١ ا ل ك ت ا ب @#!"
                    printed_pg = "."
                else:
                    text = f"باب العلم والعمل في الصفحة رقم {p_i} من الكتاب التراثي المطبوع."
                    printed_pg = str(p_i)
                rows.append(
                    {
                        "page_number": p_i,
                        "printed_page": printed_pg,
                        "source_path": f"/tmp/colab_hub_jobs/job_leak_999/input/{in_pdf.name}",
                        "text": text,
                    }
                )
            (work_out / "book.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            (work_out / "book.md").write_text("# 4438\n\n" + "\n\n".join(r["text"] for r in rows) + "\n", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(ocr_pdf_to_drive, "ensure_recipe_venv", return_value=fake_py),
            mock.patch.object(ocr_pdf_to_drive.subprocess, "run", side_effect=fake_waraqa_run),
        ):
            ocr_pdf_to_drive.run(ctx)

        # Waraqa must physically receive a 10-page sliced PDF (not 15 pages)
        self.assertEqual(observed_input_pages, [10])

        jsonl_out = ctx.output_dir / "4438.jsonl"
        self.assertTrue(jsonl_out.exists())
        records = [json.loads(ln) for ln in jsonl_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(records), 10)
        for rec in records:
            self.assertEqual(rec["source_path"], "4438.pdf")
            self.assertNotIn("/tmp/", rec["source_path"])
        # Page 1: printed_page='.' normalized to None and calligraphic noise flagged without halting
        self.assertIsNone(records[0]["printed_page"])
        self.assertTrue(records[0]["is_noisy_page"])
        # Page 2: clean Arabic text and valid printed_page
        self.assertEqual(records[1]["printed_page"], "2")
        self.assertFalse(records[1]["is_noisy_page"])

        summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("Pages processed: `10`", summary)
        self.assertIn("Total PDF pages: `15`", summary)
        self.assertIn("Truncated by max_pages: `true`", summary)

    def test_bug4_publish_document_ignores_summary_merges_naturally_and_enforces_rtl(self):
        import zipfile
        from unittest import mock
        import publish_document

        ctx, _, _ = make_ctx(
            self.tmp_path / "bug4_pub",
            params={"engine": "typst", "font": "Amiri", "rtl": True, "export_epub": True},
        )
        # Seed system/metadata files that ASCII-sort before 'book_*.md'
        (ctx.input_dir / "SUMMARY_FOR_GEMINI.md").write_text("# System Summary\nShould NOT be rendered.\n", encoding="utf-8")
        (ctx.input_dir / "README.md").write_text("# Readme\nIgnore me.\n", encoding="utf-8")
        (ctx.input_dir / "manifest_index.md").write_text("# Manifest\nIgnore me.\n", encoding="utf-8")
        (ctx.input_dir / "_checkpoint_01.md").write_text("# Checkpoint\nIgnore me.\n", encoding="utf-8")

        (ctx.input_dir / "book_01.md").write_text(
            "---\ntitle: \"الرسالة الأولى\"\nauthor: \"ابن جني\"\n---\n# الباب الأول\n\nنص عربي مع `code_var` وكلمة Python 3.11 في المتن.\n",
            encoding="utf-8",
        )
        (ctx.input_dir / "book_02.md").write_text(
            "---\ntitle: \"الرسالة الأولى\"\n---\n## الباب الثاني\n\nبقية المتن في الجزء الثاني.\n",
            encoding="utf-8",
        )
        (ctx.input_dir / "book_10.md").write_text(
            "## الباب العاشر\n\nخاتمة الكتاب.\n",
            encoding="utf-8",
        )

        def fake_subproc(cmd, check=True, **kwargs):
            if "typst" in str(cmd[0]):
                (ctx.output_dir / "report.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
            elif "pandoc" in str(cmd[0]):
                out_idx = cmd.index("-o") + 1
                epub_path = Path(cmd[out_idx])
                # Emit a realistic Pandoc EPUB missing dir="rtl" and page-progression-direction="rtl"
                with zipfile.ZipFile(epub_path, "w") as zf:
                    zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
                    zf.writestr(
                        "EPUB/content.opf",
                        '<?xml version="1.0" encoding="UTF-8"?>'
                        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
                        '<spine toc="ncx"><itemref idref="ch001"/></spine></package>',
                    )
                    zf.writestr(
                        "EPUB/text/ch001.xhtml",
                        '<?xml version="1.0" encoding="UTF-8"?>'
                        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>Book</title></head>'
                        '<body><p>نص عربي</p></body></html>',
                    )
            return SimpleNamespace(returncode=0)

        with (
            mock.patch.object(publish_document, "ensure_typst_binary", return_value=Path("/usr/local/bin/typst")),
            mock.patch.object(publish_document, "ensure_arabic_fonts", return_value=[]),
            mock.patch.object(publish_document, "ensure_pandoc_binary", return_value="/usr/bin/pandoc"),
            mock.patch.object(publish_document.subprocess, "run", side_effect=fake_subproc),
        ):
            publish_document.run(ctx)

        typ_text = (ctx.output_dir / "document.typ").read_text(encoding="utf-8")
        # Must NOT contain SUMMARY_FOR_GEMINI.md content
        self.assertNotIn("Should NOT be rendered", typ_text)
        self.assertNotIn("Ignore me", typ_text)
        # Must merge book_01 -> book_02 -> book_10 in natural order
        idx_1 = typ_text.index("الباب الأول")
        idx_2 = typ_text.index("الباب الثاني")
        idx_10 = typ_text.index("الباب العاشر")
        self.assertLess(idx_1, idx_2)
        self.assertLess(idx_2, idx_10)
        # Must isolate inline raw and Latin spans with dir: ltr
        self.assertIn("#show raw: set text(dir: ltr)", typ_text)
        self.assertIn("#text(dir: ltr)[Python 3.11]", typ_text)

        # Verify EPUB XHTML dir="rtl" and OPF spine page-progression-direction="rtl"
        epub_path = ctx.output_dir / "book.epub"
        self.assertTrue(epub_path.exists())
        with zipfile.ZipFile(epub_path, "r") as zf:
            self.assertEqual(zf.namelist()[0], "mimetype")
            xhtml = zf.read("EPUB/text/ch001.xhtml").decode("utf-8")
            opf = zf.read("EPUB/content.opf").decode("utf-8")
        self.assertIn('dir="rtl"', xhtml)
        self.assertIn('xml:lang="ar"', xhtml)
        self.assertIn('lang="ar"', xhtml)
        self.assertIn('page-progression-direction="rtl"', opf)

    def test_bug5_tahqiq_stemma_paratext_cleaning_overlap_guard_and_anchoring(self):
        import lab_tahqiq_stemma as meja_i

        # 1. Paratext cleaning: YAML frontmatter, [ج 1 / ص 50], and editor footnotes must not pollute collation
        ctx1, _, _ = make_ctx(
            self.tmp_path / "bug5_clean",
            params={
                "base_witness": "ed_shaker.md",
                "witness_labels": {"ed_shaker.md": "أ", "ed_ayyubi.md": "ب"},
                "export_apparatus_format": ["markdown"],
            },
        )
        (ctx1.input_dir / "ed_shaker.md").write_text(
            "---\nbook_id: \"101\"\nsource_type: \"turath\"\n---\n\n"
            "## [ج 1 / ص 50]\n"
            "قال الإمام في المسجد وقد نبت الزرع في الأرض المباركة بالخير والبركة(١)\n"
            "__________\n"
            "(1) قال المحقق أحمد محمد شاكر: كذا في الأصل المخطوط بدار الكتب.\n\n"
            "## [ج 1 / ص 51]\n"
            "وذكر المصنف أصول العلم الشرعي بدقة وإتقان في هذا الفصل.\n",
            encoding="utf-8",
        )
        (ctx1.input_dir / "ed_ayyubi.md").write_text(
            "---\nbook_id: \"202\"\nsource_type: \"shamela\"\n---\n\n"
            "## [ج 2 / ص 12]\n"
            "قال الإمام في المسجد وقد بنت الزرع في الأرض المباركة بالخير والبركة(1)\n"
            "__________\n"
            "(1) تعليق المحقق الأيوبي وهنداوي: راجع الطبعة القديمة.\n\n"
            "## [ج 2 / ص 13]\n"
            "وذكر المصنف أصول العلم الشرعي بدقة وإتقان في هذا الفصل.\n",
            encoding="utf-8",
        )
        meja_i.run(ctx1)

        metrics1 = json.loads((ctx1.output_dir / "stemma_metrics.json").read_text(encoding="utf-8"))
        self.assertFalse(metrics1["low_overlap_warning"])
        self.assertEqual(metrics1["variant_totals"].get("ibdal_taqdim", 0), 0)
        self.assertEqual(metrics1["variant_totals"].get("tashif", 0), 1)
        variants_txt = (ctx1.output_dir / "variants.jsonl").read_text(encoding="utf-8")
        for leaked in ("book_id", "source_type", "شاكر", "الأيوبي", "هنداوي", "ص 50"):
            self.assertNotIn(leaked, variants_txt)

        # 2. Non-overlapping witnesses trigger LOW_OVERLAP_WARNING in JSON & SUMMARY_FOR_GEMINI.md
        ctx2, _, _ = make_ctx(
            self.tmp_path / "bug5_low_overlap",
            params={
                "witness_labels": {"muqaddimah.md": "أ", "matan.md": "ب"},
                "export_apparatus_format": ["markdown"],
            },
        )
        (ctx2.input_dir / "muqaddimah.md").write_text(
            "الحمد لله وبعد فهذه ترجمة المحقق المعاصر ووصف النسخ الخطية المحفوظة في مكتبة إسطنبول والقاهرة وباريس "
            "وقد اعتمدنا في إخراج هذه الطبعة الحديثة على فهارس المخطوطات المتأخرة ومقابلة الأصول المطبوعة.\n",
            encoding="utf-8",
        )
        (ctx2.input_dir / "matan.md").write_text(
            "كتاب الطهارة باب المياه الطاهرة التي يجوز الوضوء بها والغسل من الجنابة "
            "فإذا بلغ الماء قلتين لم يحمل الخبث كما ثبت في السنن المأثورة عن الصحابة والتابعين.\n",
            encoding="utf-8",
        )
        meja_i.run(ctx2)

        metrics2 = json.loads((ctx2.output_dir / "stemma_metrics.json").read_text(encoding="utf-8"))
        self.assertTrue(metrics2["low_overlap_warning"])
        self.assertLess(metrics2["min_overlap"], 0.15)
        self.assertTrue(any("LOW_OVERLAP_WARNING" in w for w in metrics2["warnings"]))
        summary2 = (ctx2.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("LOW_OVERLAP_WARNING", summary2)

        # 3. Shifted page boundaries across parallel witnesses stay aligned via content-based anchoring
        ctx3, _, _ = make_ctx(
            self.tmp_path / "bug5_anchored",
            params={
                "base_witness": "wit_a.md",
                "witness_labels": {"wit_a.md": "أ", "wit_b.md": "ب"},
                "export_apparatus_format": ["markdown"],
            },
        )
        s1 = "قال المصنف رحمه الله باب الكلام وما يتألف منه من الاسم والفعل والحرف في كلام العرب الفصحاء"
        s2 = "فالاسم ما أنبأ عن المسمى والفعل ما أنبأ عن حركة المسمى في الزمن الماضي والمضارع والأمر"
        s3 = "والحرف ما جاء لمعنى ليس باسم ولا فعل مثل هل وفي ولم وقد وسوف عند جمهرة النحاة"
        s4 = "وهذه الأقسام الثلاثة عليها مدار علم النحو والإعراب والبناء في لغة أهل البصرة والكوفة"
        # Witness A splits as [s1+s2], [s3+s4]
        (ctx3.input_dir / "wit_a.md").write_text(f"{s1} {s2}\n\n{s3} {s4}\n", encoding="utf-8")
        # Witness B has a leading intro + shifted splits [intro], [s1], [s2+s3 with 1 tashif], [s4]
        s3_var = s3.replace("البصرة", "البصرة")
        s2_var = s2.replace("حركة", "حركه")
        (ctx3.input_dir / "wit_b.md").write_text(
            f"مقدمة طبعة حديثة مختصرة للناشر\n\n{s1}\n\n{s2_var} {s3_var}\n\n{s4}\n",
            encoding="utf-8",
        )
        meja_i.run(ctx3)

        metrics3 = json.loads((ctx3.output_dir / "stemma_metrics.json").read_text(encoding="utf-8"))
        self.assertTrue(metrics3["content_anchoring"]["applied"])
        self.assertFalse(metrics3["low_overlap_warning"])
        self.assertLess(metrics3["distance_matrix"]["أ"]["ب"], 0.10)

    def test_bug6_arudh_verse_cleaning_strict_qasidah_voting_and_arabic_chart_shaping(self):
        from unittest import mock
        import lab_arudh_stylometry as ar

        # 1. Verse cleaner strips footnote digits and prose lead-in phrases
        self.assertEqual(ar.clean_verse_candidate("وله أيضًا:"), (None, True))
        self.assertEqual(ar.clean_verse_candidate("قال الشاعر:"), (None, True))
        cleaned_v, had_intro = ar.clean_verse_candidate(
            "وله أيضًا: قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ(١) *** بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ٢ [3]"
        )
        self.assertTrue(had_intro)
        self.assertIsNotNone(cleaned_v)
        self.assertNotIn("وله أيضًا", cleaned_v)
        self.assertNotIn("١", cleaned_v)
        self.assertNotIn("٢", cleaned_v)
        self.assertNotIn("[3]", cleaned_v)
        self.assertIn("قِفَا نَبْكِ", cleaned_v)
        self.assertIn("فَحَوْمَلِ", cleaned_v)

        # 2. Strict qasidah_voted must NOT override high-confidence الطويل into الكامل
        tawil_verse = ar.scan_arabic_verse(
            "وَأَبْيَضُ يُسْتَسْقَى الغَمَامُ بِوَجْهِهِ *** ثِمَالُ اليَتَامَى عِصْمَةٌ لِلْأَرَامِلِ"
        )
        self.assertEqual(tawil_verse["bahr"], "الطويل")
        self.assertGreaterEqual(tawil_verse["confidence"], 0.85)
        # Surround with 4 الكامل verses sharing the same rawi 'ل'
        kamil_pat = "111011011101101110110 111011011101101110110"
        run_verses = [
            {"pattern": kamil_pat, "bahr": "الكامل", "rawi": "ل", "confidence": 0.96},
            {"pattern": kamil_pat, "bahr": "الكامل", "rawi": "ل", "confidence": 0.95},
            dict(tawil_verse),
            {"pattern": kamil_pat, "bahr": "الكامل", "rawi": "ل", "confidence": 0.96},
            {"pattern": kamil_pat, "bahr": "الكامل", "rawi": "ل", "confidence": 0.94},
        ]
        voted = ar.apply_qasidah_voting(run_verses)
        self.assertEqual(voted[2]["bahr"], "الطويل")
        self.assertFalse(voted[2].get("qasidah_voted", False))

        # 3. Arabic chart shaping transforms Arabic strings into reshaped Presentation Forms-B & BiDi visual order
        shaped = ar.shape_arabic_for_chart("الطويل")
        self.assertNotEqual(shaped, "الطويل")
        self.assertTrue(any("\uFE70" <= ch <= "\uFEFC" for ch in shaped), f"Expected Presentation Forms-B in {shaped!r}")
        # Visual RTL order puts initial Alif (\uFE8D) on the right (end of string) and final Lam (\uFEDE) on the left (start)
        self.assertEqual(shaped[-1], "\uFE8D")
        self.assertEqual(shaped[0], "\uFEDE")

        # Also verify arabic_reshaper + bidi.algorithm.get_display delegation when libraries are present
        fake_reshaper = SimpleNamespace(reshape=lambda s: f"R({s})")
        fake_bidi_alg = SimpleNamespace(get_display=lambda s: f"B({s})")
        fake_bidi_pkg = SimpleNamespace(algorithm=fake_bidi_alg)
        with mock.patch.dict(
            sys.modules,
            {"arabic_reshaper": fake_reshaper, "bidi": fake_bidi_pkg, "bidi.algorithm": fake_bidi_alg},
        ):
            self.assertEqual(ar.shape_arabic_for_chart("الطويل"), "B(R(الطويل))")

    def test_bug7_qiraat_lahajat_rejects_audit_fps_keeps_tps_and_repels_map_labels(self):
        import math
        import lab_qiraat_phonology as meja_j

        # 1. All 5 audit false positives must be rejected
        fp_passages = [
            {
                "page_id": "fp_bio",
                "book_title": "الكتاب",
                "page": 1,
                "text": "ونسبته إلى النخع قبيلة كبيرة معروفة باليمن وقد ولد بها.",
            },
            {
                "page_id": "fp_aliyah",
                "book_title": "الكتاب",
                "page": 2,
                "text": "وقد بلغ في كلامه الرتب العالية والمكانة العالية والدرجة العالية بين العلماء.",
            },
            {
                "page_id": "fp_nafi_adj",
                "book_title": "الكتاب",
                "page": 3,
                "text": "قال المصنف: هذا كتاب علم نافعٌ وبحث نافعٌ لكل طالب في العربية.",
            },
            {
                "page_id": "fp_shaybani",
                "book_title": "الكتاب",
                "page": 4,
                "text": "وحكى أبو عمرو الشيباني في كتاب الجيم قصة طويلة عن الشعراء.",
            },
            {
                "page_id": "fp_itba_fath",
                "book_title": "الكتاب",
                "page": 5,
                "text": "قال في لغة تميم: يقال هذا اللفظ بفتح النون وكسر العين.",
            },
        ]
        fp_res = meja_j.extract_lahajat_from_passages(fp_passages)
        fp_pids = {e["passage_id"] for e in fp_res["extractions"]}
        self.assertNotIn("fp_bio", fp_pids)
        self.assertNotIn("fp_aliyah", fp_pids)
        self.assertEqual(fp_res["tribe_totals"].get("يمن", 0), 0)
        self.assertEqual(fp_res["tribe_totals"].get("أهل العالية", 0), 0)
        self.assertEqual(fp_res["qurra_totals"].get("نافع", 0), 0)
        self.assertEqual(fp_res["qurra_totals"].get("أبو عمرو", 0), 0)
        self.assertEqual(fp_res["phenomena_totals"].get("itba_harakat", 0), 0)

        # 2. Valid true positives remain accurately detected
        tp_passages = [
            {
                "page_id": "tp_nafi",
                "book_title": "المحتسب",
                "page": 10,
                "text": "وقرأ نافع بالإمالة في رؤوس الآي، وفي لغة هذيل الفخفخة بإبدال الحاء عينا.",
            },
            {
                "page_id": "tp_itba",
                "book_title": "الخصائص",
                "page": 20,
                "text": "وفي لغة أهل العالية وتميم إتباع الكسرة للكسرة في نحو بهِ ومِنهِ.",
            },
        ]
        tp_res = meja_j.extract_lahajat_from_passages(tp_passages)
        self.assertGreaterEqual(tp_res["qurra_totals"].get("نافع", 0), 1)
        self.assertGreaterEqual(tp_res["qurra_phenomena"]["نافع"].get("imalah", 0), 1)
        self.assertGreaterEqual(tp_res["tribe_totals"].get("هذيل", 0), 1)
        self.assertGreaterEqual(tp_res["tribe_totals"].get("أهل العالية", 0), 1)
        self.assertGreaterEqual(tp_res["phenomena_totals"].get("itba_harakat", 0), 1)

        # 3. Map label repulsion separates dense Hijaz/Najd markers cleanly
        dense_tribes = ["قريش", "أهل مكة", "ثقيف", "هذيل", "كنانة", "خزاعة", "حجاز", "أهل الحرمين"]
        pts = [(meja_j.CLASSICAL_TRIBE_GEO[t]["lon"], meja_j.CLASSICAL_TRIBE_GEO[t]["lat"]) for t in dense_tribes]
        repelled = meja_j._compute_repelled_label_positions(pts, dense_tribes)
        self.assertEqual(len(repelled), len(dense_tribes))
        # Closest raw pair (قريش & أهل مكة) is ~0.036 deg apart; repelled labels must be clearly separated
        raw_d = math.hypot(pts[0][0] - pts[1][0], pts[0][1] - pts[1][1])
        rep_d = math.hypot(repelled[0][0] - repelled[1][0], repelled[0][1] - repelled[1][1])
        self.assertGreater(rep_d, max(raw_d * 10.0, 0.8))

    def test_bug8_shamela_bulk_export_manifest_formats_includes_parquet_when_written(self):
        from unittest import mock
        import shamela_bulk_export

        ctx, _, _ = make_ctx(
            self.tmp_path / "bug8_parquet",
            params={
                "source": "drive_dump",
                "formats": ["jsonl", "markdown"],
                "preserve_citations": True,
            },
        )
        (ctx.input_dir / "sample.jsonl").write_text(
            json.dumps(
                {
                    "book_id": "77",
                    "title": "الكتاب",
                    "author": "سيبويه",
                    "juz": 1,
                    "page": 10,
                    "text": "باب علم ما الكلم من العربية فالاسم والفعل والحرف",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        def fake_write_parquet(records, parquet_path):
            Path(parquet_path).write_bytes(b"PAR1dummyparquetPAR1")
            return True

        with mock.patch.object(shamela_bulk_export, "_write_parquet", side_effect=fake_write_parquet):
            shamela_bulk_export.run(ctx)

        manifest = json.loads((ctx.output_dir / "index_manifest.json").read_text(encoding="utf-8"))
        self.assertTrue(manifest["parquet_generated"])
        self.assertIn("parquet", manifest["formats"])
        self.assertIn("jsonl", manifest["formats"])
        self.assertIn("markdown", manifest["formats"])
        summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("parquet", summary)

        # Conversely, when _write_parquet returns False and no parquet file exists, formats must NOT include 'parquet'
        ctx2, _, _ = make_ctx(
            self.tmp_path / "bug8_no_parquet",
            params={"source": "drive_dump", "formats": ["jsonl", "parquet", "markdown"]},
        )
        (ctx2.input_dir / "sample.jsonl").write_text(
            json.dumps(
                {
                    "book_id": "78",
                    "title": "الخصائص",
                    "juz": 1,
                    "page": 1,
                    "text": "باب القول على اللغة وما هي عند أهل العربية",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        with mock.patch.object(shamela_bulk_export, "_write_parquet", return_value=False):
            shamela_bulk_export.run(ctx2)
        manifest2 = json.loads((ctx2.output_dir / "index_manifest.json").read_text(encoding="utf-8"))
        self.assertFalse(manifest2["parquet_generated"])
        self.assertNotIn("parquet", manifest2["formats"])

    def test_bug6_polish_native_bidi_no_double_reversal_ajuz_tail_dedup_and_qasidah_voted(self):
        from unittest import mock
        import lab_arudh_stylometry as ar
        import plot_utils

        # 1. Mock Matplotlib >= 3.11 native HarfBuzz/FriBidi (ft2font.LayoutItem) -> NO double-reversal
        fake_ft2 = SimpleNamespace(LayoutItem=object)
        fake_mpl = SimpleNamespace(ft2font=fake_ft2)
        fake_reshaper = SimpleNamespace(reshape=lambda s: f"R({s})")
        fake_bidi_alg = SimpleNamespace(get_display=lambda s: f"B({s})")
        fake_bidi_pkg = SimpleNamespace(algorithm=fake_bidi_alg)
        with mock.patch.dict(
            sys.modules,
            {
                "matplotlib": fake_mpl,
                "matplotlib.ft2font": fake_ft2,
                "arabic_reshaper": fake_reshaper,
                "bidi": fake_bidi_pkg,
                "bidi.algorithm": fake_bidi_alg,
            },
        ):
            self.assertTrue(ar._matplotlib_has_native_bidi())
            self.assertEqual(ar.shape_arabic_for_chart("توزيع البحور العروضية"), "توزيع البحور العروضية")
            self.assertEqual(plot_utils.ar("توزيع البحور العروضية"), "توزيع البحور العروضية")
            # Explicit force=True still performs shaping for non-HarfBuzz canvas/mixed fpdf2 lines
            self.assertEqual(ar.shape_arabic_for_chart("الطويل", force=True), "B(R(الطويل))")

        # _PLOT_WORKER must use plot_utils.ar + plot_utils.configure_arabic_matplotlib
        self.assertIn("plot_utils.configure_arabic_matplotlib", ar._PLOT_WORKER)
        self.assertIn("plot_utils.ar(", ar._PLOT_WORKER)
        self.assertNotIn("ar_mod.shape_arabic_for_chart", ar._PLOT_WORKER)
        # Typst PDF helper isolates Latin token inside mixed RTL title
        self.assertIn("#text(dir: ltr)[Meja C]", ar._wrap_typst_ltr_runs("تقرير العروض والأسلوبية — Meja C"))

        # 2. Trailing prose & edition apparatus tails at end of ajuz are stripped cleanly
        v_tail1, _ = ar.clean_verse_candidate(
            "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ *** بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ ومنه:"
        )
        v_tail2, _ = ar.clean_verse_candidate(
            "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ *** بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ ومن شعره:"
        )
        v_tail3, _ = ar.clean_verse_candidate(
            "عَلَى قَدْرِ أَهْلِ العَزْمِ تَأْتِي العَزَائِمُ *** وَتَأْتِي عَلَى قَدْرِ الكِرَامِ المَكَارِمُ الفوات: تخالهم."
        )
        v_tail4, _ = ar.clean_verse_candidate(
            "عَلَى قَدْرِ أَهْلِ العَزْمِ تَأْتِي العَزَائِمُ *** وَتَأْتِي عَلَى قَدْرِ الكِرَامِ المَكَارِمُ الفوات: أعذاره."
        )
        for cleaned, forbidden in (
            (v_tail1, "ومنه"),
            (v_tail2, "ومن شعره"),
            (v_tail3, "الفوات"),
            (v_tail4, "أعذاره"),
        ):
            self.assertIsNotNone(cleaned)
            self.assertNotIn(forbidden, cleaned)

        # 3. End-to-end run deduplicates identical verses ([0] and [2]) and records bool qasidah_voted on every verse
        v_a = "وَأَبْيَضُ يُسْتَسْقَى الغَمَامُ بِوَجْهِهِ *** ثِمَالُ اليَتَامَى عِصْمَةٌ لِلْأَرَامِلِ"
        v_b = "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ *** بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"
        v_a_dup = "وابيض يستسقى الغمام بوجهه *** ثمال اليتامى عصمة للارامل ومنه:"
        ctx, _, _ = make_ctx(
            self.tmp_path / "bug6_polish_run",
            params={
                "task": "arudh",
                "input_mode": "poetry_only",
                "poem_lines": [v_a, v_b, v_a_dup],
            },
        )
        ar.run(ctx)
        analysis = json.loads((ctx.output_dir / "analysis.json").read_text(encoding="utf-8"))
        verses = analysis["arudh"]["verses"]
        self.assertEqual(len(verses), 2, f"Expected deduplicated 2 verses, got {len(verses)}")
        for item in verses:
            self.assertIn("qasidah_voted", item)
            self.assertIsInstance(item["qasidah_voted"], bool)

    def test_bug5_polish_strips_edition_headings_and_unseparated_apparatus_keeps_matan(self):
        import lab_tahqiq_stemma as meja_i

        raw_ed1 = (
            "---\nbook_id: 100\n---\n"
            "# دلائل الإعجاز ت هنداوي\n"
            "[ج 1 / ص 10]\n"
            "حمد الشاكرين وشكر الحامدين والنظم توخي معاني النحو في الكلام.\n"
            "في هامش المطبوعة: كذا في الأصل المعتمد.\n"
            "في س: زيادة واو في أول السطر.\n"
            "انظر الفقرة ٤٢ من مقدمة التحقيق.\n"
            "بتحقيق د. عبد الحميد هنداوي.\n"
            "طرابلس لبنان — ياسين الأيوبي.\n"
        )
        raw_ed2 = (
            "# دلائل الإعجاز ت شاكر\n"
            "[ج 1 / ص 12]\n"
            "حمد الشاكرين وشكر الحامدين والنظم توخي معاني النحو في الكلام.\n"
            "في المطبوعة بغير هذا الوجه.\n"
            "بتحقيقنا في الطبعة المنقحة.\n"
        )
        cleaned1, _ = meja_i.clean_turath_witness_text(raw_ed1)
        cleaned2, _ = meja_i.clean_turath_witness_text(raw_ed2)

        for forbidden in (
            "هنداوي",
            "ت شاكر",
            "الأيوبي",
            "هامش المطبوعة",
            "في المطبوعة",
            "في س:",
            "انظر الفقرة",
            "بتحقيق د.",
            "بتحقيقنا",
            "طرابلس لبنان",
        ):
            self.assertNotIn(forbidden, cleaned1)
            self.assertNotIn(forbidden, cleaned2)

        # Classical matan phrase containing 'الشاكرين' MUST be preserved intact
        self.assertIn("حمد الشاكرين", cleaned1)
        self.assertIn("حمد الشاكرين", cleaned2)

        # Collation between the two cleaned editions produces 0 false ibdal_taqdim from editor titles/notes
        ctx, _, _ = make_ctx(
            self.tmp_path / "bug5_polish_run",
            params={"preprocess_markup": True, "export_apparatus_format": ["markdown"]},
        )
        (ctx.input_dir / "witness_a.md").write_text(raw_ed1, encoding="utf-8")
        (ctx.input_dir / "witness_b.md").write_text(raw_ed2, encoding="utf-8")
        meja_i.run(ctx)
        metrics = json.loads((ctx.output_dir / "stemma_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(metrics["variant_totals"].get("ibdal_taqdim", 0), 0)

    def test_bug4_polish_html_entities_unescaped_before_typst_ltr_wrapping(self):
        import publish_document

        md = "انظر الصفحة ٦٠٨/&rlm;١٢ وفي الحاشية&nbsp;نص&lrm; مع &zwj;فصل&zwnj; وكود `x = 1` ورابط https://example.com/a."
        typ = publish_document.markdown_to_typst(md, title="دلائل &rlm;الإعجاز", rtl=True)
        self.assertNotIn("&#text(dir: ltr)[rlm];", typ)
        self.assertNotIn("&rlm;", typ)
        self.assertNotIn("&lrm;", typ)
        self.assertNotIn("&nbsp;", typ)
        self.assertNotIn("&zwj;", typ)
        self.assertNotIn("&zwnj;", typ)
        self.assertIn("٦٠٨/١٢", typ)
        self.assertIn(r"#text(dir: ltr)[https:\/\/example.com/a.]", typ)

    def test_bug3_polish_assess_ocr_page_noise_flags_calligraphic_cover_and_keeps_clean_matan(self):
        import ocr_pdf_to_drive as ocr

        garbled_cover = "كثَابُ َلاَِلِ اأاخازٍ: ثَالي َالَّح الإمام أبِيَرِ، َبد الَاهِر"
        res_cover = ocr.assess_ocr_page_noise(garbled_cover)
        self.assertTrue(res_cover["is_noisy_page"], f"Expected calligraphic cover flagged noisy, got {res_cover}")
        self.assertGreaterEqual(res_cover["noise_ratio"], 0.20)
        self.assertEqual(res_cover["noise_reason"], "arabic_ocr_orthographic_noise")

        # Normal classical Arabic body pages (both unvocalized and fully vocalized) must stay clean
        clean_pages = [
            "بسم الله الرحمن الرحيم، الحمد لله رب العالمين، والصلاة والسلام على سيدنا محمد وعلى آله وصحبه أجمعين. أما بعد فإن النظم هو توخي معاني النحو فيما بين الكلم على حسب الأغراض التي يصاغ لها الكلام.",
            "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ، الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَاعْلَمْ أَنَّ الفَصَاحَةَ وَالبَلَاغَةَ تَظْهَرَانِ فِي تَأْلِيفِ الكَلَامِ وَحُسْنِ النَّظْمِ.",
        ]
        for page_txt in clean_pages:
            res_clean = ocr.assess_ocr_page_noise(page_txt)
            self.assertFalse(res_clean["is_noisy_page"], f"Clean matan wrongly flagged noisy: {res_clean}")


if __name__ == "__main__":
    unittest.main()
