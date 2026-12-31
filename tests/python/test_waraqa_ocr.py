"""Unit tests for Waraqa CPU ONNX Arabic/Turath OCR integration in ocr_pdf_to_drive & bootstrap_hub."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import bootstrap_hub  # noqa: E402
import ocr_pdf_to_drive  # noqa: E402


def _make_ctx(tmp_dir: Path, params=None, checkpoint=None, cache_hf_to_drive=True):
    input_dir = tmp_dir / "input"
    output_dir = tmp_dir / "output"
    cache_dir = tmp_dir / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    saved_cp = {}
    progress = []
    synced = []
    uploaded = []

    def sync_cache_bundle(bundle, dst_dir, **kwargs):
        synced.append((bundle, Path(dst_dir)))
        Path(dst_dir).mkdir(parents=True, exist_ok=True)
        return False

    def upload_cache_bundle_atomic(bundle, src_dir, on_heartbeat=None):
        uploaded.append((bundle, Path(src_dir)))
        return f"drive_id_{bundle}"

    ctx = SimpleNamespace(
        job_id="job_waraqa_test",
        recipe="ocr_pdf_to_drive",
        params=params or {},
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        drive_io=SimpleNamespace(
            drive_folder_ids={"root": "r", "cache": "ca", "corpora": "c"},
            sync_cache_bundle=sync_cache_bundle,
            upload_cache_bundle_atomic=upload_cache_bundle_atomic,
            archive_ext=".tar.zst",
        ),
        tokens={},
        checkpoint=checkpoint or {},
        cache_hf_to_drive=cache_hf_to_drive,
        save_checkpoint=lambda data: (saved_cp.clear(), saved_cp.update(data)),
        report_progress=lambda pct, msg, level="info": progress.append((pct, msg, level)),
    )
    return ctx, saved_cp, progress, synced, uploaded


class TestWaraqaOcrIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_constraints_file_is_isolated_cpu_only(self):
        cpath = REPO_ROOT / "recipes" / "constraints" / "ocr_waraqa.txt"
        self.assertTrue(cpath.exists(), "Missing recipes/constraints/ocr_waraqa.txt")
        content = cpath.read_text(encoding="utf-8")
        self.assertIn("waraqa>=0.1.2,<0.2.0", content)
        self.assertIn("onnxruntime", content)
        self.assertNotIn("torch", content)
        self.assertNotIn("transformers", content)
        self.assertNotIn("surya-ocr", content)

    def test_waraqa_pdf_isolated_venv_cli_flags_output_mapping_and_cache(self):
        ctx, saved_cp, _, synced, uploaded = _make_ctx(
            self.tmp_path / "pdf_run",
            params={
                "engine": "waraqa",
                "outputs": ["markdown", "searchable_pdf", "epub", "docx", "jsonl", "html"],
                "workers": 6,
                "page_breaks": True,
                "tashkeel": True,
            },
            cache_hf_to_drive=True,
        )
        pdf_file = ctx.input_dir / "sharh_ibn_aqil.pdf"
        pdf_file.write_bytes(b"%PDF-1.4\n%%EOF\n")

        fake_bin_dir = self.tmp_path / "fake_venv" / "bin"
        fake_bin_dir.mkdir(parents=True, exist_ok=True)
        fake_py = fake_bin_dir / "python"
        fake_waraqa = fake_bin_dir / "waraqa"
        fake_py.write_text("", encoding="utf-8")
        fake_waraqa.write_text("", encoding="utf-8")

        seen_calls = []

        def fake_subproc(cmd, **kwargs):
            seen_calls.append((list(cmd), dict(kwargs.get("env") or {})))
            out_idx = cmd.index("-o") + 1
            work_out = Path(cmd[out_idx])
            work_out.mkdir(parents=True, exist_ok=True)
            (work_out / "book.md").write_text("# شَرْحُ ابْنِ عَقِيلٍ\n\nقَالَ الْمُصَنِّفُ.\n", encoding="utf-8")
            (work_out / "searchable.pdf").write_bytes(b"%PDF-1.4 searchable")
            (work_out / "book.epub").write_bytes(b"PK\x03\x04epub")
            (work_out / "book.docx").write_bytes(b"PK\x03\x04docx")
            (work_out / "book.jsonl").write_text('{"page":1,"text":"قَالَ"}\n', encoding="utf-8")
            (work_out / "book.html").write_text('<html lang="ar" dir="rtl"></html>', encoding="utf-8")
            (work_out / "assets").mkdir(exist_ok=True)
            (work_out / "assets" / "p0001_table.png").write_bytes(b"PNG")
            return SimpleNamespace(returncode=0, stdout=f"{work_out / 'book.md'}\n", stderr="")

        with (
            mock.patch.object(ocr_pdf_to_drive, "ensure_recipe_venv", return_value=fake_py) as mock_venv,
            mock.patch.object(ocr_pdf_to_drive.subprocess, "run", side_effect=fake_subproc),
        ):
            ocr_pdf_to_drive.run(ctx)

        # Isolated venv with system_site_packages=False and ocr_waraqa.txt
        mock_venv.assert_called_once()
        v_args, v_kwargs = mock_venv.call_args
        self.assertEqual(v_args[0], "ocr_waraqa")
        self.assertEqual(v_kwargs["packages"], ["waraqa"])
        self.assertFalse(v_kwargs["system_site_packages"])
        self.assertIsNotNone(v_kwargs["constraints_path"])
        self.assertEqual(Path(v_kwargs["constraints_path"]).name, "ocr_waraqa.txt")

        # Exact CLI flags & clean CPU env
        self.assertEqual(len(seen_calls), 1)
        cmd, env = seen_calls[0]
        self.assertEqual(cmd[0], str(fake_waraqa))
        self.assertEqual(cmd[1], str(pdf_file))
        self.assertNotIn("--page", cmd)
        self.assertIn("-o", cmd)
        self.assertIn("--workers", cmd)
        self.assertEqual(cmd[cmd.index("--workers") + 1], "6")
        self.assertIn("--page-breaks", cmd)
        self.assertEqual(env["HF_HOME"], str(ctx.cache_dir / "hf"))
        self.assertEqual(env["HF_HUB_CACHE"], str(ctx.cache_dir / "hf" / "hub"))
        self.assertNotIn("MODEL_CACHE_DIR", env)

        # Deterministic output mapping
        self.assertIn("شَرْحُ ابْنِ عَقِيلٍ", (ctx.output_dir / "sharh_ibn_aqil.md").read_text(encoding="utf-8"))
        self.assertTrue((ctx.output_dir / "sharh_ibn_aqil_searchable.pdf").exists())
        self.assertTrue((ctx.output_dir / "sharh_ibn_aqil.epub").exists())
        self.assertTrue((ctx.output_dir / "sharh_ibn_aqil.docx").exists())
        self.assertTrue((ctx.output_dir / "sharh_ibn_aqil.jsonl").exists())
        self.assertTrue((ctx.output_dir / "sharh_ibn_aqil.html").exists())
        self.assertTrue((ctx.output_dir / "assets" / "p0001_table.png").exists())

        # Checkpoint & Drive atomic cache
        self.assertEqual(saved_cp["completed_files"], ["sharh_ibn_aqil.pdf"])
        self.assertEqual(synced[0][0], "ocr_waraqa")
        self.assertEqual(uploaded[0][0], "ocr_waraqa")

        # Summary notes
        summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("`waraqa`", summary)
        self.assertIn("workers=6", summary)
        self.assertIn("reads printed Arabic tashkil natively", summary)

    def test_waraqa_single_page_image_uses_page_flag_module_fallback_and_txt_fallback(self):
        ctx, saved_cp, _, _, _ = _make_ctx(
            self.tmp_path / "img_run",
            params={
                "engine": "waraqa",
                "outputs": ["markdown"],
                "workers": 2,
                "page_breaks": False,
            },
            cache_hf_to_drive=False,
        )
        img_file = ctx.input_dir / "page_001.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n")

        # Intentionally omit waraqa binary to test fallback to `[py_bin, "-m", "waraqa.cli"]`
        fake_py = self.tmp_path / "no_bin_venv" / "bin" / "python"
        fake_py.parent.mkdir(parents=True, exist_ok=True)
        fake_py.write_text("", encoding="utf-8")

        seen_cmds = []

        def fake_subproc(cmd, **kwargs):
            seen_cmds.append(list(cmd))
            out_idx = cmd.index("-o") + 1
            work_out = Path(cmd[out_idx])
            work_out.mkdir(parents=True, exist_ok=True)
            # Only write book.txt to exercise defensive fallback -> <stem>.md
            (work_out / "book.txt").write_text("--- ص 1 ---\nبِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ\n", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout=f"{work_out / 'book.txt'}\n", stderr="")

        with (
            mock.patch.object(ocr_pdf_to_drive, "ensure_recipe_venv", return_value=fake_py),
            mock.patch.object(ocr_pdf_to_drive.subprocess, "run", side_effect=fake_subproc),
        ):
            ocr_pdf_to_drive.run(ctx)

        self.assertEqual(len(seen_cmds), 1)
        cmd = seen_cmds[0]
        self.assertEqual(cmd[:3], [str(fake_py), "-m", "waraqa.cli"])
        self.assertIn("--page", cmd)
        self.assertIn("-o", cmd)
        self.assertNotIn("--page-breaks", cmd)
        self.assertEqual(cmd[cmd.index("--workers") + 1], "2")

        md_out = ctx.output_dir / "page_001.md"
        self.assertTrue(md_out.exists())
        self.assertIn("بِسْمِ اللَّهِ", md_out.read_text(encoding="utf-8"))
        self.assertEqual(saved_cp["completed_files"], ["page_001.png"])

    def test_bootstrap_hub_registers_waraqa_cache_spec_and_warms_ocr_waraqa_bundle(self):
        self.assertIn("waraqa", bootstrap_hub.WARM_CACHE_SPECS)
        spec = bootstrap_hub.WARM_CACHE_SPECS["waraqa"]
        self.assertEqual(spec["bundle"], "ocr_waraqa")
        self.assertEqual(spec["kind"], "hf_repo")
        self.assertEqual(spec["repo_id"], "ieasybooks-org/waraqa")

        ctx, _, _, synced, uploaded = _make_ctx(
            self.tmp_path / "boot_run",
            params={"warm_caches": ["waraqa"]},
            cache_hf_to_drive=True,
        )
        with mock.patch.object(bootstrap_hub, "_warm_hf_repos") as mock_warm:
            detail = bootstrap_hub.warm_named_cache(ctx, "waraqa")

        mock_warm.assert_called_once_with(
            "waraqa",
            ["ieasybooks-org/waraqa"],
            ctx.cache_dir / "waraqa",
            hf_token="",
        )
        self.assertEqual(synced[0][0], "ocr_waraqa")
        self.assertEqual(uploaded[0][0], "ocr_waraqa")
        self.assertEqual(detail["bundle"], "ocr_waraqa.tar.zst")
        self.assertEqual(detail["status"], "warmed_and_uploaded")


if __name__ == "__main__":
    unittest.main()
