"""Unit tests for merge_corpora recipe, multi-input DriveIO, and heartbeat telemetry."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "runner"))
if str(REPO_ROOT / "recipes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "recipes"))

import colab_runner  # noqa: E402
import merge_corpora  # noqa: E402
from drive_io import DriveIO  # noqa: E402


class TestMergeCorporaRecipe(unittest.TestCase):
    def _make_ctx(self, tmp: Path, params=None):
        input_dir = tmp / "input"
        output_dir = tmp / "output"
        input_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        progress_events = []

        def report_progress(pct, msg, level="info"):
            progress_events.append((pct, msg, level))

        ctx = SimpleNamespace(
            job_id="job_merge_01",
            recipe="merge_corpora",
            params=params or {},
            input_dir=input_dir,
            output_dir=output_dir,
            cache_dir=tmp / "cache",
            report_progress=report_progress,
        )
        return ctx, progress_events

    def test_fan_in_merge_deterministic_dedup_and_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, progress = self._make_ctx(tmp)

            # Root drive_input has corpus.jsonl with book 200 page 2 & book 100 page 2
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"book_id": "200", "page_id": 2, "juz": 1, "page": 2, "title": "الكتاب الثاني", "text": "هذا نص عربي من الكتاب الثاني نص 200-2"}, ensure_ascii=False),
                        json.dumps({"book_id": "100", "page_id": 2, "juz": 1, "page": 2, "title": "الكتاب الأول", "text": "هذا نص عربي من الكتاب الأول نص 100-2"}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # source_01 has partial_100.jsonl with page 1 and duplicate page 2
            s1 = ctx.input_dir / "source_01"
            s1.mkdir()
            (s1 / "partial_100.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"book_id": "100", "page_id": 1, "juz": 1, "page": 1, "title": "الكتاب الأول", "text": "هذا نص عربي من الكتاب الأول نص 100-1"}, ensure_ascii=False),
                        json.dumps({"book_id": "100", "page_id": 2, "juz": 1, "page": 2, "title": "الكتاب الأول", "text": "هذا نص عربي مكرر من الكتاب الأول"}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            # source_02 has corpus.jsonl with book 200 page 1 and duplicate page 2
            s2 = ctx.input_dir / "source_02"
            s2.mkdir()
            (s2 / "corpus.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"book_id": "200", "page_id": 1, "juz": 1, "page": 1, "title": "الكتاب الثاني", "text": "هذا نص عربي من الكتاب الثاني نص 200-1"}, ensure_ascii=False),
                        json.dumps({"book_id": "200", "page_id": 2, "juz": 1, "page": 2, "title": "الكتاب الثاني", "text": "هذا نص عربي مكرر من الكتاب الثاني"}, ensure_ascii=False),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            merge_corpora.run(ctx)

            # Verify corpus.jsonl order & dedup
            merged_lines = (ctx.output_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
            merged = [json.loads(line) for line in merged_lines]
            self.assertEqual(
                [(r["book_id"], r["page_id"]) for r in merged],
                [("100", 1), ("100", 2), ("200", 1), ("200", 2)],
            )
            # First-seen record kept on collision (corpus.jsonl sorted before source_01/)
            self.assertEqual(merged[1]["text"], "هذا نص عربي من الكتاب الأول نص 100-2")

            # Verify book_<id>.md with [ج X / ص Y]
            md100 = (ctx.output_dir / "book_100.md").read_text(encoding="utf-8")
            self.assertIn("## [ج 1 / ص 1]", md100)
            self.assertIn("## [ج 1 / ص 2]", md100)
            self.assertIn("نص 100-1", md100)
            self.assertTrue((ctx.output_dir / "book_200.md").exists())

            # Verify index_manifest.json
            manifest = json.loads((ctx.output_dir / "index_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["source"], "merge_corpora")
            self.assertEqual(manifest["books_exported"], ["100", "200"])
            self.assertEqual(manifest["total_records"], 4)
            self.assertEqual(manifest["duplicates_removed"], 2)
            self.assertEqual(len(manifest["source_files"]), 3)

            # Verify SUMMARY_FOR_GEMINI.md
            summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("Merge Corpora Summary", summary)
            self.assertIn("Duplicates removed: `2`", summary)
            self.assertGreaterEqual(len(progress), 2)

    def test_empty_input_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            ctx, _ = self._make_ctx(Path(td))
            with self.assertRaises(ValueError):
                merge_corpora.run(ctx)


class TestDriveIoMultiInputs(unittest.TestCase):
    def test_resolve_and_download_inputs_isolates_subdirectories(self):
        dio = DriveIO(
            worker_base_url="https://example.workers.dev",
            job_id="job_1",
            job_secret="sec_1",
            drive_folder_ids={"inbox": "f_in", "job_output": "f_out"},
        )
        seen_calls = []

        def fake_single(ref: str, dest: Path):
            seen_calls.append((ref, dest))
            p = dest / "corpus.jsonl"
            p.write_text('{"book_id":"1","page_id":1}\n', encoding="utf-8")
            return [p]

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            with patch.object(dio, "resolve_and_download_input", side_effect=fake_single):
                paths = dio.resolve_and_download_inputs(["drv_a", "drv_b"], base)

            self.assertEqual(len(paths), 2)
            self.assertEqual(seen_calls[0][1].name, "source_01")
            self.assertEqual(seen_calls[1][1].name, "source_02")
            self.assertTrue((base / "source_01" / "corpus.jsonl").exists())
            self.assertTrue((base / "source_02" / "corpus.jsonl").exists())


class TestRuntimeTelemetryCollection(unittest.TestCase):
    def test_collect_runtime_telemetry_with_mocked_nvidia_smi(self):
        fake_proc = subprocess.CompletedProcess(
            args=["nvidia-smi"],
            returncode=0,
            stdout="10240, 23034\n",
            stderr="",
        )
        with tempfile.TemporaryDirectory() as td:
            with (
                patch("colab_runner.shutil.which", return_value="/usr/bin/nvidia-smi"),
                patch("colab_runner.subprocess.run", return_value=fake_proc),
            ):
                metrics = colab_runner.collect_runtime_telemetry(td)

        self.assertEqual(metrics["vram_used_mb"], 10240)
        self.assertEqual(metrics["vram_total_mb"], 23034)
        self.assertIn("tmp_free_gb", metrics)
        self.assertGreaterEqual(metrics["tmp_free_gb"], 0.0)

    def test_collect_runtime_telemetry_graceful_without_gpu(self):
        with tempfile.TemporaryDirectory() as td:
            with patch("colab_runner.shutil.which", return_value=None):
                metrics = colab_runner.collect_runtime_telemetry(td)

        self.assertNotIn("vram_used_mb", metrics)
        self.assertIn("tmp_free_gb", metrics)


if __name__ == "__main__":
    unittest.main()
