"""Unit tests for long-running heartbeat, incremental checkpointing, resume, and soft-slice yield."""

from __future__ import annotations

import http.server
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "runner"))
sys.path.insert(0, str(ROOT / "recipes"))

import colab_runner  # noqa: E402
import shamela_bulk_export  # noqa: E402


class FakeDriveIO:
    """In-memory DriveIO double supporting job_output file upload/list/download/delete."""

    def __init__(self) -> None:
        self.drive_folder_ids = {"job_output": "folder_out_1"}
        self.files: Dict[str, Dict[str, Any]] = {}
        self._seq = 0
        self.upload_history: list[str] = []

    def upload_file_resumable(
        self,
        local_path: Path,
        parent_id: str,
        name: str | None = None,
        mime_type: str = "application/octet-stream",
        **kwargs,
    ) -> dict:
        self._seq += 1
        fid = f"fid_{self._seq}"
        fname = name or local_path.name
        self.files[fid] = {
            "id": fid,
            "name": fname,
            "parent_id": parent_id,
            "bytes": local_path.read_bytes(),
        }
        self.upload_history.append(fname)
        return {"id": fid, "name": fname}

    def list_files(self, parent_id: str, name_equals: str | None = None, page_size: int = 50) -> list[dict]:
        items = [
            {"id": f["id"], "name": f["name"]}
            for f in reversed(list(self.files.values()))
            if f["parent_id"] == parent_id and (name_equals is None or f["name"] == name_equals)
        ]
        return items[:page_size]

    def download_file(self, file_id: str, dst_path: Path) -> Path:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(self.files[file_id]["bytes"])
        return dst_path

    def delete_file(self, file_id: str) -> None:
        self.files.pop(file_id, None)


def _start_mock_shamela_server(book_pages: dict[int, int]):
    """Start a local Shamela MCP mock serving pages 1..N per book_id."""
    requested: list[tuple[int, int]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            args = body["params"]["arguments"]
            bid = int(args["book_id"])
            pid = int(args["page_id"])
            requested.append((bid, pid))
            total = book_pages.get(bid, 0)
            if pid > total:
                resp = {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": {"text": ""}}}
            else:
                nxt = pid + 1 if pid < total else None
                resp = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {
                        "structuredContent": {
                            "text": f"هذا نص عربي كامل من كتاب {bid} في صفحة {pid}",
                            "citation": {"markdown": f"[كتاب {bid} (1/ {pid})](https://shamela.ws/book/{bid}/{pid})"},
                            "navigation": {"next_page_id": nxt},
                        }
                    },
                }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(resp).encode("utf-8"))

        def log_message(self, fmt, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, requested


class TestShamelaIncrementalCheckpoint(unittest.TestCase):
    def test_incremental_checkpoint_uploads_partials_and_saves_state(self):
        srv, _ = _start_mock_shamela_server({101: 120})
        try:
            with tempfile.TemporaryDirectory() as td:
                dio = FakeDriveIO()
                checkpoints: list[dict] = []
                progress_events: list[tuple] = []

                ctx = SimpleNamespace(
                    job_id="job_inc",
                    recipe="shamela_bulk_export",
                    params={
                        "source": "shamela_mcp",
                        "book_ids": ["101"],
                        "max_pages": 200,
                        "checkpoint_interval_pages": 50,
                        "soft_slice_minutes": 0,
                        "formats": ["jsonl", "markdown"],
                    },
                    input_dir=Path(td) / "input",
                    output_dir=Path(td) / "output",
                    cache_dir=Path(td) / "cache",
                    drive_io=dio,
                    tokens={"shamela_mcp_url": f"http://127.0.0.1:{srv.server_port}/mcp"},
                    checkpoint={},
                    save_checkpoint=lambda d: checkpoints.append(dict(d)),
                    report_progress=lambda pct, msg, lvl="info": progress_events.append((pct, msg)),
                )
                ctx.output_dir.mkdir(parents=True, exist_ok=True)

                with patch.object(shamela_bulk_export, "DEFAULT_DELAY_MIN_SEC", 0.0), patch.object(
                    shamela_bulk_export, "DEFAULT_DELAY_MAX_SEC", 0.0
                ):
                    res = shamela_bulk_export.run(ctx)

                self.assertIsNone(res)
                # Mid-book checkpoints at page 50 and page 100, plus book completion + final
                mid_cps = [c for c in checkpoints if c.get("current_book") == "101"]
                self.assertEqual([c["last_page_id"] for c in mid_cps], [50, 100])
                self.assertGreaterEqual(dio.upload_history.count("partial_101.jsonl"), 3)
                # Final output has 120 unique records
                corpus_lines = (ctx.output_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(corpus_lines), 120)
                self.assertTrue((ctx.output_dir / "book_101.md").exists())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_resume_downloads_partials_skips_completed_and_deduplicates(self):
        srv, requested = _start_mock_shamela_server({10: 3, 20: 5})
        try:
            with tempfile.TemporaryDirectory() as td:
                dio = FakeDriveIO()
                # Seed Drive with completed book 10 and partial book 20 (pages 1..2)
                seed_dir = Path(td) / "seed"
                seed_dir.mkdir()
                p10 = seed_dir / "partial_10.jsonl"
                p10.write_text(
                    "\n".join(
                        json.dumps({"book_id": "10", "title": "كتاب 10", "author": "", "juz": 1, "page": i, "page_id": i, "text": f"هذا نص عربي من الكتاب العاشر صفحة {i}"})
                        for i in range(1, 4)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                p20 = seed_dir / "partial_20.jsonl"
                p20.write_text(
                    "\n".join(
                        json.dumps({"book_id": "20", "title": "كتاب 20", "author": "", "juz": 1, "page": i, "page_id": i, "text": f"هذا نص عربي من الكتاب العشرين صفحة {i}"})
                        for i in range(1, 3)
                    )
                    + "\n",
                    encoding="utf-8",
                )
                dio.upload_file_resumable(p10, parent_id="folder_out_1", name="partial_10.jsonl")
                dio.upload_file_resumable(p20, parent_id="folder_out_1", name="partial_20.jsonl")

                saved_cp: dict = {}
                ctx = SimpleNamespace(
                    job_id="job_resume",
                    recipe="shamela_bulk_export",
                    params={
                        "source": "shamela_mcp",
                        "book_ids": ["10", "20"],
                        "max_pages": 100,
                        "max_pages_per_book": 50,
                        "soft_slice_minutes": 0,
                        "formats": ["jsonl", "markdown"],
                    },
                    input_dir=Path(td) / "input",
                    output_dir=Path(td) / "output",
                    cache_dir=Path(td) / "cache",
                    drive_io=dio,
                    tokens={"shamela_mcp_url": f"http://127.0.0.1:{srv.server_port}/mcp"},
                    checkpoint={"completed_books": ["10"], "current_book": "20", "last_page_id": 2},
                    save_checkpoint=lambda d: saved_cp.update(d),
                    report_progress=lambda pct, msg, lvl="info": None,
                )
                ctx.output_dir.mkdir(parents=True, exist_ok=True)

                with patch.object(shamela_bulk_export, "DEFAULT_DELAY_MIN_SEC", 0.0), patch.object(
                    shamela_bulk_export, "DEFAULT_DELAY_MAX_SEC", 0.0
                ):
                    res = shamela_bulk_export.run(ctx)

                self.assertIsNone(res)
                # Must skip book 10 completely and resume book 20 starting at page_id 3
                self.assertEqual(requested, [(20, 3), (20, 4), (20, 5)])
                rows = [
                    json.loads(line)
                    for line in (ctx.output_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(len(rows), 8)
                self.assertEqual([(r["book_id"], r["page_id"]) for r in rows], [
                    ("10", 1), ("10", 2), ("10", 3),
                    ("20", 1), ("20", 2), ("20", 3), ("20", 4), ("20", 5),
                ])
                self.assertTrue((ctx.output_dir / "book_10.md").exists())
                self.assertTrue((ctx.output_dir / "book_20.md").exists())
                self.assertEqual(saved_cp["completed_books"], ["10", "20"])
                self.assertEqual(saved_cp["total_records"], 8)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_soft_slice_yield_and_resume_completes_cleanly(self):
        srv, requested = _start_mock_shamela_server({30: 6})
        try:
            with tempfile.TemporaryDirectory() as td:
                dio = FakeDriveIO()
                slice1_cp: dict = {}

                # Simulate monotonic clock advancing past soft_slice_minutes after 2 pages
                clock = {"t": 100.0}
                orig_parse = shamela_bulk_export._parse_shamela_open_result

                def tick_parse(resp, bid, pid):
                    if pid == 2:
                        clock["t"] += 3000.0  # > 45 min
                    return orig_parse(resp, bid, pid)

                ctx1 = SimpleNamespace(
                    job_id="job_slice",
                    recipe="shamela_bulk_export",
                    params={
                        "source": "shamela_mcp",
                        "book_ids": ["30"],
                        "max_pages": 50,
                        "soft_slice_minutes": 45,
                        "formats": ["jsonl", "markdown"],
                    },
                    input_dir=Path(td) / "in1",
                    output_dir=Path(td) / "out1",
                    cache_dir=Path(td) / "cache1",
                    drive_io=dio,
                    tokens={"shamela_mcp_url": f"http://127.0.0.1:{srv.server_port}/mcp"},
                    checkpoint={},
                    save_checkpoint=lambda d: slice1_cp.update(d),
                    report_progress=lambda pct, msg, lvl="info": None,
                )
                ctx1.output_dir.mkdir(parents=True, exist_ok=True)

                with patch.object(shamela_bulk_export, "DEFAULT_DELAY_MIN_SEC", 0.0), patch.object(
                    shamela_bulk_export, "DEFAULT_DELAY_MAX_SEC", 0.0
                ), patch.object(
                    shamela_bulk_export.time, "monotonic", side_effect=lambda: clock["t"]
                ), patch.object(
                    shamela_bulk_export, "_parse_shamela_open_result", side_effect=tick_parse
                ):
                    res1 = shamela_bulk_export.run(ctx1)

                self.assertIsInstance(res1, dict)
                self.assertTrue(res1["checkpoint_yield"])
                self.assertEqual(slice1_cp["current_book"], "30")
                self.assertEqual(slice1_cp["last_page_id"], 2)
                self.assertEqual(slice1_cp["completed_books"], [])

                # Slice 2 resumes on fresh output_dir using Drive partials + slice1_cp
                requested.clear()
                slice2_cp: dict = {}
                ctx2 = SimpleNamespace(
                    job_id="job_slice",
                    recipe="shamela_bulk_export",
                    params={
                        "source": "shamela_mcp",
                        "book_ids": ["30"],
                        "max_pages": 50,
                        "soft_slice_minutes": 45,
                        "formats": ["jsonl", "markdown"],
                    },
                    input_dir=Path(td) / "in2",
                    output_dir=Path(td) / "out2",
                    cache_dir=Path(td) / "cache2",
                    drive_io=dio,
                    tokens={"shamela_mcp_url": f"http://127.0.0.1:{srv.server_port}/mcp"},
                    checkpoint=dict(slice1_cp),
                    save_checkpoint=lambda d: slice2_cp.update(d),
                    report_progress=lambda pct, msg, lvl="info": None,
                )
                ctx2.output_dir.mkdir(parents=True, exist_ok=True)

                with patch.object(shamela_bulk_export, "DEFAULT_DELAY_MIN_SEC", 0.0), patch.object(
                    shamela_bulk_export, "DEFAULT_DELAY_MAX_SEC", 0.0
                ):
                    res2 = shamela_bulk_export.run(ctx2)

                self.assertIsNone(res2)
                self.assertEqual(requested, [(30, 3), (30, 4), (30, 5), (30, 6)])
                rows = [
                    json.loads(line)
                    for line in (ctx2.output_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual([r["page_id"] for r in rows], [1, 2, 3, 4, 5, 6])
                self.assertEqual(slice2_cp["completed_books"], ["30"])
                self.assertIsNone(slice2_cp["current_book"])
                self.assertIsNone(slice2_cp["last_page_id"])
        finally:
            srv.shutdown()
            srv.server_close()


class TestRunnerHeartbeatAndYield(unittest.TestCase):
    def test_runner_emits_heartbeat_stdout_flush_and_checkpoint_yield(self):
        webhooks: list[dict] = []

        class MockWorkerHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                if self.path.endswith("/webhook"):
                    webhooks.append(json.loads(raw))
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"accepted":true}')
                elif self.path.endswith("/tokens"):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"drive_access_token": "tok_test"}).encode("utf-8"))
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, fmt, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockWorkerHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        try:
            with tempfile.TemporaryDirectory() as td:
                tmp = Path(td)
                recipes_dir = tmp / "recipes"
                recipes_dir.mkdir()
                (recipes_dir / "yield_test.py").write_text(
                    "import time\n"
                    "def run(ctx):\n"
                    "    time.sleep(0.18)\n"
                    "    return {'checkpoint_yield': True, 'progress_pct': 42, 'message': 'Yield test'}\n",
                    encoding="utf-8",
                )
                cfg_path = tmp / "job_config.json"
                cfg_path.write_text(
                    json.dumps(
                        {
                            "job_id": "job_hb_yield",
                            "job_secret": "sec_1234567890",
                            "worker_base_url": f"http://127.0.0.1:{srv.server_port}",
                            "recipe": "yield_test",
                            "params": {},
                            "drive_folder_ids": {"job_output": "out_1", "custom_modules": ""},
                            "resume_from_checkpoint": False,
                            "cache_hf_to_drive": False,
                        }
                    ),
                    encoding="utf-8",
                )

                buf = io.StringIO()
                with patch.object(sys, "stdout", buf):
                    colab_runner.run_job(
                        config_path=str(cfg_path),
                        recipes_dir=str(recipes_dir),
                        work_root=str(tmp / "work"),
                        heartbeat_interval_sec=0.05,
                    )

                events = [w["event"] for w in webhooks]
                self.assertIn("started", events)
                self.assertIn("heartbeat", events)
                self.assertIn("checkpoint_yield", events)
                self.assertNotIn("completed", events)
                self.assertNotIn("failed", events)

                hb = next(w for w in webhooks if w["event"] == "heartbeat")
                self.assertEqual(hb.get("status"), "running")
                cy = next(w for w in webhooks if w["event"] == "checkpoint_yield")
                self.assertEqual(cy.get("progress_pct"), 42)
                self.assertIn("heartbeat job=job_hb_yield", buf.getvalue())
                self.assertIn("checkpoint_yield job=job_hb_yield", buf.getvalue())
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
