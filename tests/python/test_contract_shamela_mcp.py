import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import shamela_bulk_export  # noqa: E402

FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "mcp_contracts" / "shamela_open.json"
FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def make_ctx(tmp_dir: Path, params=None, tokens=None):
    input_dir = tmp_dir / "input"
    output_dir = tmp_dir / "output"
    cache_dir = tmp_dir / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    saved_cp = {}
    progress = []
    return (
        SimpleNamespace(
            job_id="job_contract",
            recipe="shamela_bulk_export",
            params=params or {},
            input_dir=input_dir,
            output_dir=output_dir,
            cache_dir=cache_dir,
            drive_io=SimpleNamespace(drive_folder_ids={"root": "r", "corpora": "c", "cache": "ca"}),
            tokens=tokens or {},
            checkpoint={},
            cache_hf_to_drive=False,
            save_checkpoint=lambda data: (saved_cp.clear(), saved_cp.update(data)),
            report_progress=lambda pct, msg, level="info": progress.append((pct, msg, level)),
        ),
        saved_cp,
        progress,
    )


class TestContractShamelaMcp(unittest.TestCase):
    def test_shamela_open_strict_integer_schema_and_pagination(self):
        seen_calls = []

        class StrictShamelaHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_calls.append(body)

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()

                if body.get("method") != "tools/call":
                    self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": body.get("id"), "result": {}}).encode())
                    return

                params = body.get("params") or {}
                tool_name = params.get("name")
                args = params.get("arguments") or {}

                # Enforce strict Shamela OpenAPI/MCP schema (no bool subclassing int, no extra 'page' key)
                if (
                    tool_name != "shamela_open"
                    or set(args.keys()) != {"book_id", "page_id"}
                    or type(args.get("book_id")) is not int
                    or type(args.get("page_id")) is not int
                ):
                    self.wfile.write(json.dumps(FIXTURE["invalid_arguments_error_response"]).encode("utf-8"))
                    return

                if args["page_id"] == 1:
                    self.wfile.write(json.dumps(FIXTURE["valid_response_page_1"]).encode("utf-8"))
                else:
                    self.wfile.write(json.dumps(FIXTURE["valid_response_page_2"]).encode("utf-8"))

            def log_message(self, format, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StrictShamelaHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        try:
            with tempfile.TemporaryDirectory() as td:
                ctx, saved_cp, _ = make_ctx(
                    Path(td),
                    params={
                        "source": "shamela_mcp",
                        "book_ids": ["23018"],
                        "max_pages": 5,
                        "formats": ["jsonl", "markdown"],
                    },
                    tokens={"shamela_mcp_url": f"http://127.0.0.1:{srv.server_address[1]}/mcp"},
                )
                with patch.object(shamela_bulk_export, "DEFAULT_DELAY_MIN_SEC", 0.0), patch.object(
                    shamela_bulk_export, "DEFAULT_DELAY_MAX_SEC", 0.0
                ):
                    shamela_bulk_export.run(ctx)

                # Verify exact wire payload matches golden request contract
                self.assertEqual(len(seen_calls), 2)
                for call in seen_calls:
                    args = call["params"]["arguments"]
                    self.assertIs(type(args["book_id"]), int)
                    self.assertIs(type(args["page_id"]), int)
                    self.assertNotIn("page", args)
                self.assertEqual(seen_calls[0]["params"], FIXTURE["valid_request"]["params"])

                jsonl_lines = (Path(td) / "output" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(jsonl_lines), 2)
                rec1 = json.loads(jsonl_lines[0])
                rec2 = json.loads(jsonl_lines[1])
                self.assertEqual(rec1["title"], "الكتاب لسيبويه")
                self.assertEqual(rec1["juz"], 1)
                self.assertEqual(rec1["page"], 3)
                self.assertEqual(rec2["page"], 4)
                self.assertEqual(saved_cp["total_records"], 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_fail_fast_on_non_integer_book_id_and_invalid_arguments_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            ctx, _, _ = make_ctx(
                Path(td),
                params={"source": "shamela_mcp", "book_ids": ["not-an-int"]},
                tokens={"shamela_mcp_url": "http://127.0.0.1:9/mcp"},
            )
            with self.assertRaises(ValueError) as cm:
                shamela_bulk_export.run(ctx)
            self.assertIn("integer", str(cm.exception))

        # Validate server error fixture also triggers explicit RuntimeError inside _mcp_call flow
        class ErrorShamelaHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(FIXTURE["invalid_arguments_error_response"]).encode("utf-8"))

            def log_message(self, format, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ErrorShamelaHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with self.assertRaises(RuntimeError) as cm:
                shamela_bulk_export._mcp_call(
                    f"http://127.0.0.1:{srv.server_address[1]}/mcp",
                    "shamela_open",
                    {"book_id": "23018", "page": 1},
                )
            self.assertIn("invalid_arguments", str(cm.exception))
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
