import http.server
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import colab_runner  # noqa: E402
import drive_io  # noqa: E402
import shamela_bulk_export  # noqa: E402


class TestReviewFixesPython(unittest.TestCase):
    def test_post_webhook_retries_502_and_succeeds(self):
        attempts = {"n": 0}

        class FlakyWebhook(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                attempts["n"] += 1
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if attempts["n"] < 3:
                    self.send_response(502)
                    self.end_headers()
                    self.wfile.write(b"Bad Gateway")
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"accepted":true}')

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FlakyWebhook)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            colab_runner._post_webhook(
                f"http://127.0.0.1:{srv.server_port}",
                "job_retry",
                "sec",
                {"event": "completed"},
                retry_delay_base=0.01,
            )
            self.assertEqual(attempts["n"], 3)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_shamela_mcp_rejects_jsonrpc_error_and_openiti_accepts_ara1_files(self):
        # 1. JSON-RPC error payload raises instead of silently marking book done with 0 pages
        class RpcErr(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                body = json.dumps({"jsonrpc": "2.0", "id": 1, "error": {"code": -32000, "message": "book not found"}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RpcErr)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with self.assertRaises(RuntimeError):
                shamela_bulk_export._mcp_call(
                    f"http://127.0.0.1:{srv.server_port}/mcp",
                    "shamela_open",
                    {"book_id": "1", "page": 1},
                )
        finally:
            srv.shutdown()
            srv.server_close()

        # 2. OpenITI files like '0392IbnJinni.Khasais.Shamela0009986-ara1' are extracted cleanly
        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td) / "in"
            in_dir.mkdir()
            (in_dir / "0392IbnJinni.Khasais.Shamela0009986-ara1").write_text("باب القول على اللغة", encoding="utf-8")
            recs = shamela_bulk_export._extract_from_drive_dump(in_dir, set())
            self.assertEqual(len(recs), 1)
            self.assertIn("القول", recs[0]["text"])

    def test_uv_env_uses_constraints_flag_minus_c_not_minus_r(self):
        src = (REPO_ROOT / "runner" / "uv_env.py").read_text(encoding="utf-8")
        self.assertIn('"-c"', src)
        self.assertNotIn('"-r"', src)

    def test_runner_and_token_broker_send_custom_user_agent_for_cloudflare_edge(self):
        seen_uas = {}

        class HeaderCaptureHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                seen_uas[self.path] = self.headers.get("User-Agent", "")
                if self.path.endswith("/tokens"):
                    body = json.dumps({"drive_access_token": "at_edge_ok", "expires_in_sec": 3600}).encode()
                else:
                    body = b'{"accepted":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HeaderCaptureHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base_url = f"http://127.0.0.1:{srv.server_port}"
            colab_runner._post_webhook(base_url, "job_ua", "sec_ua", {"event": "started"})
            dio = drive_io.DriveIO(
                worker_base_url=base_url,
                job_id="job_ua",
                job_secret="sec_ua",
                drive_folder_ids={"root": "r", "cache": "c", "job_output": "o"},
            )
            tok = dio.ensure_token(force_refresh=True)
            self.assertEqual(tok, "at_edge_ok")
            self.assertEqual(seen_uas.get("/api/jobs/job_ua/webhook"), "ColabHubRunner/1.0")
            self.assertEqual(seen_uas.get("/api/jobs/job_ua/tokens"), "ColabHubRunner/1.0")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_shamela_mcp_uses_int_book_id_and_page_id_parses_json_and_balances_books(self):
        received_args = []

        class LiveSchemaShamela(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                rpc = json.loads(raw.decode("utf-8"))
                args = rpc["params"]["arguments"]
                received_args.append(args)
                # Enforce strict live Shamela MCP schema (additionalProperties: false)
                if not isinstance(args.get("book_id"), int) or not isinstance(args.get("page_id"), int) or set(args.keys()) - {"book_id", "page_id", "field", "max_chars", "cursor"}:
                    body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"isError": True, "content": [{"type": "text", "text": "invalid_arguments"}]}}).encode()
                else:
                    bid = args["book_id"]
                    pid = args["page_id"]
                    payload = {
                        "book_id": bid,
                        "page_id": pid,
                        "text": f"نص عربي من الكتاب {bid} صفحة {pid}",
                        "citation": {"markdown": f"[كتاب {bid} (٢/ {pid})](https://shamela.ws/book/{bid}/{pid})"},
                        "navigation": {"previous_page_id": pid - 1 if pid > 1 else None, "next_page_id": pid + 1},
                    }
                    body = json.dumps({
                        "jsonrpc": "2.0",
                        "id": 1,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
                            "structuredContent": payload,
                        },
                    }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LiveSchemaShamela)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "in").mkdir()
                (root / "out").mkdir()
                ctx = SimpleNamespace(
                    job_id="j_sh_live",
                    recipe="shamela_bulk_export",
                    params={
                        "source": "shamela_mcp",
                        "book_ids": ["23018", "9986", "12017", "14246"],
                        "max_pages": 8,  # Should fetch 2 balanced pages per book!
                        "formats": ["jsonl", "markdown"],
                    },
                    input_dir=root / "in",
                    output_dir=root / "out",
                    cache_dir=root / "cache",
                    drive_io=SimpleNamespace(drive_folder_ids={"root": "r"}),
                    tokens={"shamela_mcp_url": f"http://127.0.0.1:{srv.server_port}/mcp"},
                    checkpoint={},
                    cache_hf_to_drive=False,
                    save_checkpoint=lambda d: None,
                    report_progress=lambda pct, msg, lvl="info": None,
                )
                orig_min, orig_max = shamela_bulk_export.DEFAULT_DELAY_MIN_SEC, shamela_bulk_export.DEFAULT_DELAY_MAX_SEC
                shamela_bulk_export.DEFAULT_DELAY_MIN_SEC = 0.0
                shamela_bulk_export.DEFAULT_DELAY_MAX_SEC = 0.0
                try:
                    shamela_bulk_export.run(ctx)
                finally:
                    shamela_bulk_export.DEFAULT_DELAY_MIN_SEC = orig_min
                    shamela_bulk_export.DEFAULT_DELAY_MAX_SEC = orig_max

                self.assertTrue(all(isinstance(a["book_id"], int) and isinstance(a["page_id"], int) and "page" not in a for a in received_args))
                rows = [json.loads(l) for l in (root / "out" / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
                counts = {}
                for r in rows:
                    counts[str(r["book_id"])] = counts.get(str(r["book_id"]), 0) + 1
                    self.assertNotIn('"navigation"', r["text"])
                    self.assertIn("نص عربي من الكتاب", r["text"])
                self.assertEqual(counts, {"23018": 2, "9986": 2, "12017": 2, "14246": 2})
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
