import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))

import colab_runner  # noqa: E402
import drive_io  # noqa: E402


class MockBackendState:
    def __init__(self):
        self.webhooks = []
        self.token_calls = 0
        self.token_mode = "ok"  # 'ok' | 'reauth_twice' | '401'
        self.drive_files = {}
        self.deleted_ids = []
        self.uploaded_files = []
        self.next_id = 1


def start_mock_server(state: MockBackendState):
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

            if parsed.path.endswith("/webhook"):
                body = json.loads(raw.decode("utf-8"))
                state.webhooks.append(body)
                if state.token_mode == "401":
                    return self._send_json(401, {"error": "unauthorized"})
                return self._send_json(200, {"accepted": True})

            if parsed.path.endswith("/tokens"):
                state.token_calls += 1
                if state.token_mode == "401":
                    return self._send_json(401, {"error": "unauthorized"})
                if state.token_mode == "reauth_twice" and state.token_calls <= 2:
                    return self._send_json(
                        503, {"error": "google_reauth_required", "retry_after_sec": 0.05}
                    )
                return self._send_json(200, {"drive_access_token": "at_mock_drive"})

            if "/upload/drive/v3/files" in parsed.path:
                qs = parse_qs(parsed.query)
                if qs.get("uploadType") == ["resumable"]:
                    meta = json.loads(raw.decode("utf-8")) if raw else {}
                    fid = f"drv_{state.next_id}"
                    state.next_id += 1
                    state.drive_files[fid] = {
                        "id": fid,
                        "name": meta.get("name", "file"),
                        "parents": meta.get("parents", []),
                        "appProperties": meta.get("appProperties", {}),
                        "bytes": b"",
                        "modifiedTime": f"2026-12-01T00:00:{state.next_id:02d}Z",
                    }
                    self.send_response(200)
                    self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/resumable/{fid}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                return self._send_json(200, {"id": "drv_direct"})

            return self._send_json(404, {"error": "not found"})

        def do_PUT(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            if self.path.startswith("/resumable/"):
                fid = self.path.split("/")[-1]
                state.drive_files[fid]["bytes"] = raw
                state.uploaded_files.append(state.drive_files[fid])
                return self._send_json(
                    200,
                    {
                        "id": fid,
                        "name": state.drive_files[fid]["name"],
                        "size": str(len(raw)),
                    },
                )
            return self._send_json(404, {"error": "not found"})

        def do_PATCH(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            fid = urlparse(self.path).path.split("/")[-1]
            meta = json.loads(raw.decode("utf-8"))
            if fid in state.drive_files:
                state.drive_files[fid]["name"] = meta.get("name", state.drive_files[fid]["name"])
                return self._send_json(200, {"id": fid, "name": state.drive_files[fid]["name"]})
            return self._send_json(404, {"error": "not found"})

        def do_DELETE(self):
            fid = urlparse(self.path).path.split("/")[-1]
            state.deleted_ids.append(fid)
            state.drive_files.pop(fid, None)
            self.send_response(204)
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/drive/v3/files":
                q = qs.get("q", [""])[0]
                matched = []
                for f in state.drive_files.values():
                    if f"name = '{f['name']}'" in q or ("name =" not in q):
                        if any(f"'{p}' in parents" in q for p in f.get("parents", [])) or "in parents" not in q:
                            matched.append({
                                "id": f["id"],
                                "name": f["name"],
                                "mimeType": f.get("mimeType", "application/octet-stream"),
                                "appProperties": f.get("appProperties", {}),
                                "modifiedTime": f.get("modifiedTime", ""),
                                "size": str(len(f.get("bytes", b""))),
                            })
                matched.sort(key=lambda x: x["modifiedTime"], reverse=True)
                return self._send_json(200, {"files": matched})

            if parsed.path.startswith("/drive/v3/files/"):
                fid = parsed.path.split("/")[-1]
                f = state.drive_files.get(fid)
                if not f:
                    return self._send_json(404, {"error": "not found"})
                if qs.get("alt") == ["media"]:
                    data = f.get("bytes", b"")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self._send_json(200, {
                    "id": f["id"],
                    "name": f["name"],
                    "mimeType": f.get("mimeType", "application/octet-stream"),
                    "appProperties": f.get("appProperties", {}),
                    "size": str(len(f.get("bytes", b""))),
                })

            return self._send_json(404, {"error": "not found"})

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server, f"http://127.0.0.1:{server.server_port}"


class TestColabRunner(unittest.TestCase):
    def setUp(self):
        self.state = MockBackendState()
        self.server, self.base_url = start_mock_server(self.state)
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.tmp.cleanup()

    def _make_drive(self, job_id="job_1"):
        return drive_io.DriveIO(
            worker_base_url=self.base_url,
            job_id=job_id,
            job_secret="sec_1",
            drive_folder_ids={
                "root": "f_root",
                "inbox": "f_inbox",
                "outputs": "f_out",
                "cache": "f_cache",
                "corpora": "f_corp",
                "models": "f_mod",
                "custom_modules": "f_cmod",
                "job_output": "f_job",
            },
            drive_api_base=f"{self.base_url}/drive/v3",
            drive_upload_base=f"{self.base_url}/upload/drive/v3",
        )

    def test_token_broker_503_retries_until_reauth_while_401_aborts(self):
        self.state.token_mode = "reauth_twice"
        dio = self._make_drive()
        tok = dio.ensure_token(force_refresh=True, max_reauth_wait_sec=2.0)
        self.assertEqual(tok, "at_mock_drive")
        self.assertEqual(self.state.token_calls, 3)

        self.state.token_mode = "401"
        with self.assertRaises(drive_io.JobRevokedError):
            dio.ensure_token(force_refresh=True, max_reauth_wait_sec=1.0)

    def test_atomic_cache_sync_uses_app_properties_sha256_deletes_duplicates_and_heals_corrupt(self):
        dio = self._make_drive("job_new")
        expected_name = f"test_bundle{dio.archive_ext}"
        # Seed an old duplicate in cache folder
        self.state.drive_files["old_dup"] = {
            "id": "old_dup",
            "name": expected_name,
            "parents": ["f_cache"],
            "appProperties": {"sha256": "oldhash"},
            "bytes": b"old",
            "modifiedTime": "2026-11-01T00:00:00Z",
        }
        src_dir = Path(self.tmp.name) / "cache_src"
        src_dir.mkdir()
        (src_dir / "model.bin").write_bytes(b"hello-model-weights")

        new_id = dio.upload_cache_bundle_atomic("test_bundle", src_dir)
        self.assertIn("old_dup", self.state.deleted_ids)
        self.assertEqual(self.state.drive_files[new_id]["name"], expected_name)
        self.assertIn("sha256", self.state.drive_files[new_id]["appProperties"])

        # Download & extract succeeds
        dst_dir = Path(self.tmp.name) / "cache_dst"
        hit = dio.sync_cache_bundle("test_bundle", dst_dir)
        self.assertTrue(hit)
        self.assertEqual((dst_dir / "model.bin").read_bytes(), b"hello-model-weights")

        # Corrupt sha256 -> deletes corrupt file and returns False
        self.state.drive_files[new_id]["appProperties"]["sha256"] = "0" * 64
        dst_dir2 = Path(self.tmp.name) / "cache_dst2"
        hit2 = dio.sync_cache_bundle("test_bundle", dst_dir2)
        self.assertFalse(hit2)
        self.assertIn(new_id, self.state.deleted_ids)

    def test_drive_input_resolution_rejects_google_doc_and_missing_checkpoint_is_empty(self):
        dio = self._make_drive()
        self.state.drive_files["gdoc_1"] = {
            "id": "gdoc_1",
            "name": "Notes",
            "mimeType": "application/vnd.google-apps.document",
            "parents": ["f_inbox"],
            "bytes": b"",
            "modifiedTime": "2026-12-01T00:00:00Z",
        }
        in_dir = Path(self.tmp.name) / "in"
        with self.assertRaises(ValueError):
            dio.resolve_and_download_input("inbox/Notes", in_dir)

        self.assertEqual(dio.load_checkpoint(), {})

    def test_runner_unlinks_config_sends_started_hb_caps_summary_and_skips_oversized_png(self):
        # Create a dummy recipe that writes >64KB summary and >1.5MB preview_chart.png
        recipe_dir = Path(self.tmp.name) / "recipes"
        recipe_dir.mkdir()
        (recipe_dir / "dummy_recipe.py").write_text(
            "from pathlib import Path\n"
            "def run(ctx):\n"
            "    (ctx.output_dir / 'SUMMARY_FOR_GEMINI.md').write_text('X' * 70000, encoding='utf-8')\n"
            "    (ctx.output_dir / 'preview_chart.png').write_bytes(b'0' * 1600000)\n",
            encoding="utf-8",
        )

        cfg_path = Path(self.tmp.name) / "job_config.json"
        cfg_path.write_text(
            json.dumps({
                "job_id": "job_run1",
                "job_secret": "sec_run1",
                "worker_base_url": self.base_url,
                "recipe": "dummy_recipe",
                "params": {},
                "drive_input": None,
                "drive_folder_ids": {
                    "root": "f_root",
                    "inbox": "f_inbox",
                    "outputs": "f_out",
                    "cache": "f_cache",
                    "corpora": "f_corp",
                    "models": "f_mod",
                    "custom_modules": "f_cmod",
                    "job_output": "f_job",
                },
                "resume_from_checkpoint": False,
                "max_runtime_sec": 300,
                "cache_hf_to_drive": False,
                "recipe_repo_raw_url": "",
            }),
            encoding="utf-8",
        )

        colab_runner.run_job(
            config_path=str(cfg_path),
            recipes_dir=str(recipe_dir),
            work_root=str(Path(self.tmp.name) / "work"),
            drive_api_base=f"{self.base_url}/drive/v3",
            drive_upload_base=f"{self.base_url}/upload/drive/v3",
        )

        # Config unlinked immediately
        self.assertFalse(cfg_path.exists())
        # First webhook is 'started', last is 'completed'
        self.assertGreaterEqual(len(self.state.webhooks), 2)
        self.assertEqual(self.state.webhooks[0]["event"], "started")
        completed = self.state.webhooks[-1]
        self.assertEqual(completed["event"], "completed")
        # Oversized preview_chart.png (>1.5MB) omitted from preview_chart_file_id
        self.assertIsNone(completed.get("preview_chart_file_id"))
        # Summary capped <= 65536 bytes
        sum_id = completed.get("summary_file_id")
        self.assertIsNotNone(sum_id)
        self.assertLessEqual(len(self.state.drive_files[sum_id]["bytes"]), 65536)

    def test_cap_summary_file_handles_multibyte_arabic_utf8_bytes_safely(self):
        out_dir = Path(self.tmp.name) / "arabic_sum"
        out_dir.mkdir()
        # Each Arabic letter + harakah is 4 UTF-8 bytes; construct > 70 KB UTF-8
        arabic_chunk = "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ — شَرْحُ الأَجُرُّومِيَّةِ\n"
        (out_dir / "SUMMARY_FOR_GEMINI.md").write_text(arabic_chunk * 900, encoding="utf-8")
        self.assertGreater((out_dir / "SUMMARY_FOR_GEMINI.md").stat().st_size, 65536)

        capped_path = colab_runner._cap_summary_file(out_dir, "job_ar", "video_multimodal_intel")
        raw = capped_path.read_bytes()
        self.assertLessEqual(len(raw), 65536)
        # Must decode strictly as valid UTF-8 with zero replacement characters
        decoded = raw.decode("utf-8", errors="strict")
        self.assertNotIn("\ufffd", decoded)
        self.assertIn("truncated to 64 KB cap", decoded)

    def test_upload_output_dir_preserves_keyframes_subfolder(self):
        # Add folder creation handling to mock backend by testing ensure_subfolder + upload_output_dir
        dio = self._make_drive("job_kf")
        out_dir = Path(self.tmp.name) / "out_kf"
        (out_dir / "keyframes").mkdir(parents=True)
        (out_dir / "SUMMARY_FOR_GEMINI.md").write_text("# ok\n", encoding="utf-8")
        (out_dir / "keyframes" / "kf_0001_0001500ms.jpg").write_bytes(b"\xff\xd8\xff\xd9")

        created_folders = []

        def fake_ensure_subfolder(parent_id, name):
            created_folders.append((parent_id, name))
            return f"fld_{name}"

        dio.ensure_subfolder = fake_ensure_subfolder  # type: ignore[method-assign]
        uploaded = dio.upload_output_dir(out_dir)
        names = [u["name"] for u in uploaded]
        self.assertIn("SUMMARY_FOR_GEMINI.md", names)
        self.assertIn("keyframes/kf_0001_0001500ms.jpg", names)
        # Top-level deliverables must precede subfolder keyframes so Telegram top-8 card stays clean
        self.assertLess(names.index("SUMMARY_FOR_GEMINI.md"), names.index("keyframes/kf_0001_0001500ms.jpg"))
        self.assertEqual(created_folders, [("f_job", "keyframes")])
        kf_entry = next(f for f in self.state.uploaded_files if f["name"] == "kf_0001_0001500ms.jpg")
        self.assertEqual(kf_entry["parents"], ["fld_keyframes"])

        # Re-uploading output_dir (e.g. after batch checkpoint) deduplicates existing files instead of creating duplicates
        (out_dir / "visual_events.json").write_text("[]", encoding="utf-8")
        dio.upload_output_dir(out_dir)
        second = dio.upload_output_dir(out_dir)
        ve_files = [f for f in self.state.drive_files.values() if f["name"] == "visual_events.json"]
        self.assertEqual(len(ve_files), 1)
        self.assertTrue(any(u["name"] == "visual_events.json" for u in second))

    def test_upload_cache_bundle_atomic_emits_periodic_heartbeat(self):
        import time

        dio = self._make_drive("job_hb_cache")
        src_dir = Path(self.tmp.name) / "hb_cache_src"
        src_dir.mkdir()
        (src_dir / "weights.bin").write_bytes(b"x" * 2048)

        orig_compress = dio._compress_dir

        def slow_compress(s_dir, arch_path, proc_ref=None):
            time.sleep(0.18)
            orig_compress(s_dir, arch_path, proc_ref=proc_ref)

        dio._compress_dir = slow_compress  # type: ignore[method-assign]
        beats = []
        new_id = dio.upload_cache_bundle_atomic(
            "small_bundle",
            src_dir,
            on_heartbeat=lambda msg: beats.append(msg),
            heartbeat_interval_sec=0.05,
        )
        self.assertTrue(new_id.startswith("drv_"))
        self.assertGreaterEqual(len(beats), 1)
        self.assertTrue(any("small_bundle" in b for b in beats))

    def test_persistent_vm_isolates_per_job_dirs_and_preserves_shared_caches(self):
        recipe_dir = Path(self.tmp.name) / "recipes_iso"
        recipe_dir.mkdir()
        (recipe_dir / "rec_iso.py").write_text(
            "from pathlib import Path\n"
            "def run(ctx):\n"
            "    marker = ctx.params.get('marker', 'm')\n"
            "    existing = sorted(p.name for p in ctx.output_dir.iterdir())\n"
            "    if any(name.startswith('artifact_') for name in existing):\n"
            "        raise RuntimeError(f'Dirty output_dir leaked from prior job: {existing}')\n"
            "    (ctx.output_dir / f'artifact_{marker}.txt').write_text(marker, encoding='utf-8')\n"
            "    hf_file = ctx.cache_dir / 'hf' / 'shared_weight.bin'\n"
            "    hf_file.parent.mkdir(parents=True, exist_ok=True)\n"
            "    hf_file.write_text('cached', encoding='utf-8')\n",
            encoding="utf-8",
        )
        work_root = Path(self.tmp.name) / "shared_vm_tmp"
        folder_ids = {
            "root": "f_root",
            "inbox": "f_inbox",
            "outputs": "f_out",
            "cache": "f_cache",
            "corpora": "f_corp",
            "models": "f_mod",
            "custom_modules": "f_cmod",
            "job_output": "f_job",
        }

        for idx in (1, 2):
            cfg_path = Path(self.tmp.name) / f"job_cfg_{idx}.json"
            cfg_path.write_text(
                json.dumps({
                    "job_id": f"job_iso_{idx}",
                    "job_secret": f"sec_iso_{idx}",
                    "worker_base_url": self.base_url,
                    "recipe": "rec_iso",
                    "params": {"marker": f"j{idx}"},
                    "drive_input": None,
                    "drive_folder_ids": folder_ids,
                    "resume_from_checkpoint": False,
                    "max_runtime_sec": 300,
                    "cache_hf_to_drive": False,
                    "recipe_repo_raw_url": "",
                }),
                encoding="utf-8",
            )
            colab_runner.run_job(
                config_path=str(cfg_path),
                recipes_dir=str(recipe_dir),
                work_root=str(work_root),
                drive_api_base=f"{self.base_url}/drive/v3",
                drive_upload_base=f"{self.base_url}/upload/drive/v3",
            )
            self.assertFalse((work_root / "colab_hub_jobs" / f"job_iso_{idx}").exists())

        # Shared cache survives across jobs while pid file is cleaned up
        self.assertTrue((work_root / "lab_cache" / "hf" / "shared_weight.bin").exists())
        self.assertFalse((work_root / "colab_runner.pid").exists())
        # Job 2 completed webhook must NOT contain artifact_j1.txt
        completed_webhooks = [w for w in self.state.webhooks if w["event"] == "completed"]
        self.assertEqual(len(completed_webhooks), 2)
        j2_names = [f["name"] for f in completed_webhooks[1]["result_files"]]
        self.assertIn("artifact_j2.txt", j2_names)
        self.assertNotIn("artifact_j1.txt", j2_names)

    def test_runner_uploads_redacted_error_log_and_compacts_called_process_error(self):
        import subprocess

        recipe_dir = Path(self.tmp.name) / "recipes_err"
        recipe_dir.mkdir()
        (recipe_dir / "fail_c_recipe.py").write_text(
            "import subprocess\n"
            "def run(ctx):\n"
            "    huge_script = 'x = 1\\n' * 600\n"
            "    raise subprocess.CalledProcessError(\n"
            "        1,\n"
            "        ['/tmp/venv/bin/python', '-c', huge_script, 'arg1'],\n"
            "        stderr='Traceback...\\nAttributeError: SuryaDecoderConfig has no pad_token_id with hf_SecretErr99999',\n"
            "    )\n",
            encoding="utf-8",
        )
        work_root = Path(self.tmp.name) / "work_err"
        (work_root / "colab_hub_logs").mkdir(parents=True)
        (work_root / "colab_hub_logs" / "job_err1.log").write_text(
            "line 1 ok\nline 2 hf_SecretErr99999\nline 3 SuryaDecoderConfig boom\n",
            encoding="utf-8",
        )
        cfg_path = Path(self.tmp.name) / "job_cfg_err1.json"
        cfg_path.write_text(
            json.dumps({
                "job_id": "job_err1",
                "job_secret": "sec_err_123456",
                "worker_base_url": self.base_url,
                "recipe": "fail_c_recipe",
                "params": {},
                "drive_input": None,
                "drive_folder_ids": {
                    "root": "f_root",
                    "inbox": "f_inbox",
                    "outputs": "f_out",
                    "cache": "f_cache",
                    "corpora": "f_corp",
                    "models": "f_mod",
                    "custom_modules": "f_cmod",
                    "job_output": "f_job",
                },
                "resume_from_checkpoint": False,
                "max_runtime_sec": 300,
                "cache_hf_to_drive": False,
                "recipe_repo_raw_url": "",
            }),
            encoding="utf-8",
        )

        colab_runner.run_job(
            config_path=str(cfg_path),
            recipes_dir=str(recipe_dir),
            work_root=str(work_root),
            drive_api_base=f"{self.base_url}/drive/v3",
            drive_upload_base=f"{self.base_url}/upload/drive/v3",
        )

        failed_wh = next(w for w in self.state.webhooks if w["event"] == "failed")
        self.assertIn("pad_token_id", failed_wh["error"])
        self.assertNotIn("x = 1\nx = 1\nx = 1", failed_wh["error"])
        self.assertNotIn("hf_SecretErr99999", failed_wh["error"])

        err_logs = [f for f in self.state.uploaded_files if f["name"] == "ERROR_LOG.txt"]
        self.assertEqual(len(err_logs), 1)
        body = err_logs[0]["bytes"].decode("utf-8")
        self.assertIn("SuryaDecoderConfig boom", body)
        self.assertIn("=== TRACEBACK ===", body)
        self.assertNotIn("hf_SecretErr99999", body)

    def test_user_script_nonzero_exit_marks_failed_without_auto_resume(self):
        recipe_dir = Path(self.tmp.name) / "recipes_user_err"
        recipe_dir.mkdir()
        (recipe_dir / "custom_script.py").write_text(
            "def run(ctx):\n"
            "    raise RuntimeError('custom_script exit 1:\\nValueError: bad user input')\n",
            encoding="utf-8",
        )
        work_root = Path(self.tmp.name) / "work_user_err"
        cfg_path = Path(self.tmp.name) / "cfg_user_err.json"
        cfg_path.write_text(
            json.dumps({
                "job_id": "job_user_exit1",
                "job_secret": "sec_123",
                "worker_base_url": self.base_url,
                "recipe": "custom_script",
                "params": {"custom_code": "raise ValueError('bad user input')"},
                "drive_input": None,
                "drive_folder_ids": {
                    "root": "f_root",
                    "inbox": "f_inbox",
                    "outputs": "f_out",
                    "cache": "f_cache",
                    "corpora": "f_corp",
                    "models": "f_mod",
                    "custom_modules": "f_cmod",
                    "job_output": "f_job",
                },
                "resume_from_checkpoint": False,
                "max_runtime_sec": 300,
                "cache_hf_to_drive": False,
                "recipe_repo_raw_url": "",
            }),
            encoding="utf-8",
        )

        colab_runner.run_job(
            config_path=str(cfg_path),
            recipes_dir=str(recipe_dir),
            work_root=str(work_root),
            drive_api_base=f"{self.base_url}/drive/v3",
            drive_upload_base=f"{self.base_url}/upload/drive/v3",
        )

        failed_wh = next(w for w in self.state.webhooks if w["event"] == "failed")
        self.assertEqual(failed_wh.get("failure_kind"), "user_script_error")
        self.assertEqual(failed_wh.get("exit_code"), 1)
        self.assertIs(failed_wh.get("retryable"), False)
        self.assertIs(failed_wh.get("auto_resume"), False)

    def test_runner_syncs_work_job_output_alias_and_cleans_up(self):
        recipe_dir = Path(self.tmp.name) / "recipes_alias"
        recipe_dir.mkdir()
        work_root = Path(self.tmp.name) / "work_alias"
        # Recipe writes to <work_root>/job_output directly (simulating /tmp/job_output)
        (recipe_dir / "alias_writer.py").write_text(
            "from pathlib import Path\n"
            "def run(ctx):\n"
            f"    out = Path({str(work_root / 'job_output')!r})\n"
            "    out.mkdir(parents=True, exist_ok=True)\n"
            "    (out / 'ms_a.md').write_text('# A', encoding='utf-8')\n"
            "    (out / 'manifest.json').write_text('{\"ok\": true}', encoding='utf-8')\n",
            encoding="utf-8",
        )
        cfg_path = Path(self.tmp.name) / "cfg_alias.json"
        cfg_path.write_text(
            json.dumps({
                "job_id": "job_knxfs69p",
                "job_secret": "sec_123",
                "worker_base_url": self.base_url,
                "recipe": "alias_writer",
                "params": {},
                "drive_input": None,
                "drive_folder_ids": {
                    "root": "f_root",
                    "inbox": "f_inbox",
                    "outputs": "f_out",
                    "cache": "f_cache",
                    "corpora": "f_corp",
                    "models": "f_mod",
                    "custom_modules": "f_cmod",
                    "job_output": "f_job",
                },
                "resume_from_checkpoint": False,
                "max_runtime_sec": 300,
                "cache_hf_to_drive": False,
                "recipe_repo_raw_url": "",
            }),
            encoding="utf-8",
        )

        colab_runner.run_job(
            config_path=str(cfg_path),
            recipes_dir=str(recipe_dir),
            work_root=str(work_root),
            drive_api_base=f"{self.base_url}/drive/v3",
            drive_upload_base=f"{self.base_url}/upload/drive/v3",
        )

        uploaded_names = {f["name"] for f in self.state.uploaded_files}
        self.assertIn("ms_a.md", uploaded_names)
        self.assertIn("manifest.json", uploaded_names)
        self.assertIn("SUMMARY_FOR_GEMINI.md", uploaded_names)
        summary_bytes = next(f["bytes"] for f in self.state.uploaded_files if f["name"] == "SUMMARY_FOR_GEMINI.md")
        summary_text = summary_bytes.decode("utf-8")
        self.assertIn("ms_a.md", summary_text)
        self.assertIn("manifest.json", summary_text)
        self.assertNotIn("- (none)", summary_text)
        self.assertFalse((work_root / "job_output").exists())
        self.assertFalse((work_root / "job_input").exists())

    def test_reused_vm_isolates_per_job_config_cwd_and_sweeps_stale_job_dirs(self):
        recipe_dir = Path(self.tmp.name) / "recipes_iso"
        recipe_dir.mkdir()
        work_root = Path(self.tmp.name) / "work_iso"
        stale_dir = work_root / "colab_hub_jobs" / "job_prev_aborted" / "output"
        stale_dir.mkdir(parents=True, exist_ok=True)
        (stale_dir / "stale_leak.txt").write_text("LEAK_FROM_JOB_1", encoding="utf-8")

        # Recipe writes a relative file in cwd and a marker in ctx.output_dir
        (recipe_dir / "iso_probe.py").write_text(
            "import os\n"
            "from pathlib import Path\n"
            "def run(ctx):\n"
            "    Path('relative_scratch.txt').write_text(ctx.job_id, encoding='utf-8')\n"
            "    (ctx.output_dir / 'result.txt').write_text(f'ok:{ctx.job_id}:{Path.cwd().name}', encoding='utf-8')\n",
            encoding="utf-8",
        )

        def run_one(jid: str):
            cfg_path = work_root / f"job_config_{jid}.json"
            work_root.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(
                json.dumps({
                    "job_id": jid,
                    "job_secret": f"sec_{jid}",
                    "worker_base_url": self.base_url,
                    "recipe": "iso_probe",
                    "params": {},
                    "drive_input": None,
                    "drive_folder_ids": {
                        "root": "f_root",
                        "inbox": "f_inbox",
                        "outputs": "f_out",
                        "cache": "f_cache",
                        "corpora": "f_corp",
                        "models": "f_mod",
                        "custom_modules": "f_cmod",
                        "job_output": "f_job",
                    },
                    "resume_from_checkpoint": False,
                    "max_runtime_sec": 300,
                    "cache_hf_to_drive": False,
                    "recipe_repo_raw_url": "",
                }),
                encoding="utf-8",
            )
            prev_env = os.environ.get("COLAB_HUB_JOB_CONFIG")
            os.environ["COLAB_HUB_JOB_CONFIG"] = str(cfg_path)
            try:
                colab_runner.run_job(
                    recipes_dir=str(recipe_dir),
                    work_root=str(work_root),
                    drive_api_base=f"{self.base_url}/drive/v3",
                    drive_upload_base=f"{self.base_url}/upload/drive/v3",
                )
            finally:
                if prev_env is None:
                    os.environ.pop("COLAB_HUB_JOB_CONFIG", None)
                else:
                    os.environ["COLAB_HUB_JOB_CONFIG"] = prev_env
            return cfg_path

        cfg1 = run_one("job_cpu_run_1")
        self.assertFalse(cfg1.exists())
        # Stale sibling directory from aborted prior job was swept immediately
        self.assertFalse((work_root / "colab_hub_jobs" / "job_prev_aborted").exists())
        self.assertFalse((work_root / "colab_runner.pid").exists())
        self.assertFalse((work_root / "colab_runner.job_id").exists())

        self.state.uploaded_files.clear()
        cfg2 = run_one("job_cpu_run_2")
        self.assertFalse(cfg2.exists())
        uploaded_map = {f["name"]: f["bytes"].decode("utf-8") for f in self.state.uploaded_files}
        self.assertIn("result.txt", uploaded_map)
        self.assertEqual(uploaded_map["result.txt"], "ok:job_cpu_run_2:job_cpu_run_2")
        self.assertNotIn("stale_leak.txt", uploaded_map)
        self.assertFalse((work_root / "colab_hub_jobs" / "job_cpu_run_2").exists())


if __name__ == "__main__":
    unittest.main()
