"""Comprehensive end-to-end logic stress tests covering Batch A (A1-A5) and Batch B (B1-B2)."""

from __future__ import annotations

import json
import os
import py_compile
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "runner" / "workers"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import audio_lecture_pipeline  # noqa: E402
import colab_runner  # noqa: E402
import drive_io  # noqa: E402
import ocr_pdf_to_drive  # noqa: E402
import uv_env  # noqa: E402
import video_audio_worker  # noqa: E402
import video_multimodal_intel as vmi  # noqa: E402
import video_omni_worker  # noqa: E402
import video_vision_worker  # noqa: E402

from test_colab_runner import MockBackendState, start_mock_server  # noqa: E402
from test_video_multimodal_intel import make_ctx  # noqa: E402


class TestBatchABLogicStress(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_stress_all_python_modules_compile_cleanly(self) -> None:
        py_files = (
            sorted((REPO_ROOT / "runner").rglob("*.py"))
            + sorted((REPO_ROOT / "recipes").rglob("*.py"))
        )
        self.assertGreaterEqual(len(py_files), 20)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    def test_stress_a1_partial_resume_corrupt_visual_events_and_anki_restore(self) -> None:
        # Scenario 1: Fresh VM with 10 keyframes, 7 done on Drive, 3 pending -> runs ONLY pending 3
        ctx, saved_cp, _ = make_ctx(
            self.tmp_path / "partial",
            params={
                "language": "ar",
                "visual_mode": "hybrid",
                "sampling_strategy": "smart_hybrid",
                "max_keyframes": 10,
                "export_anki": True,
            },
            checkpoint={
                "phase_audio_done": True,
                "phase_sampling_done": True,
                "phase_visual_done": False,
                "completed_keyframes": [f"kf_{i:04d}.jpg" for i in range(1, 8)],
            },
            cache_hf=False,
        )
        (ctx.input_dir / "lecture.mp4").write_bytes(b"mp4")

        all_kfs = [
            {
                "index": i,
                "timestamp_sec": float(i * 10),
                "source": "scene",
                "priority": 2,
                "filename": f"kf_{i:04d}.jpg",
                "rel_path": f"keyframes/kf_{i:04d}.jpg",
                "suggested_route": "slides_ocr" if i % 2 == 0 else "scene_vlm",
            }
            for i in range(1, 11)
        ]
        partial_evs = [
            {
                "index": kf["index"],
                "timestamp_sec": kf["timestamp_sec"],
                "source": kf["source"],
                "filename": kf["filename"],
                "rel_path": kf["rel_path"],
                "backend_used": "slides_ocr",
                "scene_summary": "",
                "visible_text": f"Slide {kf['index']}",
                "visual_elements": ["slide_text"],
            }
            for kf in all_kfs[:7]
        ]

        remote_store = {
            "segments.json": json.dumps([{"start": 0.0, "end": 120.0, "text": "درس النحو"}]).encode("utf-8"),
            "transcript.md": "[0.0s] درس النحو\n".encode("utf-8"),
            "transcript.srt": "1\n00:00:00,000 --> 00:02:00,000\nدرس النحو\n".encode("utf-8"),
            "lecture_deck.apkg": b"PK\x03\x04fake-apkg",
            "keyframes_index.json": json.dumps(all_kfs).encode("utf-8"),
            "visual_events.json": json.dumps(partial_evs).encode("utf-8"),
        }

        def fake_list(parent_id, name_equals=None, page_size=50):
            if parent_id == "jo" and name_equals in remote_store:
                return [{"id": f"id_{name_equals}", "name": name_equals}]
            return []

        def fake_dl(fid, dst):
            name = fid.replace("id_", "", 1)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(remote_store[name])
            return dst

        def fake_upload(local_path, parent_id, name=None, mime_type="application/octet-stream"):
            remote_store[name or local_path.name] = local_path.read_bytes()
            return {"id": f"id_{name or local_path.name}"}

        ctx.drive_io.list_files = fake_list
        ctx.drive_io.download_file = fake_dl
        ctx.drive_io.upload_file_resumable = fake_upload
        ctx.drive_io.delete_file = lambda fid: None

        seen_vis_cfg = {}

        def fake_subproc(cmd, report_progress, progress_pct, label, env=None, heartbeat_sec=40.0, on_event=None):
            # Must execute extracted worker script file, not -c <string>
            self.assertIn("video_vision_worker.py", str(cmd[1]))
            cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            seen_vis_cfg.update(cfg)
            evs = json.loads(Path(cfg["events_path"]).read_text(encoding="utf-8"))
            done_names = {e["filename"] for e in evs}
            for kf in cfg["keyframes"]:
                if kf["filename"] not in done_names:
                    evs.append(
                        {
                            "index": kf["index"],
                            "timestamp_sec": kf["timestamp_sec"],
                            "source": kf["source"],
                            "filename": kf["filename"],
                            "rel_path": kf["rel_path"],
                            "backend_used": "scene_vlm",
                            "scene_summary": f"Scene {kf['index']}",
                            "visible_text": "",
                            "visual_elements": [],
                        }
                    )
            Path(cfg["events_path"]).write_text(json.dumps(evs, ensure_ascii=False), encoding="utf-8")
            return []

        def fake_extract(vp, ts, dst):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"\xff\xd8\xff\xd9")
            return True

        with (
            mock.patch.object(vmi, "ensure_recipe_venv", return_value=Path("/fake/venv_vision/bin/python")) as m_venv,
            mock.patch.object(vmi, "run_subprocess_with_heartbeat", side_effect=fake_subproc),
            mock.patch.object(vmi, "extract_single_frame", side_effect=fake_extract),
            mock.patch.object(vmi, "generate_preview_chart", return_value=None),
        ):
            vmi.run(ctx)

        # Only venv_vision should be built (never venv_audio!)
        self.assertEqual(m_venv.call_count, 1)
        self.assertEqual(m_venv.call_args.args[0], "venv_vision")
        self.assertEqual(len(seen_vis_cfg["completed_filenames"]), 7)
        self.assertTrue((ctx.output_dir / "lecture_deck.apkg").exists())
        final_evs = json.loads((ctx.output_dir / "visual_events.json").read_text(encoding="utf-8"))
        self.assertEqual(len(final_evs), 10)
        self.assertTrue(saved_cp["phase_align_done"])

        # Scenario 2: Corrupt visual_events.json on Drive must NOT crash, safely treats as empty
        corrupt_path = self.tmp_path / "corrupt.json"
        corrupt_path.write_text("{corrupt json", encoding="utf-8")
        self.assertEqual(vmi._load_existing_visual_events_map(corrupt_path), {})

    def test_stress_a2_a3_wav_decode_surya_adapter_execution_and_cuda_error_matrix(self) -> None:
        # 1. Exhaustive CUDA error classification matrix
        should_fallback = [
            RuntimeError("Library libcublas.so.12 is not found or cannot be loaded"),
            OSError("libcudnn_ops.so.9: cannot open shared object file: No such file or directory"),
            RuntimeError("CUBLAS_STATUS_NOT_INITIALIZED"),
            RuntimeError("cuDNN error: CUDNN_STATUS_NOT_INITIALIZED"),
            RuntimeError("dlopen failed: cannot open shared object file"),
        ]
        must_raise = [
            RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB"),
            RuntimeError("torch.OutOfMemoryError: CUDA OOM"),
            RuntimeError("CUDA error: device-side assert triggered"),
            RuntimeError("CUDA error: an illegal memory access was encountered"),
            RuntimeError("libcublas failed due to out of memory"),
            ValueError("Invalid audio language code"),
            RuntimeError("CUDA driver version is insufficient for CUDA runtime version"),
        ]
        for err in should_fallback:
            self.assertTrue(uv_env.is_cuda_shared_lib_error(err), f"Expected fallback for: {err}")
        for err in must_raise:
            self.assertFalse(uv_env.is_cuda_shared_lib_error(err), f"Expected fail-fast for: {err}")

        # 2. Real WAV 16kHz mono decoding via video_audio_worker (and non-16k fallback)
        wav_16k = self.tmp_path / "sample_16k.wav"
        with wave.open(str(wav_16k), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00\xff\x7f\x00\x80" * 100)

        try:
            import numpy as np

            arr = video_audio_worker.load_wav_16k_float32(str(wav_16k))
            self.assertIsInstance(arr, np.ndarray)
            self.assertEqual(arr.dtype, np.float32)
            self.assertEqual(len(arr), 300)
            self.assertLessEqual(float(arr.max()), 1.0)
            self.assertGreaterEqual(float(arr.min()), -1.0)
        except ImportError:
            pass

        wav_stereo = self.tmp_path / "sample_44k.wav"
        with wave.open(str(wav_stereo), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(44100)
            wf.writeframes(b"\x00\x00\x00\x00" * 20)
        self.assertEqual(video_audio_worker.load_wav_16k_float32(str(wav_stereo)), str(wav_stereo))

        # 3. Execute ocr_pdf_to_drive._SURYA_OCR_WORKER_SCRIPT in real subprocess against fake Surya 0.17 (FoundationPredictor)
        fake_site = self.tmp_path / "fake_surya_pkg"
        (fake_site / "surya").mkdir(parents=True)
        (fake_site / "surya" / "__init__.py").write_text("", encoding="utf-8")
        (fake_site / "surya" / "foundation.py").write_text(
            "class FoundationPredictor:\n    pass\n", encoding="utf-8"
        )
        (fake_site / "surya" / "detection.py").write_text(
            "class DetectionPredictor:\n    pass\n", encoding="utf-8"
        )
        (fake_site / "surya" / "recognition.py").write_text(
            "from types import SimpleNamespace\n"
            "class RecognitionPredictor:\n"
            "    def __init__(self, foundation_predictor):\n"
            "        assert foundation_predictor is not None\n"
            "    def __call__(self, images, det_predictor=None):\n"
            "        assert det_predictor is not None\n"
            "        return [SimpleNamespace(text_lines=[SimpleNamespace(text='بسم الله الرحمن الرحيم')]) for _ in images]\n",
            encoding="utf-8",
        )
        # Also provide minimal PIL fallback if Pillow is absent, or use real Pillow
        img_file = self.tmp_path / "page1.png"
        try:
            from PIL import Image

            Image.new("RGB", (32, 32), color=(255, 255, 255)).save(img_file)
            out_md = self.tmp_path / "page1.md"
            out_json = self.tmp_path / "page1.surya.json"
            env = dict(os.environ)
            env["PYTHONPATH"] = f"{fake_site}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
            res = subprocess.run(
                [sys.executable, "-c", ocr_pdf_to_drive._SURYA_OCR_WORKER_SCRIPT, str(img_file), "ar,en", str(out_md), str(out_json)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertIn("بسم الله الرحمن الرحيم", out_md.read_text(encoding="utf-8"))
            parsed_j = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed_j[0]["page"], 1)
        except ImportError:
            pass

    def test_stress_a4_hardlink_inode_dedup_override_and_heartbeat_revocation(self) -> None:
        # 1. Hardlinks inside staged directory must NOT double-count size
        d = self.tmp_path / "hardlink_cache"
        (d / "blobs").mkdir(parents=True)
        (d / "snapshots" / "rev1").mkdir(parents=True)
        blob = d / "blobs" / "model.safetensors"
        blob.write_bytes(b"A" * 1000)
        for i in range(4):
            try:
                os.link(blob, d / "snapshots" / "rev1" / f"link_{i}.safetensors")
            except OSError:
                pass
        unique_sz = vmi._dir_unique_size_bytes(d)
        self.assertEqual(unique_sz, 1000)

        # 2. Override allow_large=True uploads even when > max_auto_bytes
        ctx, _, _ = make_ctx(self.tmp_path / "override_case", cache_hf=True)
        cs = {"vision_qwen25_omni_7b": "miss"}
        ok = vmi._upload_cache_bundle_safe(
            ctx,
            bundle_name="vision_qwen25_omni_7b",
            src_dir=d,
            progress_pct=85,
            cache_status=cs,
            allow_large=True,
            max_auto_bytes=500,
        )
        self.assertTrue(ok)
        self.assertEqual(len(ctx.drive_io.uploaded_caches), 1)

        # 3. JobRevokedError inside on_heartbeat aborts upload_cache_bundle_atomic immediately
        state = MockBackendState()
        server, base_url = start_mock_server(state)
        try:
            dio = drive_io.DriveIO(
                worker_base_url=base_url,
                job_id="job_rev_cache",
                job_secret="sec_rev",
                drive_folder_ids={"cache": "f_cache"},
                drive_api_base=f"{base_url}/drive/v3",
                drive_upload_base=f"{base_url}/upload/drive/v3",
            )
            orig_compress = dio._compress_dir

            def slow_compress(src_dir, arch_path, proc_ref=None):
                time.sleep(0.20)
                orig_compress(src_dir, arch_path, proc_ref=proc_ref)

            dio._compress_dir = slow_compress  # type: ignore[method-assign]
            beats = {"n": 0}

            def revoking_hb(_msg: str) -> None:
                beats["n"] += 1
                if beats["n"] >= 1:
                    raise drive_io.JobRevokedError("401 cancelled mid cache upload")

            with self.assertRaises(drive_io.JobRevokedError):
                dio.upload_cache_bundle_atomic(
                    "cancelled_bundle",
                    d,
                    on_heartbeat=revoking_hb,
                    heartbeat_interval_sec=0.05,
                )
            self.assertEqual(state.drive_files, {})
        finally:
            server.shutdown()
            server.server_close()

    def test_stress_a5_500_rapid_deictics_cooldown_and_prompt_matrix(self) -> None:
        # 500 rapid segments every 1.0s
        segs = [
            {"start": float(i), "end": float(i + 0.9), "text": "انظر إلى الشكل" if i % 2 == 0 else "Look at this chart"}
            for i in range(500)
        ]
        triggers = vmi.extract_deictic_triggers(segs, offset_sec=1.5, cooldown_sec=6.0)
        self.assertGreater(len(triggers), 50)
        self.assertLessEqual(len(triggers), 85)
        for a, b in zip(triggers, triggers[1:]):
            self.assertGreaterEqual(b["timestamp_sec"] - a["timestamp_sec"], 6.0)

        # Disabled cooldown emits all 500
        all_triggers = vmi.extract_deictic_triggers(segs, offset_sec=1.5, cooldown_sec=0.0)
        self.assertEqual(len(all_triggers), 500)

        # Full prompt language matrix
        for lang in ("en", "id", "ar", "auto", "fr"):
            for omni in (False, True):
                p = vmi.build_visual_prompt(lang, analysis_focus="nahwu table", omni=omni)
                self.assertIn("verbatim", p.lower())
                self.assertIn("nahwu table", p)
                if omni:
                    self.assertIn("audio_cues", p)
                else:
                    self.assertNotIn("audio_cues", p)

    def test_stress_b1_colab_runner_redacts_all_secrets_in_progress_and_traceback_webhooks(self) -> None:
        state = MockBackendState()
        server, base_url = start_mock_server(state)
        try:
            recipe_dir = self.tmp_path / "recipes_b1"
            recipe_dir.mkdir()
            (recipe_dir / "leaky_recipe.py").write_text(
                "def run(ctx):\n"
                "    ctx.report_progress(30, 'Using hf_SecretToken99999999999 and ya29.a0AfH6SMFakeOAuth999 and Authorization: Bearer bearer_xyz_999')\n"
                "    raise RuntimeError('Crash with sec_job_super_secret and hf_SecretToken99999999999 and X-Job-Secret: sec_job_super_secret and ghp_GitHubLeakToken123456')\n",
                encoding="utf-8",
            )
            cfg_path = self.tmp_path / "job_cfg_b1.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "job_id": "job_redact_1",
                        "job_secret": "sec_job_super_secret",
                        "worker_base_url": base_url,
                        "recipe": "leaky_recipe",
                        "params": {},
                        "drive_input": None,
                        "drive_folder_ids": {
                            "root": "r",
                            "inbox": "i",
                            "outputs": "o",
                            "cache": "c",
                            "corpora": "co",
                            "models": "m",
                            "custom_modules": "cm",
                            "job_output": "jo",
                        },
                        "resume_from_checkpoint": False,
                        "max_runtime_sec": 300,
                        "cache_hf_to_drive": False,
                        "recipe_repo_raw_url": "",
                    }
                ),
                encoding="utf-8",
            )

            colab_runner.run_job(
                config_path=str(cfg_path),
                recipes_dir=str(recipe_dir),
                work_root=str(self.tmp_path / "work_b1"),
                drive_api_base=f"{base_url}/drive/v3",
                drive_upload_base=f"{base_url}/upload/drive/v3",
            )

            all_webhook_text = json.dumps(state.webhooks, ensure_ascii=False)
            for forbidden in (
                "sec_job_super_secret",
                "hf_SecretToken99999999999",
                "ya29.a0AfH6SMFakeOAuth999",
                "bearer_xyz_999",
                "ghp_GitHubLeakToken123456",
                "at_mock_drive",
            ):
                self.assertNotIn(forbidden, all_webhook_text, f"Secret leaked to webhook: {forbidden}")
            self.assertIn("[REDACTED", all_webhook_text)
            self.assertEqual(state.webhooks[-1]["event"], "failed")

            # Also verify JSON-escaped newline doesn't swallow adjacent X-Job-Secret header
            escaped_log = r'{"log":"Authorization: Bearer secret_b1\nX-Job-Secret: secret_js_2\n"}'
            redacted = colab_runner.redact_secrets(escaped_log)
            self.assertNotIn("secret_b1", redacted)
            self.assertNotIn("secret_js_2", redacted)
        finally:
            server.shutdown()
            server.server_close()

    def test_stress_b2_extracted_workers_parse_json_and_handle_checkpoint_hit_subprocess(self) -> None:
        # 1. JSON response parser edge cases
        raw_fenced = '```json\n{"scene_summary": "Chart", "visible_text": "جدول النحو", "visual_elements": ["table"]}\n```'
        v = video_vision_worker.parse_vlm_json_response(raw_fenced)
        self.assertEqual(v["scene_summary"], "Chart")
        self.assertEqual(v["visible_text"], "جدول النحو")
        self.assertEqual(v["visual_elements"], ["table"])

        raw_broken = "Not JSON at all {broken"
        o = video_omni_worker.parse_omni_json_response(raw_broken)
        self.assertEqual(o["scene_summary"], raw_broken)
        self.assertEqual(o["audio_cues"], "")

        # 2. Real subprocess execution of both extracted workers on checkpoint-hit (0 GPU required)
        out_dir = self.tmp_path / "worker_cp_hit"
        out_dir.mkdir()
        events_path = out_dir / "visual_events.json"
        events_path.write_text(
            json.dumps([{"filename": "kf_0001.jpg", "timestamp_sec": 1.0, "scene_summary": "ok"}]),
            encoding="utf-8",
        )
        cfg_file = out_dir / "cfg.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "mode": "hybrid",
                    "keyframes": [{"index": 1, "filename": "kf_0001.jpg", "rel_path": "keyframes/kf_0001.jpg", "timestamp_sec": 1.0}],
                    "output_dir": str(out_dir),
                    "events_path": str(events_path),
                    "completed_filenames": ["kf_0001.jpg"],
                    "language": "en",
                }
            ),
            encoding="utf-8",
        )

        for worker_name in ("video_vision_worker.py", "video_omni_worker.py"):
            worker_path = REPO_ROOT / "runner" / "workers" / worker_name
            proc = subprocess.run(
                [sys.executable, str(worker_path), str(cfg_file)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{worker_name} failed: {proc.stderr}")
            self.assertIn("@@COLAB_HUB_EVENT", proc.stdout)
            self.assertIn("checkpoint hit", proc.stdout)


if __name__ == "__main__":
    unittest.main()
