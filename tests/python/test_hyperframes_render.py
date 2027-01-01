"""Unit tests for HyperFrames long-form video pipeline (node_env, DriveIO helpers, FireRedTTS3 worker, hyperframes_render, bootstrap_hub)."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "runner", REPO_ROOT / "runner" / "workers", REPO_ROOT / "recipes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bootstrap_hub  # noqa: E402
import drive_io  # noqa: E402
import fireredtts3_worker  # noqa: E402
import hyperframes_render  # noqa: E402
import node_env  # noqa: E402


class _DummyDriveIO:
    def __init__(self) -> None:
        self.drive_folder_ids: Dict[str, str] = {
            "root": "fld_root",
            "inbox": "fld_inbox",
            "outputs": "fld_outputs",
            "cache": "fld_cache",
            "corpora": "fld_corpora",
            "models": "fld_models",
            "custom_modules": "fld_cmod",
            "job_output": "fld_job_out",
        }
        self.created_folders: List[tuple[str, str]] = []
        self.uploaded_files: List[tuple[str, str]] = []
        self.synced_bundles: List[str] = []
        self.uploaded_bundles: List[str] = []

    def ensure_subfolder(self, parent_id: str, name: str) -> str:
        self.created_folders.append((parent_id, name))
        return f"fld_{parent_id}_{name}"

    def ensure_assets_tree(self) -> Dict[str, str]:
        return drive_io.DriveIO.ensure_assets_tree(self)  # type: ignore[arg-type]

    def ensure_video_project_dirs(self, project_id: str) -> Dict[str, str]:
        return drive_io.DriveIO.ensure_video_project_dirs(self, project_id)  # type: ignore[arg-type]

    def sync_cache_bundle(self, bundle_name: str, dst_dir: Path) -> bool:
        self.synced_bundles.append(bundle_name)
        return False

    def upload_cache_bundle_atomic(self, bundle_name: str, src_dir: Path, **kwargs: Any) -> str:
        self.uploaded_bundles.append(bundle_name)
        return f"drv_bundle_{bundle_name}"

    def upload_file_resumable(self, local_path: Path, parent_id: str, name: str, **kwargs: Any) -> Dict[str, str]:
        self.uploaded_files.append((parent_id, name))
        return {"id": f"drv_{name}"}

    def upload_dir_to_folder(self, local_dir: Path, parent_id: str, **kwargs: Any) -> List[Dict[str, Any]]:
        return [{"name": p.name, "drive_id": f"drv_{p.name}"} for p in local_dir.glob("*") if p.is_file()]

    def download_file(self, file_id: str, dst: Path) -> Path:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        return dst


class _DummyCtx:
    def __init__(self, tmp: Path, params: Dict[str, Any], checkpoint: Dict[str, Any] | None = None) -> None:
        self.job_id = "job_hf_test"
        self.recipe = "hyperframes_render"
        self.params = params
        self.input_dir = tmp / "input"
        self.output_dir = tmp / "output"
        self.cache_dir = tmp / "cache"
        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.drive_io = _DummyDriveIO()
        self.tokens: Dict[str, str] = {}
        self.checkpoint: Dict[str, Any] = dict(checkpoint or {})
        self.cache_hf_to_drive = True
        self.saved_checkpoints: List[Dict[str, Any]] = []
        self.progress_events: List[tuple[Any, str]] = []

    def save_checkpoint(self, data: Dict[str, Any]) -> None:
        self.saved_checkpoints.append(data)

    def report_progress(self, pct: Any, msg: str, level: str = "info") -> None:
        self.progress_events.append((pct, msg))


class TestNodeEnvAndDriveIO(unittest.TestCase):
    def test_node_env_local_hit_and_env_vars(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env_dir = Path(td) / "hf_env"
            nb = node_env._node_bin_path(env_dir)
            hb = node_env._hyperframes_bin_path(env_dir)
            nb.parent.mkdir(parents=True, exist_ok=True)
            hb.parent.mkdir(parents=True, exist_ok=True)
            nb.write_text("node", encoding="utf-8")
            hb.write_text("hf", encoding="utf-8")

            with mock.patch.object(node_env, "ensure_linux_chromium_libs", return_value=True):
                res = node_env.ensure_hyperframes_env(drive_io=_DummyDriveIO(), env_dir=env_dir)
            self.assertEqual(res["cache_status"], "local_hit")
            self.assertIn(str(env_dir / "cache"), res["env"]["XDG_CACHE_HOME"])
            self.assertIn(str(env_dir / "config"), res["env"]["HYPERFRAMES_CONFIG_DIR"])

    def test_drive_io_assets_and_video_project_dirs(self) -> None:
        dio = _DummyDriveIO()
        assets = dio.ensure_assets_tree()
        for key in ("assets", "templates", "voices", "models", "audio", "fonts", "references"):
            self.assertIn(key, assets)

        vp = dio.ensure_video_project_dirs("video_sejarah_01")
        for key in ("video_projects", "project", "bundle", "custom_scenes", "audio", "snapshots", "segments", "renders"):
            self.assertIn(key, vp)

        with self.assertRaises(ValueError):
            dio.ensure_video_project_dirs("../evil_path")


class TestFireRedTTS3WorkerLogic(unittest.TestCase):
    def test_t4_turing_auto_selects_sdpa_fp16_and_l4_selects_bf16_flash(self) -> None:
        t4_prof = fireredtts3_worker.resolve_device_profile(
            requested_dtype="auto",
            requested_attention="auto",
            compute_capability=(7, 5),
            flash_attn_available=True,
        )
        self.assertEqual(t4_prof["attention"], "sdpa")
        self.assertEqual(t4_prof["dtype"], "float16")
        self.assertTrue(t4_prof["needs_turing_patch"])

        l4_prof = fireredtts3_worker.resolve_device_profile(
            requested_dtype="auto",
            requested_attention="auto",
            compute_capability=(8, 9),
            flash_attn_available=True,
        )
        self.assertEqual(l4_prof["attention"], "flash_attention_2")
        self.assertEqual(l4_prof["dtype"], "bfloat16")
        self.assertFalse(l4_prof["needs_turing_patch"])

    def test_variant_rules_respect_explicit_instruct_and_auto_select_base_for_id_ar(self) -> None:
        # Auto-select (empty variant) selects 'base' for id/ar and requires reference audio
        variant_auto_id, lang_id = fireredtts3_worker.resolve_variant_and_language("", "id", True)
        self.assertEqual(variant_auto_id, "base")
        self.assertEqual(lang_id, "Indonesian")

        with self.assertRaises(ValueError):
            fireredtts3_worker.resolve_variant_and_language("", "ar", False)

        with self.assertRaises(ValueError):
            fireredtts3_worker.resolve_variant_and_language("base", "id", False)

        # Explicit variant='instruct' must be respected even for id/ar without reference audio
        variant_explicit_id, lang_explicit_id = fireredtts3_worker.resolve_variant_and_language(
            "instruct", "id", False
        )
        self.assertEqual(variant_explicit_id, "instruct")
        self.assertEqual(lang_explicit_id, "Indonesian")

        variant_en, lang_en = fireredtts3_worker.resolve_variant_and_language("instruct", "en", False)
        self.assertEqual(variant_en, "instruct")
        self.assertEqual(lang_en, "English")

    def test_resolve_model_dir_supports_pretrained_and_legacy_hf_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Legacy HF_HOME snapshot cache
            snap = root / "hub" / "models--FireRedTeam--FireRedTTS3" / "snapshots" / "abc123"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(fireredtts3_worker.resolve_model_dir(root), snap)

            # Direct pretrained_models/ takes precedence when present
            pretrained = root / "pretrained_models"
            pretrained.mkdir(parents=True)
            (pretrained / "config.json").write_text("{}", encoding="utf-8")
            self.assertEqual(fireredtts3_worker.resolve_model_dir(root), pretrained)


class TestBootstrapHubHyperFramesSpecs(unittest.TestCase):
    def test_warm_cache_specs_include_hyperframes_and_fireredtts3(self) -> None:
        self.assertIn("hyperframes_env", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertEqual(bootstrap_hub.WARM_CACHE_SPECS["hyperframes_env"]["kind"], "node_env")
        self.assertIn("tts_fireredtts3", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertEqual(bootstrap_hub.WARM_CACHE_SPECS["tts_fireredtts3"]["kind"], "fireredtts3")
        self.assertIn("ace_step", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertEqual(bootstrap_hub.WARM_CACHE_SPECS["ace_step"]["repo_id"], "ACE-Music/Ace-Step1.5")


class TestHyperFramesRenderRecipe(unittest.TestCase):
    def test_strict_output_verification_rejects_empty_summary_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            (out_dir / "SUMMARY_FOR_GEMINI.md").write_text("# Empty\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                hyperframes_render._verify_strict_outputs("audio_only", "demo", out_dir)
            with self.assertRaises(RuntimeError):
                hyperframes_render._verify_strict_outputs("snapshot_qa", "demo", out_dir)
            with self.assertRaises(RuntimeError):
                hyperframes_render._verify_strict_outputs("render_mp4", "demo", out_dir)

    def test_snapshot_qa_produces_compressed_preview_under_256kb(self) -> None:
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx = _DummyCtx(
                tmp,
                {
                    "project_id": "qa_demo_01",
                    "project_source": "template_manifest",
                    "mode": "snapshot_qa",
                    "template_id": "roblox_3d",
                    "run_check_gate": True,
                    "snapshot_times": [1.0, 5.0],
                },
            )
            fake_env = {
                "env_dir": tmp / "hf_env",
                "node_bin": tmp / "node",
                "hyperframes_bin": tmp / "hf",
                "env": {},
                "cache_status": "local_hit",
            }

            def _fake_stream(cmd: List[str], cwd: Path, env: Dict[str, str], ctx: Any, progress_pct: int, label: str, **kw: Any):
                out_idx = cmd.index("--output") + 1
                snap_dir = Path(cmd[out_idx])
                snap_dir.mkdir(parents=True, exist_ok=True)
                for i in range(2):
                    Image.new("RGB", (360, 640), color=(30 + i * 40, 80, 140)).save(snap_dir / f"frame_{i:02d}.png")
                return 0, "snapshot ok"

            with (
                mock.patch.object(hyperframes_render, "ensure_hyperframes_env", return_value=fake_env),
                mock.patch.object(hyperframes_render, "_run_check_gate", return_value={"check": {"exit_code": 0}}),
                mock.patch.object(hyperframes_render, "_run_streaming_command", side_effect=_fake_stream),
                mock.patch.object(hyperframes_render, "_detect_gpu_hardware", return_value={"has_gpu": True, "gpu_name": "T4", "vram_mb": 15360, "ram_gb": 51.0}),
            ):
                res = hyperframes_render.run(ctx)

            self.assertIsNone(res)
            preview = ctx.output_dir / "preview_chart.png"
            self.assertTrue(preview.is_file())
            self.assertLessEqual(preview.stat().st_size, hyperframes_render.MAX_PREVIEW_IMAGE_BYTES)
            summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("## Direct Media Links", summary)

    def test_render_mp4_checkpoint_yield_on_soft_slice(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            proj_in = tmp / "input" / "bundle"
            proj_in.mkdir(parents=True, exist_ok=True)
            (proj_in / "index.html").write_text(
                '<div data-composition-id="main" data-start="0" data-duration="300"></div>',
                encoding="utf-8",
            )
            ctx = _DummyCtx(
                tmp,
                {
                    "project_id": "long_video_01",
                    "project_source": "drive_bundle",
                    "mode": "render_mp4",
                    "chunk_strategy": "by_seconds",
                    "segment_seconds": 120,
                    "soft_slice_minutes": 1,
                    "run_check_gate": False,
                },
            )
            fake_env = {
                "env_dir": tmp / "hf_env",
                "node_bin": tmp / "node",
                "hyperframes_bin": tmp / "hf",
                "env": {},
                "cache_status": "local_hit",
            }

            def _fake_render(cmd: List[str], cwd: Path, env: Dict[str, str], ctx: Any, progress_pct: int, label: str, **kw: Any):
                out_idx = cmd.index("--output") + 1
                Path(cmd[out_idx]).write_bytes(b"ftypmp42" + b"\x00" * 128)
                return 0, "beginframe capture enabled"

            # First call t_start=0.0, after seg_00 finishes monotonic=75.0 (> 1 min soft_slice)
            mono_values = iter([0.0, 75.0, 75.0])
            with (
                mock.patch.object(hyperframes_render, "ensure_hyperframes_env", return_value=fake_env),
                mock.patch.object(hyperframes_render, "_run_streaming_command", side_effect=_fake_render),
                mock.patch.object(hyperframes_render, "_detect_gpu_hardware", return_value={"has_gpu": True, "gpu_name": "L4", "vram_mb": 23034, "ram_gb": 53.0}),
                mock.patch.object(hyperframes_render.time, "monotonic", side_effect=lambda: next(mono_values)),
            ):
                res = hyperframes_render.run(ctx)

            self.assertIsInstance(res, dict)
            assert res is not None
            self.assertTrue(res.get("checkpoint_yield"))
            self.assertEqual(len(ctx.saved_checkpoints), 1)
            self.assertIn("seg_00.mp4", ctx.saved_checkpoints[0]["completed_segments"])
            self.assertTrue(ctx.saved_checkpoints[0]["beginframe_capture"])

    def test_estimate_timeline_does_not_double_count_root_duration_and_child_starts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            (proj / "index.html").write_text(
                """
                <div data-composition-id="root" data-start="0" data-duration="144">
                  <section data-start="0" data-duration="60"></section>
                  <section data-start="60" data-duration="60"></section>
                  <section data-start="120" data-duration="24"></section>
                </div>
                """,
                encoding="utf-8",
            )
            # Even if timings.json is slightly longer, index.html root duration wins
            (proj / "timings.json").write_text(json.dumps({"total_duration_sec": 190.0}), encoding="utf-8")

            dur, comp_ids = hyperframes_render._estimate_project_timeline(proj, {})
            self.assertEqual(dur, 144.0)
            self.assertEqual(comp_ids, ["root"])

            segs = hyperframes_render._build_render_segments(dur, comp_ids, "by_seconds", 60)
            self.assertEqual(
                [(s["start"], s["end"]) for s in segs],
                [(0.0, 60.0), (60.0, 120.0), (120.0, 144.0)],
            )

    def test_estimate_timeline_prefers_check_report_and_avoids_subframe_tail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td)
            (proj / "index.html").write_text(
                '<div data-start="0" data-duration="50"></div><div data-start="50" data-duration="40"></div>',
                encoding="utf-8",
            )
            # Without check_report: per-element max is 50 + 40 = 90 (not max(50,40) + max(0,50) = 100)
            dur, _ = hyperframes_render._estimate_project_timeline(proj, {})
            self.assertEqual(dur, 90.0)

            # With check_report frames/fps: 4320 / 30 = 144.0
            check_report = {"check": {"exit_code": 0, "output": {"frames": 4320, "fps": 30}}}
            dur_checked, _ = hyperframes_render._estimate_project_timeline(proj, {}, check_report=check_report)
            self.assertEqual(dur_checked, 144.0)

            # Sub-frame tail (<0.05s) merges into previous segment instead of emitting empty tail
            segs = hyperframes_render._build_render_segments(120.02, [], "by_seconds", 60)
            self.assertEqual([(s["start"], s["end"]) for s in segs], [(0.0, 60.0), (60.0, 120.02)])

    def test_filter_fireredtts3_requirements_skips_torch_and_flash_attn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "requirements.txt"
            dst = Path(td) / "filtered.txt"
            src.write_text(
                "# comment\ntorch>=2.4\ntorchaudio==2.4.0\nflash-attn>=2.5\ntransformers>=4.45\neinops\n",
                encoding="utf-8",
            )
            self.assertTrue(hyperframes_render._filter_fireredtts3_requirements(src, dst))
            lines = dst.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, ["transformers>=4.45", "einops"])

    def test_edge_tts_audio_stage_populates_per_act_timings_and_logs_asr_error(self) -> None:
        import wave

        def _write_pcm_wav(path: Path, seconds: float, sr: int = 24000) -> None:
            nframes = int(round(seconds * sr))
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(b"\x00\x00" * nframes)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx = _DummyCtx(tmp, {"project_id": "edge_acts_demo", "mode": "audio_only"})
            proj_dir = tmp / "project"
            proj_dir.mkdir(parents=True, exist_ok=True)
            work_root = tmp / "work"
            work_root.mkdir(parents=True, exist_ok=True)

            def _fake_subproc(cmd: List[str], **kwargs: Any):
                if cmd[0] == "ffmpeg":
                    out_file = Path(cmd[-1])
                    if out_file.suffix == ".wav":
                        _write_pcm_wav(out_file, 1.5)
                    else:
                        out_file.write_bytes(b"ftypM4A " + b"\x00" * 64)
                    return mock.Mock(returncode=0, stdout="", stderr="")
                if len(cmd) >= 3 and "edge_tts" in cmd[2]:
                    Path(cmd[5]).write_bytes(b"ID3fake")
                    return mock.Mock(returncode=0, stdout="", stderr="")
                if len(cmd) >= 3 and "faster_whisper" in cmd[2]:
                    raise hyperframes_render.subprocess.CalledProcessError(
                        1, cmd, stderr="simulated faster-whisper failure"
                    )
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(hyperframes_render, "ensure_recipe_venv", return_value=Path("python3")),
                mock.patch.object(hyperframes_render.subprocess, "run", side_effect=_fake_subproc),
                mock.patch.object(hyperframes_render, "_ffprobe_media", return_value={"duration_sec": 3.5}),
            ):
                hyperframes_render._run_audio_stage(
                    ctx=ctx,
                    project_id="edge_acts_demo",
                    project_dir=proj_dir,
                    stage_audio={},
                    scenario_manifest={
                        "acts": [
                            {"id": "beat1", "text": "Babak pertama."},
                            {"id": "beat2", "text": "Babak kedua."},
                        ]
                    },
                    tts_cfg={"engine": "edge_tts", "language": "id", "pause_between_acts_sec": 0.5},
                    bgm_cfg={"source": "none"},
                    transcribe_vo=True,
                    work_root=work_root,
                    project_drive_dirs={},
                )

            timings = json.loads((ctx.output_dir / "timings.json").read_text(encoding="utf-8"))
            self.assertEqual(timings["engine"], "tts_manifest_fallback")
            self.assertEqual(len(timings["acts"]), 2)
            self.assertEqual(timings["acts"][0]["id"], "beat1")
            self.assertEqual(timings["acts"][0]["start_sec"], 0.0)
            self.assertEqual(timings["acts"][0]["duration_sec"], 1.5)
            self.assertEqual(timings["acts"][1]["id"], "beat2")
            self.assertEqual(timings["acts"][1]["start_sec"], 2.0)
            self.assertIn("simulated faster-whisper failure", timings.get("asr_error", ""))
            self.assertTrue(any("faster-whisper gagal" in msg for _, msg in ctx.progress_events))

    def test_transcribe_vo_false_skips_faster_whisper_without_existing_timings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_dir = root / "project"
            (proj_dir / "assets").mkdir(parents=True, exist_ok=True)
            (proj_dir / "assets" / "vo.mp3").write_bytes(b"ID3fake")
            work_root = root / "work"
            work_root.mkdir(parents=True, exist_ok=True)
            ctx = _DummyCtx(root, {})

            asr_called = False

            def _fake_subproc(cmd, *args, **kwargs):
                nonlocal asr_called
                if len(cmd) >= 3 and "faster_whisper" in str(cmd[2]):
                    asr_called = True
                if cmd and cmd[0] == "ffmpeg":
                    out_file = Path(cmd[-1])
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(b"RIFF0000WAVEfmt ")
                return mock.Mock(returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(hyperframes_render.subprocess, "run", side_effect=_fake_subproc),
                mock.patch.object(hyperframes_render, "_ffprobe_media", return_value={"duration_sec": 27.87}),
            ):
                hyperframes_render._run_audio_stage(
                    ctx=ctx,
                    project_id="blanche_ep01",
                    project_dir=proj_dir,
                    stage_audio={},
                    scenario_manifest={},
                    tts_cfg={"engine": "prebuilt_assets"},
                    bgm_cfg={"source": "none"},
                    transcribe_vo=False,
                    work_root=work_root,
                    project_drive_dirs={},
                )

            self.assertFalse(asr_called)
            timings = json.loads((ctx.output_dir / "timings.json").read_text(encoding="utf-8"))
            words = json.loads((ctx.output_dir / "words.json").read_text(encoding="utf-8"))
            self.assertEqual(timings["engine"], "skipped")
            self.assertEqual(timings["total_duration_sec"], 27.87)
            self.assertNotIn("asr_error", timings)
            self.assertTrue(words.get("skipped"))

    def test_asr_script_decodes_pcm_via_ffmpeg_and_ace_step_cleans_temp_dir(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        src = (repo_root / "recipes" / "hyperframes_render.py").read_text(encoding="utf-8")
        self.assertIn("np.frombuffer(raw_pcm, dtype=np.float32)", src)
        self.assertIn("model.transcribe(audio_np,", src)
        self.assertIn('shutil.rmtree(audio_out_dir / "_ace_step_out", ignore_errors=True)', src)
        worker_src = (repo_root / "runner" / "workers" / "ace_step_bgm_worker.py").read_text(encoding="utf-8")
        self.assertIn("shutil.rmtree(tmp_out_dir, ignore_errors=True)", worker_src)


if __name__ == "__main__":
    unittest.main()
