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

    def test_variant_rules_enforce_base_for_id_and_ar(self) -> None:
        variant_id, lang_id = fireredtts3_worker.resolve_variant_and_language("instruct", "id", True)
        self.assertEqual(variant_id, "base")
        self.assertEqual(lang_id, "Indonesian")

        with self.assertRaises(ValueError):
            fireredtts3_worker.resolve_variant_and_language("instruct", "ar", False)

        variant_en, lang_en = fireredtts3_worker.resolve_variant_and_language("instruct", "en", False)
        self.assertEqual(variant_en, "instruct")
        self.assertEqual(lang_en, "English")


class TestBootstrapHubHyperFramesSpecs(unittest.TestCase):
    def test_warm_cache_specs_include_hyperframes_and_fireredtts3(self) -> None:
        self.assertIn("hyperframes_env", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertEqual(bootstrap_hub.WARM_CACHE_SPECS["hyperframes_env"]["kind"], "node_env")
        self.assertIn("tts_fireredtts3", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertEqual(bootstrap_hub.WARM_CACHE_SPECS["tts_fireredtts3"]["kind"], "fireredtts3")
        self.assertIn("musicgen_small", bootstrap_hub.WARM_CACHE_SPECS)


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


if __name__ == "__main__":
    unittest.main()
