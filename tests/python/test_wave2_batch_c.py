import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))


class TestMediaRestoreUpscale(unittest.TestCase):
    def test_normalize_restore_params_clamps_scale_fidelity_and_tile(self):
        import media_restore_upscale as mr

        with self.assertRaises(ValueError):
            mr.normalize_restore_params({"mode": "invalid_mode"})

        cfg = mr.normalize_restore_params(
            {"mode": "face_restore", "scale": 8, "fidelity": 1.8, "tile_size": 4096, "fps_multiplier": 6}
        )
        self.assertEqual(cfg["mode"], "face_restore")
        self.assertEqual(cfg["scale"], 4)
        self.assertEqual(cfg["fidelity"], 1.0)
        self.assertEqual(cfg["tile_size"], 2048)
        self.assertEqual(cfg["fps_multiplier"], 4)

        cfg_low = mr.normalize_restore_params(
            {"mode": "upscale", "scale": 1, "fidelity": -0.5, "tile_size": 32, "fps_multiplier": 1}
        )
        self.assertEqual(cfg_low["scale"], 2)
        self.assertEqual(cfg_low["fidelity"], 0.0)
        self.assertEqual(cfg_low["tile_size"], 128)
        self.assertEqual(cfg_low["fps_multiplier"], 2)

    def test_media_restore_upscale_raises_on_empty_input(self):
        import media_restore_upscale as mr

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = SimpleNamespace(
                job_id="j_mr_empty",
                recipe="media_restore_upscale",
                params={"mode": "upscale"},
                input_dir=root / "in",
                output_dir=root / "out",
                cache_dir=root / "cache",
                drive_io=None,
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )
            ctx.input_dir.mkdir()
            ctx.output_dir.mkdir()
            with self.assertRaises(FileNotFoundError):
                mr.run(ctx)

    def test_media_restore_interpolate_rejects_image_only_input(self):
        import media_restore_upscale as mr

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            ctx = SimpleNamespace(
                job_id="j_mr_interp",
                recipe="media_restore_upscale",
                params={"mode": "interpolate"},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=None,
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )
            with self.assertRaises(ValueError):
                mr.run(ctx)

    def test_media_restore_upscale_dispatches_and_checkpoints_images(self):
        import media_restore_upscale as mr

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "scan1.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (in_dir / "scan2.png").write_bytes(b"\x89PNG\r\n\x1a\n")

            synced = []
            checkpoints = []

            class _FakeDrive:
                def sync_cache_bundle(self, name, dst):
                    synced.append(name)
                    return False

                def upload_cache_bundle_atomic(self, name, src):
                    return "f_cache"

            def fake_subproc(cmd, check=True, **kwargs):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                src = Path(cfg["input_path"])
                (out_dir / f"{src.stem}_restored.png").write_bytes(b"\x89PNG\r\n\x1a\nrestored")
                (out_dir / "preview_chart.png").write_bytes(b"\x89PNG\r\n\x1a\npreview")
                Path(cfg["result_json"]).write_text(
                    json.dumps({"backend": "spandrel:RealESRGAN_x2plus", "in_size": [256, 256], "out_size": [512, 512]}),
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0)

            ctx = SimpleNamespace(
                job_id="j_mr_1",
                recipe="media_restore_upscale",
                params={"mode": "upscale", "scale": 2},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=_FakeDrive(),
                tokens={},
                checkpoint={},
                cache_hf_to_drive=True,
                save_checkpoint=lambda d: checkpoints.append(dict(d)),
                report_progress=lambda pct, msg, lvl="info": None,
            )

            with mock.patch.object(mr, "ensure_recipe_venv", return_value=Path("/fake/python")), mock.patch.object(
                mr.subprocess, "run", side_effect=fake_subproc
            ):
                mr.run(ctx)

            self.assertIn("media_restore_weights", synced)
            self.assertEqual(len(checkpoints), 2)
            self.assertEqual(checkpoints[-1]["completed_files"], ["scan1.png", "scan2.png"])
            summary = (out_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("upscale", summary)
            self.assertIn("spandrel:RealESRGAN_x2plus", summary)


if __name__ == "__main__":
    unittest.main()
