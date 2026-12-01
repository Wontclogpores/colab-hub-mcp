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


class TestFinetuneModel(unittest.TestCase):
    def test_validate_model_name_rejects_traversal(self):
        import finetune_model as ft

        self.assertEqual(ft.validate_model_name("arudh-byt5-v1.0"), "arudh-byt5-v1.0")
        for bad in ("../inbox", "a/b", "", "x" * 65, "bad name with spaces"):
            with self.assertRaises(ValueError):
                ft.validate_model_name(bad)

    def test_detect_dataset_schema_all_four_formats(self):
        import finetune_model as ft

        self.assertEqual(ft.detect_dataset_schema({"messages": [{"role": "user", "content": "hi"}]}), "messages")
        self.assertEqual(ft.detect_dataset_schema({"instruction": "do", "output": "done"}), "instruction")
        self.assertEqual(ft.detect_dataset_schema({"input_text": "arudh: x", "target_text": "1010"}), "seq2seq")
        self.assertEqual(ft.detect_dataset_schema({"source": "a", "target": "b"}), "seq2seq")
        self.assertEqual(ft.detect_dataset_schema({"text": "plain corpus"}), "plain")

    def test_resolve_backend_auto_detects_byt5(self):
        import finetune_model as ft

        self.assertEqual(ft.resolve_backend("google/byt5-small", "auto"), "byt5")
        self.assertEqual(ft.resolve_backend("unsloth/Qwen2.5-3B-Instruct-bnb-4bit", "auto"), "unsloth")
        self.assertEqual(ft.resolve_backend("meta-llama/Llama-3.2-3B", "peft"), "peft")

    def test_finetune_model_fails_fast_on_non_empty_folder_when_overwrite_false(self):
        import finetune_model as ft

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "train.jsonl").write_text(json.dumps({"text": "hello"}) + "\n", encoding="utf-8")

            class _FakeDrive:
                drive_folder_ids = {"models": "fld_models", "job_output": "fld_out"}
                archive_ext = ".tar.gz"

                def ensure_subfolder(self, parent_id, name):
                    return "fld_existing_model"

                def list_files(self, parent_id, name_equals=None, page_size=50):
                    return [{"id": "f_old", "name": "adapter_model.safetensors"}]

            ctx = SimpleNamespace(
                job_id="j_ft_col",
                recipe="finetune_model",
                params={"base_model": "google/byt5-small", "model_name": "my-arudh", "overwrite": False, "allow_cpu_smoke": True},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=_FakeDrive(),
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )
            with self.assertRaises(FileExistsError):
                ft.run(ctx)

    def test_finetune_model_fails_fast_without_cuda_unless_smoke(self):
        import finetune_model as ft

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "train.jsonl").write_text(json.dumps({"text": "hello"}) + "\n", encoding="utf-8")

            ctx = SimpleNamespace(
                job_id="j_ft_nocuda",
                recipe="finetune_model",
                params={"base_model": "google/byt5-small", "model_name": "my-arudh"},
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
            with mock.patch.object(ft, "has_cuda_gpu", return_value=False):
                with self.assertRaises(RuntimeError):
                    ft.run(ctx)

    def test_finetune_model_streams_epoch_checkpoint_and_cleans_up_on_completion(self):
        import finetune_model as ft

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "train.jsonl").write_text(
                json.dumps({"input_text": "arudh: قفا نبك", "target_text": "11010"}) + "\n",
                encoding="utf-8",
            )

            uploaded_to_job = []
            uploaded_model_dirs = []
            deleted_ids = []
            checkpoints = []
            progress_events = []

            class _FakeDrive:
                drive_folder_ids = {"models": "fld_models", "job_output": "fld_out"}
                archive_ext = ".tar.gz"

                def ensure_subfolder(self, parent_id, name):
                    return "fld_model_target"

                def list_files(self, parent_id, name_equals=None, page_size=50):
                    if parent_id == "fld_out" and name_equals == "_ckpt_latest.tar.gz":
                        return [{"id": "ckpt_file_1", "name": "_ckpt_latest.tar.gz"}]
                    return []

                def _compress_dir(self, src_dir, archive_path):
                    archive_path.write_bytes(b"mocktar")

                def upload_file_resumable(self, local_path, parent_id, name=None, mime_type="application/octet-stream"):
                    uploaded_to_job.append((parent_id, name))
                    return {"id": "ckpt_file_1", "name": name}

                def delete_file(self, file_id):
                    deleted_ids.append(file_id)

                def upload_dir_to_folder(self, local_dir, parent_id, exclude_names=None, replace_existing=False):
                    uploaded_model_dirs.append((parent_id, sorted(p.name for p in local_dir.rglob("*") if p.is_file()), replace_existing))
                    return [{"name": "adapter_meta.json", "size_bytes": 10, "drive_id": "m1", "url": "https://drive/m1"}]

            class _FakeProc:
                def __init__(self, cmd, **kwargs):
                    cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                    ckpt_dir = Path(cfg["work_dir"]) / "checkpoint-10"
                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                    (ckpt_dir / "trainer_state.json").write_text("{}", encoding="utf-8")

                    final_dir = Path(cfg["final_model_dir"])
                    final_dir.mkdir(parents=True, exist_ok=True)
                    (final_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
                    (out_dir / "training_metrics.json").write_text(
                        json.dumps([{"step": 5, "epoch": 0.5, "train_loss": 2.1}, {"step": 10, "epoch": 1.0, "train_loss": 1.3}]),
                        encoding="utf-8",
                    )
                    (out_dir / "preview_chart.png").write_bytes(b"\x89PNG\r\n\x1a\n")

                    self.stdout = [
                        '@@COLAB_HUB_EVENT {"type": "progress", "pct": 50, "message": "Epoch 1/1"}\n',
                        f'@@COLAB_HUB_EVENT {json.dumps({"type": "epoch_checkpoint", "epoch": 1, "step": 10, "dir": str(ckpt_dir)})}\n',
                    ]

                def wait(self):
                    return 0

            ctx = SimpleNamespace(
                job_id="j_ft_1",
                recipe="finetune_model",
                params={
                    "base_model": "google/byt5-small",
                    "model_name": "arudh-byt5-v1",
                    "epochs": 1,
                    "allow_cpu_smoke": True,
                },
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=_FakeDrive(),
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: checkpoints.append(dict(d)),
                report_progress=lambda pct, msg, lvl="info": progress_events.append((pct, msg)),
            )

            with mock.patch.object(ft, "ensure_recipe_venv", return_value=Path("/fake/python")), mock.patch.object(
                ft.subprocess, "Popen", side_effect=lambda cmd, **kw: _FakeProc(cmd, **kw)
            ):
                ft.run(ctx)

            self.assertTrue(any(name == "_ckpt_latest.tar.gz" for _, name in uploaded_to_job))
            self.assertTrue(any(c.get("checkpoint_archive") == "_ckpt_latest.tar.gz" for c in checkpoints))
            self.assertEqual(len(uploaded_model_dirs), 1)
            self.assertEqual(uploaded_model_dirs[0][0], "fld_model_target")
            self.assertIn("ckpt_file_1", deleted_ids)
            summary = (out_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("https://drive.google.com/drive/folders/fld_model_target", summary)

    def test_review_fixes_batch_c_trainer_api_compat_traceback_and_media_restore(self):
        import finetune_model as ft
        import media_restore_upscale as mr

        # Review Fix: finetune_model uses signature-safe eval_strategy/processing_class/max_length
        src_ft = Path(ft.__file__).read_text(encoding="utf-8")
        self.assertIn("inspect.signature", src_ft)
        self.assertIn("eval_strategy", src_ft)
        self.assertIn("processing_class", src_ft)
        self.assertIn("max_length", src_ft)

        # Review Fix: finetune_model preserves subprocess failure traceback tail in RuntimeError
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir, out_dir = root / "in", root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "train.jsonl").write_text(json.dumps({"text": "hi"}) + "\n", encoding="utf-8")

            class _FailProc:
                def __init__(self, *a, **kw):
                    self.stdout = ["Loading model...\n", "RuntimeError: CUDA out of memory\n"]

                def wait(self):
                    return 1

            ctx = SimpleNamespace(
                job_id="j_ft_err",
                recipe="finetune_model",
                params={"base_model": "google/byt5-small", "model_name": "m1", "allow_cpu_smoke": True},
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
            with mock.patch.object(ft, "ensure_recipe_venv", return_value=Path("/fake/python")), mock.patch.object(
                ft.subprocess, "Popen", side_effect=_FailProc
            ):
                with self.assertRaises(RuntimeError) as cm:
                    ft.run(ctx)
            self.assertIn("CUDA out of memory", str(cm.exception))

        # Review Fix: media_restore_upscale fixes CodeFormer call, pads odd dims, uses tempdir for video frames, drops fake rife_infer
        src_mr = Path(mr.__file__).read_text(encoding="utf-8")
        self.assertNotIn("cf_model(t, weight=", src_mr)
        self.assertNotIn("import rife_infer", src_mr)
        self.assertIn("np.pad", src_mr)
        self.assertIn("-framerate", src_mr)
        self.assertNotIn('output_dir / "_frames_in"', src_mr)


if __name__ == "__main__":
    unittest.main()
