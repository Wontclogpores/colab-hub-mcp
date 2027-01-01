"""Unit tests for SINGLE CHOICE 6-slot model migration & Drive cache integrity guards."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
for p in (str(ROOT_DIR), str(ROOT_DIR / "runner"), str(ROOT_DIR / "recipes"), str(ROOT_DIR / "runner" / "workers")):
    if p not in sys.path:
        sys.path.insert(0, p)

import bootstrap_hub  # noqa: E402
import drive_io  # noqa: E402
import hyperframes_render  # noqa: E402
import lab_balaghah_rhetoric  # noqa: E402
import lab_comparative_semitic  # noqa: E402
import lab_morphology_semantics  # noqa: E402
import lab_tahqiq_stemma  # noqa: E402
import lab_text_alignment  # noqa: E402
import obsidian_semantics  # noqa: E402
import obsidian_vault_builder  # noqa: E402
import ocr_pdf_to_drive  # noqa: E402
import query_semantic_index  # noqa: E402
import video_multimodal_intel  # noqa: E402
import video_vision_worker  # noqa: E402
import vllm_batch_worker  # noqa: E402
from obsidian_ingest import SectionRecord  # noqa: E402


class TestSlot1VllmQwen3(unittest.TestCase):
    def test_qwen3_tier_defaults_and_constraints(self):
        l4 = vllm_batch_worker.select_vllm_model_profile(24.0)
        a100 = vllm_batch_worker.select_vllm_model_profile(40.0)
        t4 = vllm_batch_worker.select_vllm_model_profile(16.0)
        self.assertEqual(l4["model_id"], "Qwen/Qwen3-14B-AWQ")
        self.assertEqual(a100["model_id"], "Qwen/Qwen3-32B-AWQ")
        self.assertEqual(t4["model_id"], "Qwen/Qwen3-8B-AWQ")

        vllm_txt = (ROOT_DIR / "recipes" / "constraints" / "vllm.txt").read_text(encoding="utf-8")
        self.assertIn("vllm>=0.8.5", vllm_txt)

    def test_enable_thinking_false_and_strip_think_blocks(self):
        seen_kwargs = {}

        class _FakeTok:
            def apply_chat_template(self, messages, **kwargs):
                seen_kwargs.update(kwargs)
                return "<prompt>"

        prompt = vllm_batch_worker.build_chat_prompt("sys", "usr", tokenizer=_FakeTok(), enable_thinking=False)
        self.assertEqual(prompt, "<prompt>")
        self.assertIs(seen_kwargs.get("enable_thinking"), False)

        # Fallback chat template without tokenizer injects empty <think> block
        fallback_prompt = vllm_batch_worker.build_chat_prompt("sys", "usr", tokenizer=None, enable_thinking=False)
        self.assertIn("<think>\n\n</think>", fallback_prompt)

        # Parser strips both closed and unclosed <think> before JSON
        schema = lab_balaghah_rhetoric.MAJAZ_JSON_SCHEMA
        raw_closed = '<think>reasoning in Arabic/English</think>\n{"has_majaz": false, "items": []}'
        parsed, err = vllm_batch_worker.parse_and_validate_json_output(raw_closed, json_schema=schema)
        self.assertIsNone(err)
        self.assertEqual(parsed, {"has_majaz": False, "items": []})

        raw_unclosed = '<think>partial reasoning\n{"has_majaz": false, "items": []}'
        parsed2, err2 = vllm_batch_worker.parse_and_validate_json_output(raw_unclosed, json_schema=schema)
        self.assertIsNone(err2)
        self.assertEqual(parsed2, {"has_majaz": False, "items": []})


class TestSlot2Qwen3EmbeddingAndReranker(unittest.TestCase):
    def test_defaults_constraints_and_no_half_calls(self):
        self.assertEqual(obsidian_semantics.DEFAULT_EMBEDDING_MODEL, "Qwen/Qwen3-Embedding-4B")
        self.assertEqual(obsidian_semantics.DEFAULT_EMBEDDING_DIM, 1024)
        self.assertEqual(query_semantic_index.DEFAULT_EMBEDDING_MODEL, "Qwen/Qwen3-Embedding-4B")
        self.assertEqual(query_semantic_index.DEFAULT_RERANKER_MODEL, "Qwen/Qwen3-Reranker-4B")
        self.assertEqual(lab_morphology_semantics.DEFAULT_EMBEDDING_MODEL, "Qwen/Qwen3-Embedding-4B")
        self.assertEqual(lab_text_alignment.DEFAULT_EMBEDDING_MODEL, "Qwen/Qwen3-Embedding-4B")
        self.assertEqual(lab_comparative_semitic.DEFAULT_EMBEDDING_MODEL, "Qwen/Qwen3-Embedding-4B")

        # All 5 embedding recipes default to L4 (native bfloat16 & 24GB VRAM)
        for mod in (
            obsidian_vault_builder,
            query_semantic_index,
            lab_morphology_semantics,
            lab_text_alignment,
            lab_comparative_semitic,
        ):
            self.assertEqual(mod.RECIPE_META["default_gpu_profile"], "l4")

        # Verify worker scripts enforce bfloat16, left padding, truncate_dim=1024, prompt_name="query", and zero model.half()
        self.assertNotIn("model.half()", obsidian_vault_builder._EMBED_SUBPROCESS_SCRIPT)
        self.assertIn("torch.bfloat16", obsidian_vault_builder._EMBED_SUBPROCESS_SCRIPT)
        self.assertIn('"padding_side": "left"', obsidian_vault_builder._EMBED_SUBPROCESS_SCRIPT)
        self.assertIn("truncate_dim", obsidian_vault_builder._EMBED_SUBPROCESS_SCRIPT)

        self.assertNotIn("model.half()", query_semantic_index._WORKER_SCRIPT)
        self.assertIn("torch.bfloat16", query_semantic_index._WORKER_SCRIPT)
        self.assertIn('prompt_name', query_semantic_index._WORKER_SCRIPT)
        self.assertIn("AutoModelForCausalLM", query_semantic_index._WORKER_SCRIPT)
        self.assertIn("torch.cuda.empty_cache()", query_semantic_index._WORKER_SCRIPT)

        self.assertNotIn("model.half()", lab_text_alignment._EMBED_WORKER)
        self.assertIn("torch.bfloat16", lab_text_alignment._EMBED_WORKER)
        self.assertNotIn("model.half()", lab_comparative_semitic._BGE_EMBED_WORKER)
        self.assertIn("torch.bfloat16", lab_comparative_semitic._BGE_EMBED_WORKER)

        # All 5 constraint files pin transformers>=4.51.0,<5.0.0 and sentence-transformers>=3.2.0,<5.0.0
        for fname in (
            "obsidian_vault_builder.txt",
            "query_semantic_index.txt",
            "lab_morphology_semantics.txt",
            "lab_text_alignment.txt",
            "lab_comparative_semitic.txt",
        ):
            txt = (ROOT_DIR / "recipes" / "constraints" / fname).read_text(encoding="utf-8")
            self.assertIn("transformers>=4.51.0,<5.0.0", txt, fname)
            self.assertIn("sentence-transformers>=3.2.0,<5.0.0", txt, fname)

    def test_embeddings_npz_metadata_triggers_auto_reembed_on_legacy_bge_cache(self):
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "embeddings.npz"
            # Write legacy BAAI/bge-m3 cache
            np.savez_compressed(
                npz_path,
                model_name=np.array("BAAI/bge-m3", dtype=str),
                keys=np.array(["sha_1", "sha_2"], dtype=str),
                vectors=np.ones((2, 1024), dtype=np.float32),
            )
            sections = [
                SectionRecord("s1", "b1", "Book", "Auth", "md", 1, "Ch 1", ["p1"], "النص الأول", "sha_1"),
                SectionRecord("s2", "b1", "Book", "Auth", "md", 2, "Ch 2", ["p2"], "النص الثاني", "sha_2"),
            ]
            called = []

            def _fake_embed(texts):
                called.extend(texts)
                return np.eye(len(texts), 1024, dtype=np.float32)

            vecs = obsidian_semantics.compute_or_load_embeddings(
                sections,
                model_name="Qwen/Qwen3-Embedding-4B",
                cache_npz_path=npz_path,
                embed_fn=_fake_embed,
                expected_dim=1024,
            )
            self.assertEqual(len(called), 2)
            self.assertEqual(vecs.shape, (2, 1024))
            with np.load(npz_path, allow_pickle=False) as reloaded:
                self.assertEqual(str(reloaded["embedding_model"].item()), "Qwen/Qwen3-Embedding-4B")
                self.assertEqual(int(reloaded["embedding_dim"].item()), 1024)

            # query_semantic_index detects stale legacy npz and auto re-embeds instead of mixing vector spaces
            legacy_npz = Path(td) / "legacy.npz"
            np.savez_compressed(
                legacy_npz,
                embedding_model=np.array("BAAI/bge-m3", dtype=str),
                keys=np.array(["sha_1"], dtype=str),
                vectors=np.ones((1, 1024), dtype=np.float32),
            )
            records = [{"book_id": "b1", "book_title": "B1", "text": "العلم نور", "content_sha256": "sha_1"}]
            q_calls = []
            with mock.patch.object(query_semantic_index, "_release_cuda_memory") as rel_mock:
                res = query_semantic_index.run_semantic_queries(
                    queries=["ما هو العلم؟"],
                    records=records,
                    npz_cache_path=legacy_npz,
                    use_reranker=True,
                    embed_fn=lambda ts, m, c: (q_calls.append(len(ts)), np.ones((len(ts), 1024), dtype=np.float32))[1],
                    rerank_fn=lambda pairs, m, c: [0.95 for _ in pairs],
                )
            self.assertEqual(res["backend"], "on_the_fly_reembedded")
            self.assertEqual(len(q_calls), 2)  # 1 query embed + 1 doc re-embed
            rel_mock.assert_called_once()


class TestSlot3VisionQwen3VL(unittest.TestCase):
    def test_qwen3_vl_8b_backend_and_surya_pin_preserved(self):
        self.assertEqual(video_vision_worker.QWEN3_VL_MODEL_ID, "Qwen/Qwen3-VL-8B-Instruct")
        scene = video_multimodal_intel.SceneVlmBackend()
        hybrid = video_multimodal_intel.HybridBackend()
        self.assertEqual(scene.get_cache_bundles(), [("vision_qwen3_vl_8b", "qwen3_vl_8b")])
        self.assertEqual(
            hybrid.get_cache_bundles(),
            [("vision_surya", "surya"), ("vision_qwen3_vl_8b", "qwen3_vl_8b")],
        )
        c_txt = (ROOT_DIR / "recipes" / "constraints" / "video_multimodal_intel.txt").read_text(encoding="utf-8")
        self.assertIn("surya-ocr>=0.14.0,<0.18.0", c_txt)
        self.assertIn("transformers>=4.57.0,<5.0.0", c_txt)

        # Qwen3-VL response parser strips <think> blocks
        parsed = video_vision_worker.parse_vlm_json_response(
            '<think>checking slide</think>{"scene_summary": "شرح", "visible_text": "نص", "visual_elements": ["board"]}'
        )
        self.assertEqual(parsed["scene_summary"], "شرح")
        self.assertEqual(parsed["visible_text"], "نص")


class TestSlot4AceStepBgmAndSlot5NuqtaOcr(unittest.TestCase):
    def test_ace_step_in_warm_caches_and_musicgen_removed(self):
        self.assertNotIn("musicgen_small", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertIn("ace_step", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertEqual(bootstrap_hub.WARM_CACHE_SPECS["ace_step"]["repo_id"], "ACE-Music/Ace-Step1.5")
        self.assertTrue((ROOT_DIR / "runner" / "workers" / "ace_step_bgm_worker.py").is_file())
        self.assertTrue((ROOT_DIR / "recipes" / "constraints" / "hyperframes_ace_step.txt").is_file())

    def test_nuqta_default_gpu_ocr_while_preserving_waraqa_and_kraken(self):
        self.assertEqual(ocr_pdf_to_drive.DEFAULT_OCR_ENGINE, "nuqta")
        self.assertEqual(ocr_pdf_to_drive.NUQTA_MODEL_ID, "SalahALHaismawi/Nuqta-Arabic-OCR-4B")
        self.assertEqual(ocr_pdf_to_drive.RECIPE_META["default_gpu_profile"], "l4")
        self.assertEqual(ocr_pdf_to_drive.VALID_OCR_ENGINES, ("nuqta", "waraqa", "kraken"))
        self.assertTrue((ROOT_DIR / "runner" / "workers" / "nuqta_ocr_worker.py").is_file())
        self.assertTrue((ROOT_DIR / "recipes" / "constraints" / "ocr_nuqta.txt").is_file())
        self.assertIn("nuqta", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertIn("waraqa", bootstrap_hub.WARM_CACHE_SPECS)


class TestSlot6CacheIntegrityAndWarmCacheCleanup(unittest.TestCase):
    def test_retired_monolithic_bundles_removed_from_warm_cache_specs(self):
        for retired in ("whisper", "qwen25_vl_4bit", "qwen25_omni_7b", "musicgen_small", "bge_m3"):
            self.assertNotIn(retired, bootstrap_hub.WARM_CACHE_SPECS)
        for required in ("cohere_transcribe", "surya", "waraqa", "nuqta", "qwen3_vl_8b", "vllm_env", "ace_step", "qwen3_embedding_4b", "qwen3_reranker_4b", "camelbert_ca"):
            self.assertIn(required, bootstrap_hub.WARM_CACHE_SPECS)

    def test_isolated_hf_env_and_corrupt_camelbert_cache_self_heal(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "hf"
            env = drive_io.build_isolated_hf_env(
                cache_dir,
                hf_token="hf_test",
                base_env={"TRANSFORMERS_CACHE": "/stale/global/cache", "USE_TF": "1"},
            )
            self.assertEqual(env["HF_HOME"], str(cache_dir))
            self.assertEqual(env["HF_HUB_CACHE"], str(cache_dir / "hub"))
            self.assertEqual(env["HUGGINGFACE_HUB_CACHE"], str(cache_dir / "hub"))
            self.assertEqual(env["USE_TF"], "0")
            self.assertEqual(env["TRANSFORMERS_NO_TF"], "1")
            self.assertEqual(env["USE_TORCH"], "1")
            self.assertEqual(env["USE_FLAX"], "0")
            self.assertNotIn("TRANSFORMERS_CACHE", env)

            # Corrupt/tiny camelbert-ca cache must be rejected on sync and refused on upload
            dio = drive_io.DriveIO("https://worker.test", "job1", "sec", {"cache": "cid"})
            model_dir = cache_dir / "hub" / "models--CAMeL-Lab--bert-base-arabic-camelbert-ca"
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "config.json").write_text("{}", encoding="utf-8")

            with mock.patch.object(dio, "sync_cache_bundle", return_value=True):
                ok = dio.sync_hf_model_cache("CAMeL-Lab/bert-base-arabic-camelbert-ca", cache_dir)
            self.assertFalse(ok)
            self.assertFalse(model_dir.exists())

            with mock.patch.object(dio, "upload_cache_bundle_atomic") as up_mock:
                res_id = dio.upload_hf_model_cache_atomic("CAMeL-Lab/bert-base-arabic-camelbert-ca", cache_dir)
            self.assertEqual(res_id, "")
            up_mock.assert_not_called()

    def test_measure_hf_payload_resolves_symlinks_dedups_inodes_and_includes_xet(self):
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "hf"
            model_dir = cache_dir / "hub" / "models--Qwen--Qwen3-Embedding-4B"
            blobs_dir = model_dir / "blobs"
            snap_dir = model_dir / "snapshots" / "rev123"
            blobs_dir.mkdir(parents=True, exist_ok=True)
            snap_dir.mkdir(parents=True, exist_ok=True)

            # 12 MiB weight blob + symlink in snapshots/
            blob_file = blobs_dir / "deadbeef0123456789"
            blob_size = 12 * 1024 * 1024
            blob_file.write_bytes(b"\x00" * blob_size)
            (snap_dir / "config.json").write_text("{}", encoding="utf-8")

            symlink_created = False
            try:
                (snap_dir / "model-00001-of-00002.safetensors").symlink_to(blob_file)
                symlink_created = True
            except OSError:
                # Windows without Developer Mode / symlink privilege: test via regular file + xet/
                pass

            # Measure snapshots-only when symlink exists: must resolve target blob and report has_weights=True
            if symlink_created:
                snap_bytes, snap_has_weights = drive_io.measure_hf_payload_bytes(
                    cache_dir, ["hub/models--Qwen--Qwen3-Embedding-4B/snapshots"]
                )
                self.assertGreaterEqual(snap_bytes, blob_size)
                self.assertTrue(snap_has_weights)

            # Measure whole model dir: inode dedup ensures blob is NOT double-counted
            full_bytes, full_has_weights = drive_io.measure_hf_payload_bytes(
                cache_dir, ["hub/models--Qwen--Qwen3-Embedding-4B"]
            )
            self.assertEqual(full_bytes, blob_size + 2)
            self.assertTrue(full_has_weights)

            # Case-insensitive model_id lookup + xet/ store detection
            xet_dir = cache_dir / "xet" / "chunk-cache"
            xet_dir.mkdir(parents=True, exist_ok=True)
            xet_chunk = xet_dir / "chunk_01"
            xet_chunk.write_bytes(b"\x01" * (11 * 1024 * 1024))
            rels = drive_io._find_hf_model_rel_paths(cache_dir, "qwen/qwen3-embedding-4b")
            self.assertIn("hub/models--Qwen--Qwen3-Embedding-4B", rels)
            self.assertIn("xet", rels)

            # sync_hf_model_cache with custom min_bytes=20 MiB must succeed (12 + 11 = 23 MiB) and NOT purge
            dio = drive_io.DriveIO("https://worker.test", "job1", "sec", {"cache": "cid"})
            with mock.patch.object(dio, "sync_cache_bundle", return_value=True):
                ok = dio.sync_hf_model_cache(
                    "qwen/qwen3-embedding-4b",
                    cache_dir,
                    min_bytes=20 * 1024 * 1024,
                )
            self.assertTrue(ok)
            self.assertTrue(model_dir.exists())

    def test_run_worker_subprocess_surfaces_stderr_tail_and_colab_runner_forces_no_tf(self):
        import colab_runner
        import uv_env

        self.assertEqual(os.environ.get("USE_TF"), "0")
        self.assertEqual(os.environ.get("TRANSFORMERS_NO_TF"), "1")
        self.assertEqual(os.environ.get("USE_TORCH"), "1")
        self.assertEqual(os.environ.get("USE_FLAX"), "0")

        with self.assertRaises(RuntimeError) as ctx:
            uv_env.run_worker_subprocess(
                [sys.executable, "-c", "import sys; sys.stderr.write('line1\\nImportError: boom_trace\\n'); sys.exit(2)"],
                label="test_embed_worker",
                stderr_tail_lines=40,
            )
        msg = str(ctx.exception)
        self.assertIn("exit code 2", msg)
        self.assertIn("ImportError: boom_trace", msg)
        kind, code = colab_runner._classify_failure(ctx.exception)
        self.assertEqual(kind, "user_script_error")
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
