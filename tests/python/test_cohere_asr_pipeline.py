"""Comprehensive unit & integration tests for Cohere Transcribe 2.0 ASR worker & audio_lecture_pipeline."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "runner" / "workers"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import audio_lecture_pipeline  # noqa: E402
import cohere_asr_worker  # noqa: E402


def _make_16k_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> None:
    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _make_ctx(tmp_path: Path, params=None, tokens=None, cache_hit: bool = False):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    synced: list[str] = []
    uploaded: list[str] = []

    def fake_sync(bundle, dst, on_heartbeat=None):
        synced.append(bundle)
        Path(dst).mkdir(parents=True, exist_ok=True)
        return cache_hit

    def fake_upload(bundle, src, on_heartbeat=None):
        uploaded.append(bundle)
        return "drive_cache_id"

    ctx = SimpleNamespace(
        params=params if params is not None else {},
        tokens=tokens if tokens is not None else {},
        input_dir=in_dir,
        output_dir=out_dir,
        cache_dir=cache_dir,
        cache_hf_to_drive=False,
        checkpoint={},
        drive_io=SimpleNamespace(
            sync_cache_bundle=fake_sync,
            upload_cache_bundle_atomic=fake_upload,
        ),
        report_progress=lambda *a, **kw: None,
        save_checkpoint=lambda *a, **kw: None,
    )
    return ctx, synced, uploaded


class TestCohereAsrPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_select_torch_dtype_auto_t4_fp16_l4_bf16_cpu_fp32(self) -> None:
        def fake_torch(cuda_ok: bool, bf16_ok: bool):
            return SimpleNamespace(
                bfloat16="torch.bfloat16",
                float16="torch.float16",
                float32="torch.float32",
                cuda=SimpleNamespace(
                    is_available=lambda: cuda_ok,
                    is_bf16_supported=lambda: bf16_ok,
                ),
            )

        # T4 sm_75: CUDA available, BF16 NOT supported -> float16
        dtype_t4, dev_t4 = cohere_asr_worker.select_torch_dtype(fake_torch(True, False))
        self.assertEqual(dtype_t4, "torch.float16")
        self.assertEqual(dev_t4, "auto")

        # L4 / G4 / A100: CUDA available, BF16 supported -> bfloat16
        dtype_l4, dev_l4 = cohere_asr_worker.select_torch_dtype(fake_torch(True, True))
        self.assertEqual(dtype_l4, "torch.bfloat16")
        self.assertEqual(dev_l4, "auto")

        # CPU fallback -> float32
        dtype_cpu, dev_cpu = cohere_asr_worker.select_torch_dtype(fake_torch(False, False))
        self.assertEqual(dtype_cpu, "torch.float32")
        self.assertIsNone(dev_cpu)

    def test_vad_4_second_merge_rule_and_90_minute_macro_windowing(self) -> None:
        # 1. Explicit 4-second merge rule on short VAD segments
        short_segs = [
            (0.0, 1.5),    # < 4s -> merges with next
            (2.0, 8.0),    # >= 4s
            (10.0, 12.2),  # < 4s -> closer to previous (2s gap) than next (5s gap)
            (17.2, 25.0),  # >= 4s
            (26.0, 27.5),  # < 4s -> tail merges with previous
        ]
        merged = cohere_asr_worker.merge_short_vad_segments(short_segs, min_duration_sec=4.0)
        self.assertTrue(all((e - s) >= 4.0 for s, e in merged), msg=f"merged={merged}")
        self.assertEqual(merged[0][0], 0.0)
        self.assertEqual(merged[-1][1], 27.5)

        # 2. Synthetic 90-minute (5400s) lecture @ 16 kHz with periodic speech + 2s silence pauses every 45s
        sr = 16000
        total_sec = 5400
        wf = np.zeros(total_sec * sr, dtype=np.float32)
        t = np.arange(43 * sr, dtype=np.float32)
        speech_burst = (0.2 * np.sin(2.0 * math.pi * 220.0 * t / sr)).astype(np.float32)
        for start_s in range(0, total_sec, 45):
            lo = start_s * sr
            hi = min(wf.size, lo + speech_burst.size)
            wf[lo:hi] = speech_burst[: hi - lo]

        windows = cohere_asr_worker.plan_macro_windows(wf, sr=sr)
        self.assertGreaterEqual(len(windows), 11)
        self.assertLessEqual(len(windows), 18)
        # Contiguous full coverage [0, total_samples]
        self.assertEqual(windows[0][0], 0)
        self.assertEqual(windows[-1][1], wf.size)
        for idx, (s, e) in enumerate(windows):
            dur = (e - s) / float(sr)
            self.assertGreaterEqual(dur, 60.0, msg=f"window {idx} too short: {dur}s")
            self.assertLessEqual(dur, 510.0, msg=f"window {idx} too long: {dur}s")
            if idx > 0:
                self.assertEqual(s, windows[idx - 1][1])

        # 3. Short audio (45s) stays as 1 intact window
        short_wf = speech_burst[: 45 * sr] if speech_burst.size >= 45 * sr else wf[: 45 * sr]
        short_wins = cohere_asr_worker.plan_macro_windows(short_wf, sr=sr)
        self.assertEqual(short_wins, [(0, short_wf.size)])

    def test_oom_retry_splits_to_3min_and_never_silent_fails(self) -> None:
        sr = 16000
        # 6-minute (360s) window
        wf = np.full(360 * sr, 0.05, dtype=np.float32)
        # Make midpoint quiet for clean split
        wf[178 * sr : 182 * sr] = 0.0001

        empty_cache_calls = []

        class FakeOOM(RuntimeError):
            pass

        class FakeInferenceMode:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        fake_torch = SimpleNamespace(
            inference_mode=lambda: FakeInferenceMode(),
            cuda=SimpleNamespace(
                OutOfMemoryError=FakeOOM,
                is_available=lambda: True,
                empty_cache=lambda: empty_cache_calls.append(1),
            ),
        )

        seen_durations = []
        seen_num_beams = []
        seen_align_flags = []

        class FakeBatch(dict):
            def to(self, device, dtype=None):
                return self

        class FakeProcessor:
            def apply_transcription_request(self, audio, language=None, transcript_mode="clean"):
                dur = len(audio) / float(sr)
                seen_durations.append(round(dur, 1))
                return FakeBatch(
                    input_features="feat",
                    attention_mask="mask",
                    decoder_input_ids="dec",
                    audio_chunk_index=[(0, 0)],
                    _dur=dur,
                )

            def decode(self, sequences, skip_special_tokens=True):
                return ["كلمة"]

            def align_word_timestamps(self, texts, alignment_logits, attention_mask, language=None, audio_chunk_index=None):
                return [{"text": "كلمة", "chunks": [{"text": "كلمة", "timestamp": (1.0, 2.0)}]}]

        class FakeModel:
            device = "cuda:0"
            dtype = "torch.float16"

            def generate(self, **kwargs):
                seen_num_beams.append(kwargs.get("num_beams"))
                seen_align_flags.append(kwargs.get("return_alignment_logits"))
                # Trigger OOM whenever window > 200s (forces retry at <= 180s = 3 min)
                if kwargs.get("_dur", 0.0) > 200.0:
                    raise FakeOOM("CUDA out of memory")
                return SimpleNamespace(sequences=[[1, 2]], alignment_logits="logits")

        stats = {"oom_retries": 0}
        words = cohere_asr_worker.transcribe_window_with_oom_retry(
            wf,
            0,
            wf.size,
            model=FakeModel(),
            processor=FakeProcessor(),
            torch_mod=fake_torch,
            language="ar",
            transcript_mode="clean",
            sr=sr,
            stats_out=stats,
        )

        self.assertEqual(stats["oom_retries"], 1)
        self.assertEqual(len(words), 2)
        # First sub-window starts at 0s -> word at ~1.0s; second starts at ~180s -> word at ~181.0s
        self.assertAlmostEqual(words[0]["start"], 1.0, delta=0.5)
        self.assertGreater(words[1]["start"], 175.0)
        self.assertTrue(all(b == 1 for b in seen_num_beams))
        self.assertTrue(all(f is True for f in seen_align_flags))
        self.assertGreaterEqual(len(empty_cache_calls), 3)

        # Persistent OOM even on tiny clip MUST raise RuntimeError (never silent fail empty!)
        class AlwaysOomModel(FakeModel):
            def generate(self, **kwargs):
                raise FakeOOM("CUDA out of memory")

        with self.assertRaises(RuntimeError):
            cohere_asr_worker.transcribe_window_with_oom_retry(
                wf[: 30 * sr],
                0,
                30 * sr,
                model=AlwaysOomModel(),
                processor=FakeProcessor(),
                torch_mod=fake_torch,
                language="ar",
                transcript_mode="clean",
                sr=sr,
            )

    def test_group_words_to_segments_monotonic_mmss_and_arabic_sanitizer(self) -> None:
        words = [
            {"word": "بسم", "start": 0.2, "end": 0.5},
            {"word": "الله", "start": 0.55, "end": 0.9},
            {"word": "الرحمن.", "start": 0.95, "end": 1.4},
            # Pause > 0.8s triggers new segment
            {"word": "ندرس", "start": 2.6, "end": 3.0},
            {"word": "اللغה", "start": 3.05, "end": 3.5},
            {"word": "(Semantics)", "start": 3.55, "end": 4.2},
            # Minute 65 to verify [MM:SS] formatting past 60m
            {"word": "الخلاصة", "start": 3905.1, "end": 3906.0},
        ]
        segs = cohere_asr_worker.group_words_to_segments(words, language="ar")
        cleaned, mod = cohere_asr_worker.sanitize_segments_for_arabic(segs, language="ar")
        self.assertEqual(len(cleaned), 3)
        self.assertEqual(mod, 1)
        self.assertEqual(cleaned[0]["text"], "بسم الله الرحمن.")
        self.assertEqual(cleaned[1]["text"], "ندرس اللغة (Semantics)")
        self.assertEqual(cleaned[2]["text"], "الخلاصة")

        # Monotonic starts
        starts = [s["start"] for s in cleaned]
        self.assertEqual(starts, sorted(starts))

        md = cohere_asr_worker.render_transcript_md(cleaned)
        self.assertEqual(
            md.splitlines(),
            [
                "[00:00] بسم الله الرحمن.",
                "[00:02] ندرس اللغة (Semantics)",
                "[65:05] الخلاصة",
            ],
        )

        # Auto-detect (language=None) still sanitizes predominantly Arabic segments
        cleaned_auto, mod_auto = cohere_asr_worker.sanitize_segments_for_arabic(segs, language=None)
        self.assertEqual(mod_auto, 1)
        self.assertEqual(cleaned_auto[1]["text"], "ندرس اللغة (Semantics)")

    def test_audio_lecture_pipeline_isolated_venvs_sequential_vram_and_cohere_cache(self) -> None:
        secret_tok = "hf_isolated_token_987654"
        ctx, synced, uploaded = _make_ctx(
            self.tmp_path / "full_run",
            params={"language": "ar", "transcript_mode": "clean", "enable_diarization": True, "export_srt": True},
            tokens={"hf_token": secret_tok},
            cache_hit=False,
        )
        ctx.cache_hf_to_drive = True
        (ctx.input_dir / "lecture01.mp3").write_bytes(b"fake-audio")

        venv_calls = []
        subproc_calls = []

        def fake_venv(recipe, packages=None, constraints_path=None, system_site_packages=True, **kwargs):
            venv_calls.append((recipe, list(packages or []), constraints_path.name if constraints_path else None))
            return Path(f"/tmp/venv/{recipe}/bin/python")

        def fake_subproc(cmd, **kwargs):
            env = kwargs.get("env") or {}
            subproc_calls.append((list(cmd), dict(env)))
            if len(subproc_calls) == 1:
                # Phase 1: Cohere ASR worker
                cfg = json.loads(Path(cmd[3]).read_text(encoding="utf-8"))
                self.assertEqual(cfg["model_id"], "CohereLabs/cohere-transcribe-2.0")
                self.assertEqual(cfg["language"], "ar")
                self.assertEqual(cfg["transcript_mode"], "clean")
                self.assertTrue(str(cfg["hf_cache_dir"]).endswith("hf_cohere"))
                # Simulate downloaded model weights inside hf_cohere/hub/models--CohereLabs--cohere-transcribe-2.0/blobs/
                blobs_dir = Path(cfg["hf_cache_dir"]) / audio_lecture_pipeline.COHERE_MODEL_HUB_REL / "blobs"
                blobs_dir.mkdir(parents=True, exist_ok=True)
                (blobs_dir / "weights_sha").write_bytes(b"W" * 4096)
                segs = [
                    {"start": 0.5, "end": 5.0, "text": "في علم اللغה العربية"},
                    {"start": 65.0, "end": 72.0, "text": "سؤال الطالب حول الدلالة"},
                ]
                Path(cfg["out_json"]).write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
                Path(cfg["out_words_json"]).write_text("[]", encoding="utf-8")
                Path(cfg["out_md"]).write_text("[00:00] raw", encoding="utf-8")
                Path(cfg["out_srt"]).write_text("raw", encoding="utf-8")
                Path(cfg["stats_path"]).write_text(
                    json.dumps(
                        {
                            "peak_vram_gb": 7.42,
                            "dtype": "torch.float16",
                            "windows_count": 1,
                            "oom_retries": 0,
                            "sanitized_arabic_segments": 0,
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                # Phase 2: Isolated Pyannote diarization worker
                out_spk = Path(cmd[4])
                turns = [
                    {"start": 0.0, "end": 6.0, "speaker": "SPEAKER_00"},
                    {"start": 64.0, "end": 73.0, "speaker": "SPEAKER_01"},
                ]
                out_spk.write_text(json.dumps(turns), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.dict(
                os.environ,
                {
                    "HF_HOME": "/tmp/stale/hf",
                    "HUGGINGFACE_HUB_CACHE": "/tmp/stale/hf/hub",
                    "TRANSFORMERS_CACHE": "/tmp/stale/hf/hub",
                },
            ),
            mock.patch.object(audio_lecture_pipeline, "COHERE_CACHE_MIN_BYTES", 1024),
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", side_effect=fake_venv),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(audio_lecture_pipeline.subprocess, "run", side_effect=fake_subproc),
        ):
            audio_lecture_pipeline.run(ctx)

        # 1. Two completely separate venvs (Cohere ASR vs Pyannote diarization)
        venv_names = [v[0] for v in venv_calls]
        self.assertEqual(venv_names, ["audio_cohere_asr", "audio_pyannote_diarize"])
        self.assertTrue(any("transformers[torch,audio]>=5.27.0" in p for p in venv_calls[0][1]))
        self.assertEqual(venv_calls[0][2], "audio_lecture_pipeline.txt")
        self.assertIn("pyannote.audio", venv_calls[1][1])
        self.assertEqual(venv_calls[1][2], "audio_pyannote.txt")
        self.assertNotIn("faster-whisper", venv_calls[0][1])

        # 2. Separate HF_HOME + HF_HUB_CACHE + HUGGINGFACE_HUB_CACHE (never stale colab_runner hf/hub)
        self.assertEqual(len(subproc_calls), 2)
        cohere_sub_env = subproc_calls[0][1]
        diar_sub_env = subproc_calls[1][1]
        self.assertTrue(cohere_sub_env["HF_HOME"].endswith("hf_cohere"))
        self.assertEqual(cohere_sub_env["HF_HUB_CACHE"], str(ctx.cache_dir / "hf_cohere" / "hub"))
        self.assertEqual(cohere_sub_env["HUGGINGFACE_HUB_CACHE"], str(ctx.cache_dir / "hf_cohere" / "hub"))
        self.assertNotIn("TRANSFORMERS_CACHE", cohere_sub_env)
        self.assertEqual(cohere_sub_env["HF_XET_CACHE"], str(ctx.cache_dir / "hf_xet"))
        self.assertTrue(diar_sub_env["HF_HOME"].endswith("hf_diarize"))
        self.assertEqual(diar_sub_env["HF_HUB_CACHE"], str(ctx.cache_dir / "hf_diarize" / "hub"))
        self.assertTrue(all(secret_tok not in str(a) for a in subproc_calls[1][0]))

        # 3. Drive cache bundle audio_cohere_transcribe2 synced & uploaded once on miss
        self.assertEqual(synced, ["audio_cohere_transcribe2"])
        self.assertEqual(uploaded, ["audio_cohere_transcribe2"])

        # 4. Final outputs have [MM:SS] + [SPEAKER_XX] + Arabic sanitizer applied
        md_lines = (ctx.output_dir / "lecture01.transcript.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(
            md_lines,
            [
                "[00:00] [SPEAKER_00] في علم اللغة العربية",
                "[01:05] [SPEAKER_01] سؤال الطالب حول الدلالة",
            ],
        )
        summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("CohereLabs/cohere-transcribe-2.0", summary)
        self.assertIn("audio_cohere_transcribe2", summary)
        self.assertIn("Peak VRAM: `7.42 GB`", summary)
        self.assertNotIn("Whisper", summary)

    def test_cohere_cache_min_size_guard_blocks_tiny_upload_and_heals_corrupt_drive_cache(self) -> None:
        # 1. Tiny (20 KB) cache dir MUST be blocked from uploading to Drive (default 1 GiB guard)
        self.assertEqual(audio_lecture_pipeline.COHERE_CACHE_MIN_BYTES, 1 * 1024 * 1024 * 1024)
        warnings_logged: list[str] = []
        ctx_tiny, synced_tiny, uploaded_tiny = _make_ctx(
            self.tmp_path / "tiny_cache",
            params={"language": "ar", "enable_diarization": False},
            cache_hit=False,
        )
        ctx_tiny.cache_hf_to_drive = True
        ctx_tiny.report_progress = lambda pct, msg, level="info": warnings_logged.append(f"{level}:{msg}")
        (ctx_tiny.input_dir / "clip.mp3").write_bytes(b"fake")

        def fake_subproc_tiny(cmd, **kwargs):
            cfg = json.loads(Path(cmd[3]).read_text(encoding="utf-8"))
            # Write only ~20 KB metadata (reproducing the 0.02 MB bug)
            tiny_dir = Path(cfg["hf_cache_dir"]) / "hub"
            tiny_dir.mkdir(parents=True, exist_ok=True)
            (tiny_dir / "version.txt").write_bytes(b"x" * 20_000)
            Path(cfg["out_json"]).write_text("[]", encoding="utf-8")
            Path(cfg["out_words_json"]).write_text("[]", encoding="utf-8")
            Path(cfg["out_md"]).write_text("", encoding="utf-8")
            Path(cfg["out_srt"]).write_text("", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", return_value=Path(sys.executable)),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(audio_lecture_pipeline.subprocess, "run", side_effect=fake_subproc_tiny),
        ):
            audio_lecture_pipeline.run(ctx_tiny)

        self.assertEqual(synced_tiny, ["audio_cohere_transcribe2"])
        self.assertEqual(uploaded_tiny, [])
        self.assertTrue(any("Skip upload cache" in w and "version.txt" in w for w in warnings_logged))

        # 2. Corrupt 20 KB Drive cache restored as "hit" MUST be invalidated and rebuilt once real weights appear
        warnings_heal: list[str] = []
        uploaded_with_include: list[tuple[str, object]] = []
        ctx_heal, synced_heal, _ = _make_ctx(
            self.tmp_path / "heal_cache",
            params={"language": "ar", "enable_diarization": False},
            cache_hit=True,
        )
        ctx_heal.cache_hf_to_drive = True
        ctx_heal.report_progress = lambda pct, msg, level="info": warnings_heal.append(f"{level}:{msg}")
        (ctx_heal.input_dir / "clip.mp3").write_bytes(b"fake")

        def fake_sync_corrupt(bundle, dst, on_heartbeat=None):
            synced_heal.append(bundle)
            Path(dst).mkdir(parents=True, exist_ok=True)
            (Path(dst) / "junk.txt").write_bytes(b"tiny")
            return True

        def fake_upload_capture(bundle, src, on_heartbeat=None, include_paths=None):
            uploaded_with_include.append((bundle, include_paths))
            return "healed_id"

        ctx_heal.drive_io = SimpleNamespace(
            sync_cache_bundle=fake_sync_corrupt,
            upload_cache_bundle_atomic=fake_upload_capture,
        )

        def fake_subproc_real(cmd, **kwargs):
            cfg = json.loads(Path(cmd[3]).read_text(encoding="utf-8"))
            model_dir = Path(cfg["hf_cache_dir"]) / audio_lecture_pipeline.COHERE_MODEL_HUB_REL
            (model_dir / "blobs").mkdir(parents=True, exist_ok=True)
            (model_dir / "snapshots" / "rev1").mkdir(parents=True, exist_ok=True)
            (model_dir / "blobs" / "blob_safetensors").write_bytes(b"Z" * 8192)
            (model_dir / "snapshots" / "rev1" / "config.json").write_text("{}", encoding="utf-8")
            Path(cfg["out_json"]).write_text("[]", encoding="utf-8")
            Path(cfg["out_words_json"]).write_text("[]", encoding="utf-8")
            Path(cfg["out_md"]).write_text("", encoding="utf-8")
            Path(cfg["out_srt"]).write_text("", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(audio_lecture_pipeline, "COHERE_CACHE_MIN_BYTES", 4096),
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", return_value=Path(sys.executable)),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(audio_lecture_pipeline.subprocess, "run", side_effect=fake_subproc_real),
        ):
            audio_lecture_pipeline.run(ctx_heal)

        self.assertTrue(any("tidak valid/terlalu kecil" in w for w in warnings_heal))
        self.assertEqual(
            uploaded_with_include,
            [("audio_cohere_transcribe2", [audio_lecture_pipeline.COHERE_MODEL_HUB_REL])],
        )

    def test_load_cohere_model_and_processor_passes_explicit_cache_dir_and_driveio_roundtrip(self) -> None:
        # 1. Verify load_cohere_model_and_processor forwards cache_dir to BOTH AutoProcessor and AutoModel
        seen_proc_kwargs = {}
        seen_model_kwargs = {}

        class FakeProc:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                seen_proc_kwargs.update({"model_id": model_id, **kwargs})
                return SimpleNamespace()

        class FakeModel:
            device = "cuda:0"

            def eval(self):
                return self

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                seen_model_kwargs.update({"model_id": model_id, **kwargs})
                return cls()

        fake_transformers = SimpleNamespace(
            AutoProcessor=FakeProc,
            AutoModelForSpeechSeq2Seq=FakeModel,
        )
        fake_torch = SimpleNamespace(
            bfloat16="bf16",
            float16="fp16",
            float32="fp32",
            cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: False),
        )

        target_hub = str(self.tmp_path / "hf_cohere" / "hub")
        cohere_asr_worker.load_cohere_model_and_processor(
            cohere_asr_worker.MODEL_ID,
            fake_transformers,
            fake_torch,
            cache_dir=target_hub,
        )
        self.assertEqual(seen_proc_kwargs.get("cache_dir"), target_hub)
        self.assertEqual(seen_model_kwargs.get("cache_dir"), target_hub)

        # 2. DriveIO _compress_dir + _extract_archive roundtrip keeps blobs/snapshots/refs intact
        import drive_io

        src_cache = self.tmp_path / "src_hf_cohere"
        model_root = src_cache / audio_lecture_pipeline.COHERE_MODEL_HUB_REL
        (model_root / "blobs").mkdir(parents=True)
        (model_root / "snapshots" / "abc123").mkdir(parents=True)
        (model_root / "refs").mkdir(parents=True)
        blob_file = model_root / "blobs" / "deadbeef"
        blob_file.write_bytes(b"SAFETENSORS_PAYLOAD" * 512)
        (model_root / "refs" / "main").write_text("abc123", encoding="utf-8")
        (model_root / "snapshots" / "abc123" / "config.json").write_text('{"model_type":"cohere_asr_v2"}', encoding="utf-8")
        # Also write an unrelated file outside COHERE_MODEL_HUB_REL to verify include_paths excludes it
        (src_cache / "unrelated_junk.bin").write_bytes(b"JUNK" * 100)

        dio = drive_io.DriveIO.__new__(drive_io.DriveIO)
        dio.use_zstd = False
        arch = self.tmp_path / "audio_cohere_transcribe2.tar.gz"
        dio._compress_dir(src_cache, arch, include_paths=[audio_lecture_pipeline.COHERE_MODEL_HUB_REL])

        dst_cache = self.tmp_path / "dst_hf_cohere"
        dio._extract_archive(arch, dst_cache)
        restored_blob = dst_cache / audio_lecture_pipeline.COHERE_MODEL_HUB_REL / "blobs" / "deadbeef"
        self.assertTrue(restored_blob.exists())
        self.assertEqual(restored_blob.read_bytes(), blob_file.read_bytes())
        self.assertTrue((dst_cache / audio_lecture_pipeline.COHERE_MODEL_HUB_REL / "snapshots" / "abc123" / "config.json").exists())
        self.assertFalse((dst_cache / "unrelated_junk.bin").exists())

    def test_param_validation_and_default_diarization_requires_hf_token(self) -> None:
        # Default enable_diarization=True requires HF_TOKEN
        ctx_no_tok, _, _ = _make_ctx(self.tmp_path / "no_tok", params={"language": "ar"}, tokens={})
        with self.assertRaises(RuntimeError):
            audio_lecture_pipeline.run(ctx_no_tok)

        # Unsupported language rejected
        ctx_bad_lang, _, _ = _make_ctx(
            self.tmp_path / "bad_lang",
            params={"language": "id", "enable_diarization": False},
        )
        with self.assertRaises(ValueError):
            audio_lecture_pipeline.run(ctx_bad_lang)

        # Invalid transcript_mode rejected
        ctx_bad_mode, _, _ = _make_ctx(
            self.tmp_path / "bad_mode",
            params={"transcript_mode": "raw", "enable_diarization": False},
        )
        with self.assertRaises(ValueError):
            audio_lecture_pipeline.run(ctx_bad_mode)

        # Explicit language=None -> auto-detect (None), omitted -> "ar"
        self.assertEqual(audio_lecture_pipeline._normalize_language(audio_lecture_pipeline._LANG_UNSET), "ar")
        self.assertIsNone(audio_lecture_pipeline._normalize_language(None))
        self.assertIsNone(audio_lecture_pipeline._normalize_language("auto"))
        self.assertEqual(audio_lecture_pipeline._normalize_language("AR"), "ar")


if __name__ == "__main__":
    unittest.main()
