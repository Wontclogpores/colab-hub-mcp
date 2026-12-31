"""Unit tests for Pyannote v4.x/v3.x speaker diarization fixes across audio_lecture_pipeline and video_audio_worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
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
import video_audio_worker  # noqa: E402


def _make_16k_mono_wav(path: Path, n_samples: int = 1600) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00\xff\x7f" * (n_samples // 2))


def _write_fake_torch(site_dir: Path, cuda_available: bool = True) -> None:
    (site_dir / "torch.py").write_text(
        f"""
class _FakeCuda:
    emptied = False
    @staticmethod
    def is_available():
        return {cuda_available!r}
    @staticmethod
    def empty_cache():
        _FakeCuda.emptied = True

cuda = _FakeCuda()

def device(name):
    return f"device({{name}})"

class FakeTensor:
    def __init__(self, arr):
        self.arr = arr
        self.shape = tuple(arr.shape)
    def unsqueeze(self, dim):
        import numpy as np
        return FakeTensor(np.expand_dims(self.arr, axis=dim))

def from_numpy(arr):
    return FakeTensor(arr)
""",
        encoding="utf-8",
    )


def _write_fake_soundfile(site_dir: Path, mode: str = "stereo") -> None:
    if mode == "missing":
        (site_dir / "soundfile.py").write_text(
            "raise ImportError('simulated missing soundfile')\n",
            encoding="utf-8",
        )
    elif mode == "stereo":
        (site_dir / "soundfile.py").write_text(
            """
import numpy as np

def read(path, dtype="float32"):
    return np.zeros((1600, 2), dtype=np.float32), 16000
""",
            encoding="utf-8",
        )
    else:
        (site_dir / "soundfile.py").write_text(
            """
import numpy as np

def read(path, dtype="float32"):
    return np.zeros((1600,), dtype=np.float32), 16000
""",
            encoding="utf-8",
        )


def _write_fake_pyannote(site_dir: Path, version: str, marker_path: Path) -> None:
    pkg = site_dir / "pyannote"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    if version == "v4":
        (pkg / "audio.py").write_text(
            f"""
import json
from pathlib import Path
from types import SimpleNamespace

MARKER = Path({str(marker_path)!r})

class _Ann:
    def itertracks(self, yield_label=False):
        assert yield_label is True
        return [
            (SimpleNamespace(start=0.0, end=4.126), "A", "SPEAKER_00"),
            (SimpleNamespace(start=4.2, end=9.854), "B", "SPEAKER_01"),
        ]

class _DiarizeOutput:
    def __init__(self):
        self.speaker_diarization = _Ann()

class _Pipe:
    def __init__(self, token):
        self.token = token
        self.moved_to = None
    def to(self, dev):
        self.moved_to = dev
        return self
    def __call__(self, inp):
        info = {{
            "version": "v4",
            "token": self.token,
            "moved_to": self.moved_to,
            "inp_type": type(inp).__name__,
            "sample_rate": inp.get("sample_rate") if isinstance(inp, dict) else None,
            "waveform_shape": list(inp["waveform"].shape) if isinstance(inp, dict) else None,
            "raw_input": inp if isinstance(inp, str) else None,
        }}
        MARKER.write_text(json.dumps(info), encoding="utf-8")
        return _DiarizeOutput()

class Pipeline:
    @classmethod
    def from_pretrained(cls, model_id, *, token=None):
        assert model_id == "pyannote/speaker-diarization-3.1"
        assert token
        return _Pipe(token)
""",
            encoding="utf-8",
        )
    else:
        (pkg / "audio.py").write_text(
            f"""
import json
from pathlib import Path
from types import SimpleNamespace

MARKER = Path({str(marker_path)!r})

class _Ann:
    def itertracks(self, yield_label=False):
        assert yield_label is True
        return [
            (SimpleNamespace(start=0.5, end=3.5), "A", "SPEAKER_00"),
        ]

class _Pipe:
    def __init__(self, token):
        self.token = token
        self.moved_to = None
    def to(self, dev):
        self.moved_to = dev
        return self
    def __call__(self, inp):
        info = {{
            "version": "v3",
            "token": self.token,
            "moved_to": self.moved_to,
            "inp_type": type(inp).__name__,
            "sample_rate": inp.get("sample_rate") if isinstance(inp, dict) else None,
            "waveform_shape": list(inp["waveform"].shape) if isinstance(inp, dict) else None,
            "raw_input": inp if isinstance(inp, str) else None,
        }}
        MARKER.write_text(json.dumps(info), encoding="utf-8")
        return _Ann()

class Pipeline:
    @classmethod
    def from_pretrained(cls, model_id, use_auth_token=None):
        assert model_id == "pyannote/speaker-diarization-3.1"
        assert use_auth_token
        return _Pipe(use_auth_token)
""",
            encoding="utf-8",
        )


def _make_ctx(tmp_dir: Path, params=None, tokens=None):
    input_dir = tmp_dir / "input"
    output_dir = tmp_dir / "output"
    cache_dir = tmp_dir / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        job_id="job_diar_test",
        recipe="audio_lecture_pipeline",
        params=params or {},
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        drive_io=SimpleNamespace(sync_cache_bundle=lambda *a, **k: None),
        tokens=tokens or {},
        checkpoint={},
        cache_hf_to_drive=False,
        save_checkpoint=lambda data: None,
        report_progress=lambda pct, msg, level="info": None,
    )


class TestPyannoteDiarization(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_diarize_worker_script_pyannote_v4_cuda_soundfile_and_diarize_output(self) -> None:
        site_dir = self.tmp_path / "fake_site_v4"
        site_dir.mkdir()
        marker = self.tmp_path / "marker_v4.json"
        wav = self.tmp_path / "lecture_16k.wav"
        out_speakers = self.tmp_path / "lecture.speakers.json"
        _make_16k_mono_wav(wav)
        _write_fake_torch(site_dir, cuda_available=True)
        _write_fake_soundfile(site_dir, mode="stereo")
        _write_fake_pyannote(site_dir, version="v4", marker_path=marker)

        env = dict(os.environ)
        env["PYTHONPATH"] = str(site_dir)
        env["HF_TOKEN"] = "hf_v4_secret_token_abc"

        res = subprocess.run(
            [sys.executable, "-c", audio_lecture_pipeline._DIARIZE_WORKER_SCRIPT, str(wav), str(out_speakers)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
        meta = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], "v4")
        self.assertEqual(meta["token"], "hf_v4_secret_token_abc")
        self.assertEqual(meta["moved_to"], "device(cuda)")
        self.assertEqual(meta["inp_type"], "dict")
        self.assertEqual(meta["sample_rate"], 16000)
        self.assertEqual(meta["waveform_shape"], [1, 1600])

        turns = json.loads(out_speakers.read_text(encoding="utf-8"))
        self.assertEqual(
            turns,
            [
                {"start": 0.0, "end": 4.13, "speaker": "SPEAKER_00"},
                {"start": 4.2, "end": 9.85, "speaker": "SPEAKER_01"},
            ],
        )

    def test_diarize_worker_script_pyannote_v3_fallback_and_wave_fallback_without_soundfile(self) -> None:
        site_dir = self.tmp_path / "fake_site_v3"
        site_dir.mkdir()
        marker = self.tmp_path / "marker_v3.json"
        wav = self.tmp_path / "lecture_16k.wav"
        out_speakers = self.tmp_path / "lecture.speakers.json"
        _make_16k_mono_wav(wav, n_samples=800)
        _write_fake_torch(site_dir, cuda_available=False)
        _write_fake_soundfile(site_dir, mode="missing")
        _write_fake_pyannote(site_dir, version="v3", marker_path=marker)

        env = dict(os.environ)
        env["PYTHONPATH"] = str(site_dir)
        env["HF_TOKEN"] = "hf_v3_secret_token_xyz"

        res = subprocess.run(
            [sys.executable, "-c", audio_lecture_pipeline._DIARIZE_WORKER_SCRIPT, str(wav), str(out_speakers)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
        meta = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(meta["version"], "v3")
        self.assertEqual(meta["token"], "hf_v3_secret_token_xyz")
        self.assertIsNone(meta["moved_to"])
        self.assertEqual(meta["inp_type"], "dict")
        self.assertEqual(meta["sample_rate"], 16000)
        self.assertEqual(meta["waveform_shape"], [1, 800])

        turns = json.loads(out_speakers.read_text(encoding="utf-8"))
        self.assertEqual(turns, [{"start": 0.5, "end": 3.5, "speaker": "SPEAKER_00"}])

    def test_diarize_worker_script_fallback_to_raw_path_when_non_wav(self) -> None:
        site_dir = self.tmp_path / "fake_site_raw"
        site_dir.mkdir()
        marker = self.tmp_path / "marker_raw.json"
        mp3 = self.tmp_path / "lecture.mp3"
        mp3.write_bytes(b"not-a-wav")
        out_speakers = self.tmp_path / "lecture.speakers.json"
        _write_fake_torch(site_dir, cuda_available=False)
        _write_fake_soundfile(site_dir, mode="missing")
        _write_fake_pyannote(site_dir, version="v4", marker_path=marker)

        env = dict(os.environ)
        env["PYTHONPATH"] = str(site_dir)
        env["HF_TOKEN"] = "hf_raw_path_token"

        res = subprocess.run(
            [sys.executable, "-c", audio_lecture_pipeline._DIARIZE_WORKER_SCRIPT, str(mp3), str(out_speakers)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
        meta = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(meta["inp_type"], "str")
        self.assertEqual(meta["raw_input"], str(mp3))

    def test_audio_lecture_pipeline_run_diarize_passes_token_only_via_env_and_merges_outputs(self) -> None:
        secret_tok = "hf_never_in_cli_argv_99999"
        ctx = _make_ctx(
            self.tmp_path / "run_case",
            params={"language": "ar", "diarize": True, "export_srt": True},
            tokens={"hf_token": secret_tok},
        )
        (ctx.input_dir / "dars01.mp3").write_bytes(b"fake-audio")

        seen_pkgs = []
        seen_calls = []

        def fake_venv(recipe, packages=None, constraints_path=None, system_site_packages=True):
            seen_pkgs.extend(packages or [])
            return Path(sys.executable)

        def fake_subproc(cmd, **kwargs):
            seen_calls.append((cmd, kwargs.get("env") or {}))
            if len(seen_calls) == 1:
                # ASR worker call: cmd = [py, "-c", _AUDIO_WORKER_SCRIPT, wav, lang, out_json, out_md, out_srt, out_apkg]
                out_json = Path(cmd[5])
                out_md = Path(cmd[6])
                out_srt = Path(cmd[7])
                segs = [
                    {"start": 0.0, "end": 4.0, "text": "بسم الله الرحمن الرحيم"},
                    {"start": 5.0, "end": 12.0, "text": "ما حكم هذه المسألة؟"},
                    {"start": 20.0, "end": 22.0, "text": "فاصل صامت"},
                ]
                out_json.write_text(json.dumps(segs, ensure_ascii=False, indent=2), encoding="utf-8")
                out_md.write_text("\n".join(f"[{s['start']}s] {s['text']}" for s in segs), encoding="utf-8")
                out_srt.write_text("placeholder", encoding="utf-8")
            else:
                # Diarize worker call: cmd = [py, "-c", _DIARIZE_WORKER_SCRIPT, wav, out_speakers]
                out_speakers = Path(cmd[4])
                turns = [
                    {"start": 0.0, "end": 4.5, "speaker": "SPEAKER_00"},
                    # Fragmented turns for SPEAKER_01 (2.5s + 2.5s = 5.0s) > SPEAKER_00 (2.0s)
                    {"start": 5.0, "end": 7.5, "speaker": "SPEAKER_01"},
                    {"start": 7.5, "end": 9.5, "speaker": "SPEAKER_00"},
                    {"start": 9.5, "end": 12.0, "speaker": "SPEAKER_01"},
                ]
                out_speakers.write_text(json.dumps(turns, ensure_ascii=False, indent=2), encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", side_effect=fake_venv),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(audio_lecture_pipeline.subprocess, "run", side_effect=fake_subproc),
        ):
            audio_lecture_pipeline.run(ctx)

        self.assertIn("pyannote.audio", seen_pkgs)
        self.assertIn("soundfile", seen_pkgs)
        self.assertEqual(len(seen_calls), 2)

        diar_cmd, diar_env = seen_calls[1]
        self.assertNotIn(secret_tok, diar_cmd)
        self.assertTrue(all(secret_tok not in str(arg) for arg in diar_cmd))
        self.assertEqual(diar_env.get("HF_TOKEN"), secret_tok)

        merged_segs = json.loads((ctx.output_dir / "dars01.segments.json").read_text(encoding="utf-8"))
        self.assertEqual(merged_segs[0].get("speaker"), "SPEAKER_00")
        self.assertEqual(merged_segs[1].get("speaker"), "SPEAKER_01")
        self.assertNotIn("speaker", merged_segs[2])

        md_text = (ctx.output_dir / "dars01.transcript.md").read_text(encoding="utf-8")
        self.assertEqual(
            md_text.splitlines(),
            [
                "[0.0s] [SPEAKER_00] بسم الله الرحمن الرحيم",
                "[5.0s] [SPEAKER_01] ما حكم هذه المسألة؟",
                "[20.0s] فاصل صامت",
            ],
        )

        srt_text = (ctx.output_dir / "dars01.srt").read_text(encoding="utf-8")
        self.assertIn("00:00:00,000 --> 00:00:04,000\n[SPEAKER_00] بسم الله الرحمن الرحيم", srt_text)
        self.assertIn("00:00:05,000 --> 00:00:12,000\n[SPEAKER_01] ما حكم هذه المسألة؟", srt_text)
        self.assertIn("00:00:20,000 --> 00:00:22,000\nفاصل صامت", srt_text)

    def test_video_audio_worker_helpers_and_subprocess_end_to_end(self) -> None:
        # 1. load_pyannote_pipeline v4, v3 fallback, and unrelated TypeError propagation
        class V4Pipe:
            @classmethod
            def from_pretrained(cls, model_id, *, token=None):
                return ("v4", model_id, token)

        class V3Pipe:
            @classmethod
            def from_pretrained(cls, model_id, use_auth_token=None):
                return ("v3", model_id, use_auth_token)

        class BrokenPipe:
            @classmethod
            def from_pretrained(cls, model_id, *, token=None):
                raise TypeError("internal yaml config missing field")

        self.assertEqual(
            video_audio_worker.load_pyannote_pipeline("hf_tok", V4Pipe),
            ("v4", "pyannote/speaker-diarization-3.1", "hf_tok"),
        )
        self.assertEqual(
            video_audio_worker.load_pyannote_pipeline("hf_tok", V3Pipe),
            ("v3", "pyannote/speaker-diarization-3.1", "hf_tok"),
        )
        with self.assertRaises(TypeError):
            video_audio_worker.load_pyannote_pipeline("hf_tok", BrokenPipe)

        # 2. extract_diarization_turns supports both DiarizeOutput and Annotation
        class FakeAnn:
            def itertracks(self, yield_label=False):
                return [(SimpleNamespace(start=1.234, end=5.678), "t", "SPEAKER_02")]

        v4_out = SimpleNamespace(speaker_diarization=FakeAnn())
        self.assertEqual(
            video_audio_worker.extract_diarization_turns(v4_out),
            [{"start": 1.23, "end": 5.68, "speaker": "SPEAKER_02"}],
        )
        self.assertEqual(
            video_audio_worker.extract_diarization_turns(FakeAnn()),
            [{"start": 1.23, "end": 5.68, "speaker": "SPEAKER_02"}],
        )

        # 3. Full video_audio_worker.py subprocess using HF_TOKEN env (not cfg) + v4 DiarizeOutput + CUDA
        site_dir = self.tmp_path / "fake_site_vaw"
        site_dir.mkdir()
        marker = self.tmp_path / "marker_vaw.json"
        _write_fake_torch(site_dir, cuda_available=True)
        _write_fake_soundfile(site_dir, mode="mono")
        _write_fake_pyannote(site_dir, version="v4", marker_path=marker)
        (site_dir / "faster_whisper.py").write_text(
            """
from types import SimpleNamespace

class WhisperModel:
    def __init__(self, *args, **kwargs):
        pass
    def transcribe(self, audio_input, language=None, vad_filter=True):
        return [
            SimpleNamespace(start=0.0, end=4.0, text="Assalamu alaikum"),
            SimpleNamespace(start=4.5, end=9.5, text="Wa alaikum salam"),
        ], None
""",
            encoding="utf-8",
        )

        wav = self.tmp_path / "vaw_16k.wav"
        _make_16k_mono_wav(wav)
        out_json = self.tmp_path / "segments.json"
        out_md = self.tmp_path / "transcript.md"
        out_srt = self.tmp_path / "transcript.srt"
        cfg_path = self.tmp_path / "audio_cfg.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "wav_path": str(wav),
                    "language": "ar",
                    "diarize": True,
                    "export_anki": False,
                    "out_json": str(out_json),
                    "out_md": str(out_md),
                    "out_srt": str(out_srt),
                    "out_apkg": None,
                }
            ),
            encoding="utf-8",
        )

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(site_dir), str(REPO_ROOT / "runner")])
        env["HF_TOKEN"] = "hf_vaw_env_secret_777"

        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / "runner" / "workers" / "video_audio_worker.py"), str(cfg_path)],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")
        meta = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(meta["token"], "hf_vaw_env_secret_777")
        self.assertEqual(meta["moved_to"], "device(cuda)")
        self.assertEqual(meta["waveform_shape"], [1, 1600])

        segs = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual([s["speaker"] for s in segs], ["SPEAKER_00", "SPEAKER_01"])
        self.assertIn("[0.0s] [SPEAKER_00] Assalamu alaikum", out_md.read_text(encoding="utf-8"))
        self.assertIn("[SPEAKER_01] Wa alaikum salam", out_srt.read_text(encoding="utf-8"))

    def test_repo_audit_no_bare_use_auth_token_and_no_hf_token_in_video_audio_cfg(self) -> None:
        for base in (REPO_ROOT / "recipes", REPO_ROOT / "runner"):
            for py_file in base.rglob("*.py"):
                text = py_file.read_text(encoding="utf-8")
                if "use_auth_token=" in text:
                    self.assertIn(
                        "token=",
                        text,
                        f"{py_file} uses use_auth_token= without primary token= compatibility path",
                    )
                    self.assertIn(
                        "except TypeError",
                        text,
                        f"{py_file} uses use_auth_token= without TypeError fallback guard",
                    )

        vmi_src = (REPO_ROOT / "recipes" / "video_multimodal_intel.py").read_text(encoding="utf-8")
        self.assertNotIn('"hf_token": ctx.tokens.get("hf_token"', vmi_src)

    def test_run_worker_subprocess_surfaces_redacted_stderr_tail_and_gated_repo_hint(self) -> None:
        noisy_lines = [f"noise_line_{i}" for i in range(1, 30)]
        stderr_body = "\n".join(
            [
                *noisy_lines,
                "huggingface_hub.errors.GatedRepoError: 403 Client Error.",
                "Cannot access gated repo for url https://huggingface.co/pyannote/speaker-diarization-community-1/resolve/main/config.yaml",
                "Token used: hf_SecretLeakToken123456",
            ]
        )

        with mock.patch.object(
            audio_lecture_pipeline.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=1, stdout="", stderr=stderr_body),
        ):
            with self.assertRaises(RuntimeError) as err_ctx:
                audio_lecture_pipeline._run_worker_subprocess(
                    ["python", "-c", "fail"],
                    env={"HF_TOKEN": "hf_SecretLeakToken123456"},
                    stage_label="Pyannote speaker diarization (dars.mp3)",
                )

        msg = str(err_ctx.exception)
        self.assertIn("Pyannote speaker diarization (dars.mp3) gagal (exit 1)", msg)
        self.assertIn("GatedRepoError", msg)
        self.assertIn("https://huggingface.co/pyannote/speaker-diarization-community-1", msg)
        self.assertIn("Petunjuk:", msg)
        self.assertNotIn("hf_SecretLeakToken123456", msg)
        self.assertIn("[REDACTED_HF_TOKEN]", msg)
        # Tail limited to last 20 lines (early noise_line_1 truncated out)
        self.assertNotIn("noise_line_1\n", msg)
        self.assertIn("noise_line_29", msg)

    def test_audio_lecture_pipeline_asr_failure_raises_runtime_error_with_stderr(self) -> None:
        ctx = _make_ctx(
            self.tmp_path / "asr_fail_case",
            params={"language": "ar", "diarize": False, "export_srt": True},
        )
        (ctx.input_dir / "broken.mp3").write_bytes(b"fake")

        with (
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", return_value=Path(sys.executable)),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(
                audio_lecture_pipeline.subprocess,
                "run",
                return_value=SimpleNamespace(
                    returncode=1,
                    stdout="",
                    stderr="RuntimeError: CUDA out of memory. Tried to allocate 4.00 GiB",
                ),
            ),
        ):
            with self.assertRaises(RuntimeError) as err_ctx:
                audio_lecture_pipeline.run(ctx)

        msg = str(err_ctx.exception)
        self.assertIn("Faster-Whisper ASR (broken.mp3) gagal (exit 1)", msg)
        self.assertIn("CUDA out of memory", msg)
        self.assertNotIn("Petunjuk:", msg)

    def test_audio_worker_script_passes_anti_hallucination_kwargs_and_filters_youtube_boilerplate(self) -> None:
        site_dir = self.tmp_path / "fake_site_asr"
        site_dir.mkdir()
        marker = self.tmp_path / "asr_marker.json"
        _write_fake_torch(site_dir, cuda_available=True)
        (site_dir / "faster_whisper.py").write_text(
            f"""
import json
from pathlib import Path
from types import SimpleNamespace

MARKER = Path({str(marker)!r})

class WhisperModel:
    def __init__(self, model_size, device=None, compute_type=None):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type

    def transcribe(self, audio_input, **kwargs):
        MARKER.write_text(
            json.dumps({{
                "model_size": self.model_size,
                "device": self.device,
                "compute_type": self.compute_type,
                "kwargs": kwargs,
            }}, ensure_ascii=False),
            encoding="utf-8",
        )
        return [
            SimpleNamespace(start=0.0, end=5.0, text="إن علم الدلالة يبحث في المعنى اللغوي"),
            SimpleNamespace(start=5.5, end=7.0, text="ترجمة نانسي قنقر"),
            SimpleNamespace(start=7.5, end=9.0, text="نانسي قنقر."),
            SimpleNamespace(start=9.5, end=11.0, text="اشتركوا في القناة!"),
            SimpleNamespace(start=12.0, end=18.0, text="قال الأستاذ في ترجمة هذا المصطلح اللغوي"),
            SimpleNamespace(start=18.5, end=22.0, text="لا تنسوا الاشتراك في الدورة العلمية"),
        ], None
""",
            encoding="utf-8",
        )

        wav = self.tmp_path / "dalalah_16k.wav"
        _make_16k_mono_wav(wav)
        out_json = self.tmp_path / "dalalah.segments.json"
        out_md = self.tmp_path / "dalalah.transcript.md"
        out_srt = self.tmp_path / "dalalah.srt"
        stats_path = self.tmp_path / "asr_stats.json"
        cfg_path = self.tmp_path / "asr_cfg.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "model_size": "large-v3",
                    "initial_prompt": audio_lecture_pipeline.DEFAULT_ARABIC_INITIAL_PROMPT,
                    "beam_size": 7,
                    "condition_on_previous_text": False,
                    "stats_path": str(stats_path),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(site_dir), str(REPO_ROOT / "runner")])
        res = subprocess.run(
            [
                sys.executable,
                "-c",
                audio_lecture_pipeline._AUDIO_WORKER_SCRIPT,
                str(wav),
                "ar",
                str(out_json),
                str(out_md),
                str(out_srt),
                "NONE",
                str(cfg_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}")

        recorded = json.loads(marker.read_text(encoding="utf-8"))
        self.assertEqual(recorded["model_size"], "large-v3")
        kw = recorded["kwargs"]
        self.assertEqual(kw["language"], "ar")
        self.assertEqual(kw["beam_size"], 7)
        self.assertIs(kw["condition_on_previous_text"], False)
        self.assertIs(kw["vad_filter"], True)
        self.assertEqual(
            kw["vad_parameters"],
            {"min_silence_duration_ms": 500, "speech_pad_ms": 300, "threshold": 0.4},
        )
        self.assertEqual(kw["hallucination_silence_threshold"], 2.0)
        self.assertEqual(kw["repetition_penalty"], 1.1)
        self.assertEqual(kw["no_repeat_ngram_size"], 3)
        self.assertEqual(kw["compression_ratio_threshold"], 2.2)
        self.assertEqual(kw["no_speech_threshold"], 0.6)
        self.assertEqual(kw["initial_prompt"], "محاضرة جامعية باللغة العربية الفصحى.")

        segs = json.loads(out_json.read_text(encoding="utf-8"))
        texts = [s["text"] for s in segs]
        self.assertEqual(
            texts,
            [
                "إن علم الدلالة يبحث في المعنى اللغوي",
                "قال الأستاذ في ترجمة هذا المصطلح اللغوي",
                "لا تنسوا الاشتراك في الدورة العلمية",
            ],
        )
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.assertEqual(stats["filtered_hallucinations"], 3)
        self.assertNotIn("نانسي قنقر", out_md.read_text(encoding="utf-8"))
        self.assertNotIn("نانسي قنقر", out_srt.read_text(encoding="utf-8"))

    def test_audio_lecture_pipeline_defaults_validation_and_summary_filtered_count(self) -> None:
        # 1. Invalid model_size and beam_size fail fast
        ctx_bad_model = _make_ctx(self.tmp_path / "bad_m", params={"model_size": "tiny"})
        with self.assertRaises(ValueError):
            audio_lecture_pipeline.run(ctx_bad_model)

        ctx_bad_beam = _make_ctx(self.tmp_path / "bad_b", params={"beam_size": 0})
        with self.assertRaises(ValueError):
            audio_lecture_pipeline.run(ctx_bad_beam)

        # 2. Arabic default prompt + condition_on_previous_text=False + fallback post-filter & summary count
        ctx = _make_ctx(
            self.tmp_path / "ar_defaults",
            params={"language": "ar", "model_size": "large-v3", "export_srt": True},
        )
        (ctx.input_dir / "dalalah.mp3").write_bytes(b"fake")
        captured_cfg = {}

        def fake_subproc(cmd, **kwargs):
            cfg = json.loads(Path(cmd[9]).read_text(encoding="utf-8"))
            captured_cfg.update(cfg)
            out_json = Path(cmd[5])
            out_md = Path(cmd[6])
            out_srt = Path(cmd[7])
            segs = [
                {"start": 0.0, "end": 4.0, "text": "الدرس الأول في علم الدلالة"},
                {"start": 5.0, "end": 6.5, "text": "ترجمة نانسي قنقر"},
                {"start": 7.0, "end": 8.5, "text": "اشتركوا في القناة"},
            ]
            out_json.write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
            out_md.write_text("raw", encoding="utf-8")
            out_srt.write_text("raw", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", return_value=Path(sys.executable)),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(audio_lecture_pipeline.subprocess, "run", side_effect=fake_subproc),
        ):
            audio_lecture_pipeline.run(ctx)

        self.assertEqual(captured_cfg["model_size"], "large-v3")
        self.assertEqual(captured_cfg["initial_prompt"], "محاضرة جامعية باللغة العربية الفصحى.")
        self.assertEqual(captured_cfg["beam_size"], 5)
        self.assertIs(captured_cfg["condition_on_previous_text"], False)

        final_segs = json.loads((ctx.output_dir / "dalalah.segments.json").read_text(encoding="utf-8"))
        self.assertEqual(len(final_segs), 1)
        self.assertEqual(final_segs[0]["text"], "الدرس الأول في علم الدلالة")

        summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("Model: `large-v3`", summary)
        self.assertIn("Condition on previous text: `False`", summary)
        self.assertIn("Whisper Drive cache bundle: `audio_whisper_large_v3`", summary)
        self.assertIn("Filtered Whisper hallucination segments: `2`", summary)

    def test_large_v3_exclusive_normalization_and_drive_cache_sync_upload_behavior(self) -> None:
        legacy_turbo = "large-v3-" + "turbo"
        self.assertEqual(audio_lecture_pipeline._normalize_model_size(None), "large-v3")
        self.assertEqual(audio_lecture_pipeline._normalize_model_size(""), "large-v3")
        self.assertEqual(audio_lecture_pipeline._normalize_model_size("large-v3"), "large-v3")
        self.assertEqual(audio_lecture_pipeline._normalize_model_size(legacy_turbo), "large-v3")
        with self.assertRaises(ValueError):
            audio_lecture_pipeline._normalize_model_size("medium")

        # 1. Cache miss -> syncs audio_whisper_large_v3, then uploads it once after ASR succeeds
        synced_bundles = []
        uploaded_bundles = []

        def make_cached_ctx(subdir: str, cache_hit: bool, params=None):
            ctx = _make_ctx(self.tmp_path / subdir, params=params or {"language": "ar", "model_size": legacy_turbo})
            ctx.cache_hf_to_drive = True

            def fake_sync(bundle, dst):
                synced_bundles.append(bundle)
                Path(dst).mkdir(parents=True, exist_ok=True)
                return cache_hit

            def fake_upload(bundle, src, on_heartbeat=None):
                uploaded_bundles.append(bundle)
                return "file_cache_id"

            ctx.drive_io = SimpleNamespace(
                sync_cache_bundle=fake_sync,
                upload_cache_bundle_atomic=fake_upload,
            )
            (ctx.input_dir / "lecture.mp3").write_bytes(b"fake")
            return ctx

        seen_models = []

        def fake_subproc(cmd, **kwargs):
            cfg = json.loads(Path(cmd[9]).read_text(encoding="utf-8"))
            seen_models.append(cfg["model_size"])
            Path(cmd[5]).write_text("[]", encoding="utf-8")
            Path(cmd[6]).write_text("", encoding="utf-8")
            Path(cmd[7]).write_text("", encoding="utf-8")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        ctx_miss = make_cached_ctx("cache_miss_case", cache_hit=False)
        with (
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", return_value=Path(sys.executable)),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(audio_lecture_pipeline.subprocess, "run", side_effect=fake_subproc),
        ):
            audio_lecture_pipeline.run(ctx_miss)

        self.assertEqual(seen_models[-1], "large-v3")
        self.assertEqual(synced_bundles, ["audio_whisper_large_v3"])
        self.assertEqual(uploaded_bundles, ["audio_whisper_large_v3"])

        # 2. Cache hit -> syncs audio_whisper_large_v3 and skips redundant upload
        synced_bundles.clear()
        uploaded_bundles.clear()
        ctx_hit = make_cached_ctx("cache_hit_case", cache_hit=True, params={"language": "ar"})
        with (
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", return_value=Path(sys.executable)),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(audio_lecture_pipeline.subprocess, "run", side_effect=fake_subproc),
        ):
            audio_lecture_pipeline.run(ctx_hit)

        self.assertEqual(seen_models[-1], "large-v3")
        self.assertEqual(synced_bundles, ["audio_whisper_large_v3"])
        self.assertEqual(uploaded_bundles, [])

    def test_arabic_foreign_script_sanitizer_fixes_hebrew_cjk_cyrillic_and_preserves_latin_digits(self) -> None:
        # Real audit case: Hebrew ה attached at end of Arabic word -> ة
        self.assertEqual(
            audio_lecture_pipeline._sanitize_arabic_foreign_script("في علم اللغה العربية"),
            "في علم اللغة العربية",
        )
        # Medial Hebrew ה inside Arabic word -> ه
        self.assertEqual(
            audio_lecture_pipeline._sanitize_arabic_foreign_script("نستشهد بהا في الدرس"),
            "نستشهد بها في الدرس",
        )
        # Stray CJK & Cyrillic attached to Arabic words are stripped cleanly
        self.assertEqual(
            audio_lecture_pipeline._sanitize_arabic_foreign_script("المعنى的 الدلالыي في النص"),
            "المعنى الدلالي في النص",
        )
        # Digits, punctuation, and standalone Latin/English terms in parentheses/spaces are preserved 100%
        preserved = "في علم الدلالة (Semantics) عام 2024، ندرس pragmatics و syntax بنسبة 100% (١٤٤٧ هـ)!"
        self.assertEqual(
            audio_lecture_pipeline._sanitize_arabic_foreign_script(preserved),
            preserved,
        )

        # Non-Arabic language mode does NOT run Arabic foreign-script sanitizer
        segs_en = [{"start": 0.0, "end": 2.0, "text": "Hebrew letter ה and CJK 的 kept for non-ar"}]
        cleaned_en, mod_en = audio_lecture_pipeline._sanitize_arabic_segments(segs_en, "en")
        self.assertEqual(mod_en, 0)
        self.assertEqual(cleaned_en[0]["text"], segs_en[0]["text"])

        # Arabic mode runs sanitizer on segments
        segs_ar = [{"start": 0.0, "end": 2.0, "text": "قواعد اللغה (Semantics) 2024"}]
        cleaned_ar, mod_ar = audio_lecture_pipeline._sanitize_arabic_segments(segs_ar, "ar")
        self.assertEqual(mod_ar, 1)
        self.assertEqual(cleaned_ar[0]["text"], "قواعد اللغة (Semantics) 2024")


if __name__ == "__main__":
    unittest.main()
