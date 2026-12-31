import json
import sys
import tempfile
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "runner"))
sys.path.insert(0, str(REPO_ROOT / "recipes"))

import bootstrap_hub  # noqa: E402
import download_to_drive  # noqa: E402
import reporting  # noqa: E402
import video_multimodal_intel as vmi  # noqa: E402


def make_ctx(tmp_dir: Path, params=None, tokens=None, checkpoint=None, cache_hf=False):
    input_dir = tmp_dir / "input"
    output_dir = tmp_dir / "output"
    cache_dir = tmp_dir / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    saved_cp = {}
    progress = []

    def save_cp(data):
        saved_cp.clear()
        saved_cp.update(data)

    def rep(pct, msg, level="info"):
        progress.append((pct, msg, level))

    class _FakeDriveIO:
        archive_ext = ".tar.zst"
        drive_folder_ids = {
            "root": "r",
            "corpora": "c",
            "cache": "ca",
            "job_output": "jo",
        }

        def __init__(self):
            self.synced = []
            self.uploaded_caches = []
            self.cache_hits = set()

        def sync_cache_bundle(self, bundle_name, dst_dir):
            self.synced.append((bundle_name, str(dst_dir)))
            if bundle_name in self.cache_hits:
                dst_dir.mkdir(parents=True, exist_ok=True)
                (dst_dir / "cached.bin").write_bytes(b"ok")
                return True
            return False

        def upload_cache_bundle_atomic(self, bundle_name, src_dir):
            self.uploaded_caches.append((bundle_name, str(src_dir)))
            return f"drv_{bundle_name}"

    ctx = SimpleNamespace(
        job_id="job_vmi_test",
        recipe="video_multimodal_intel",
        params=params or {},
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        drive_io=_FakeDriveIO(),
        tokens=tokens or {},
        checkpoint=checkpoint or {},
        cache_hf_to_drive=cache_hf,
        save_checkpoint=save_cp,
        report_progress=rep,
    )
    return ctx, saved_cp, progress


class TestVideoMultimodalIntel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_constraints_files_isolate_sprint1_vision_and_sprint2_omni_packages(self):
        cpath = REPO_ROOT / "recipes" / "constraints" / "video_multimodal_intel.txt"
        self.assertTrue(cpath.exists())
        text = cpath.read_text(encoding="utf-8")
        self.assertIn("surya-ocr", text)
        self.assertIn("bitsandbytes", text)
        self.assertIn("qwen-vl-utils", text)
        self.assertNotIn("qwen-omni-utils", text.lower())

        omni_cpath = REPO_ROOT / "recipes" / "constraints" / "video_multimodal_omni.txt"
        self.assertTrue(omni_cpath.exists())
        omni_text = omni_cpath.read_text(encoding="utf-8")
        self.assertIn("qwen-omni-utils", omni_text)
        self.assertIn("bitsandbytes", omni_text)
        self.assertIn("soundfile", omni_text)
        self.assertNotIn("surya-ocr", omni_text)

    def test_vfr_showinfo_pts_timestamp_parsing(self):
        stderr = "\n".join(
            [
                "[Parsed_showinfo_1 @ 0x55a] n:   0 pts:  12345 pts_time:1.25    pos:   1024 fmt:yuv420p",
                "[Parsed_showinfo_1 @ 0x55a] n:   1 pts: 150000 pts_time: 14.8765 pos:  98212 fmt:yuv420p",
                "frame=    2 fps=0.0 q=-0.0 size=N/A time=00:00:15.00 bitrate=N/A",
                "[Parsed_showinfo_1 @ 0x55a] n:   2 pts: 901000 pts_time:90.1    pos: 400000 fmt:yuv420p",
            ]
        )
        pts = vmi.parse_ffmpeg_showinfo_pts(stderr)
        self.assertEqual(pts, [1.25, 14.877, 90.1])

    def test_deictic_triggers_multilingual_ar_id_en_with_offset(self):
        segments = [
            {"start": 10.0, "end": 14.0, "text": "Silakan lihat grafik pertumbuhan di sebelah kiri."},
            {"start": 25.0, "end": 30.0, "text": "Now look at this chart comparing the two curves."},
            {"start": 40.0, "end": 46.0, "text": "انْظُرْ إِلَى الجَدْوَلِ الصَّرْفِيِّ عَلَى الشَّرِيحَةِ."},
            {"start": 55.0, "end": 60.0, "text": "Kalimat biasa tanpa petunjuk visual apapun."},
            {"start": 99.2, "end": 100.0, "text": "Lihat tabel akhir."},
        ]
        triggers = vmi.extract_deictic_triggers(segments, offset_sec=1.5, video_duration=100.0)
        self.assertEqual(len(triggers), 4)
        self.assertEqual([t["cue_lang"] for t in triggers], ["id", "en", "ar", "id"])
        self.assertEqual(triggers[0]["timestamp_sec"], 11.5)
        self.assertEqual(triggers[1]["timestamp_sec"], 26.5)
        self.assertEqual(triggers[2]["timestamp_sec"], 41.5)
        # Clamped to video duration - 0.1
        self.assertEqual(triggers[3]["timestamp_sec"], 99.9)
        self.assertTrue(all(t["source"] == "deictic" and t["priority"] == 3 for t in triggers))

    def test_three_layer_sampler_dedup_and_priority_cap(self):
        candidates = [
            {"timestamp_sec": 10.0, "source": "heartbeat", "priority": 1, "phash": 0x1111},
            {"timestamp_sec": 10.4, "source": "deictic", "priority": 3, "phash": 0x1111},
            {"timestamp_sec": 20.0, "source": "scene", "priority": 2, "phash": 0xF0F0F0F000000000},
            # Visually duplicate frame at different timestamp (same phash) with lower priority -> dropped
            {"timestamp_sec": 40.0, "source": "heartbeat", "priority": 1, "phash": 0xF0F0F0F000000001},
            {"timestamp_sec": 55.0, "source": "heartbeat", "priority": 1, "phash": 0x0F0F0F0F0F0F0F0F},
            {"timestamp_sec": 70.0, "source": "scene", "priority": 2, "phash": 0xAAAAAAAAAAAAAAAA},
            {"timestamp_sec": 85.0, "source": "deictic", "priority": 3, "phash": 0x5555555555555555},
        ]
        # Cap to 4 -> must keep both deictics (10.4, 85.0) + both scenes (20.0, 70.0), dropping heartbeat 55.0
        selected = vmi.select_and_cap_keyframes(candidates, max_keyframes=4, min_gap_sec=1.0, phash_threshold=4)
        self.assertEqual(len(selected), 4)
        self.assertEqual([s["timestamp_sec"] for s in selected], [10.4, 20.0, 70.0, 85.0])
        self.assertEqual([s["source"] for s in selected], ["deictic", "scene", "scene", "deictic"])

    def test_hybrid_router_routes_text_slides_to_ocr_and_complex_scenes_to_vlm(self):
        # Clean high-contrast slide metrics -> slides_ocr
        self.assertEqual(
            vmi.classify_keyframe_route_from_metrics(
                edge_density=0.14, uniform_bg_ratio=0.68, text_band_score=0.52, has_arabic_cue=True
            ),
            "slides_ocr",
        )
        # Complex natural scene / photo / map metrics -> scene_vlm
        self.assertEqual(
            vmi.classify_keyframe_route_from_metrics(
                edge_density=0.42, uniform_bg_ratio=0.18, text_band_score=0.15, has_arabic_cue=False
            ),
            "scene_vlm",
        )

    def test_pluggable_visual_backend_registry_and_sprint2_dropin_hook(self):
        for mode in ("slides_ocr", "scene_vlm", "hybrid"):
            be = vmi.get_visual_backend(mode)
            self.assertEqual(be.mode_name, mode)
            self.assertEqual(be.venv_name, "venv_vision")
            self.assertEqual(be.constraints_filename, "video_multimodal_intel.txt")

        self.assertFalse(vmi.get_visual_backend("slides_ocr").requires_cuda)
        self.assertTrue(vmi.get_visual_backend("scene_vlm").requires_cuda)
        self.assertTrue(vmi.get_visual_backend("hybrid").requires_cuda)

        # Sprint 2 OmniBackend registered natively with isolated venv & constraints
        omni = vmi.get_visual_backend("omni")
        self.assertEqual(omni.mode_name, "omni")
        self.assertEqual(omni.venv_name, "venv_omni")
        self.assertEqual(omni.constraints_filename, "video_multimodal_omni.txt")
        self.assertTrue(omni.requires_cuda)
        self.assertEqual(omni.get_cache_bundles(), [("vision_qwen25_omni_7b", "qwen25_omni_7b")])
        omni_cfg = omni.build_subprocess_config(
            keyframes=[],
            output_dir=self.tmp_path,
            cache_dir=self.tmp_path,
            params=vmi.normalize_recipe_params({"visual_mode": "omni"}),
            completed_filenames=[],
            video_path=self.tmp_path / "clip.mp4",
        )
        self.assertEqual(omni_cfg["video_path"], str(self.tmp_path / "clip.mp4"))
        self.assertEqual(omni_cfg["clip_window_sec"], 12.0)

        # Verify custom backend extension hook still works cleanly
        class _MockCustomBackend(vmi.VisualBackend):
            mode_name = "custom_test"
            venv_name = "venv_custom"
            constraints_filename = "custom.txt"
            requires_cuda = True

            def get_packages(self, params):
                return ["pillow"]

            def get_cache_bundles(self):
                return []

            def get_worker_script(self):
                return "print('ok')"

        vmi.register_visual_backend("custom_test", _MockCustomBackend)
        try:
            custom = vmi.get_visual_backend("custom_test")
            self.assertEqual(custom.venv_name, "venv_custom")
        finally:
            vmi.VISUAL_BACKEND_REGISTRY.pop("custom_test", None)

    def test_temporal_alignment_enclosing_nearest_standalone_and_yt_chapters(self):
        segments = [
            {"start": 0.0, "end": 12.0, "speaker": "SPEAKER_00", "text": "المقدمة في علم النحو"},
            {"start": 15.0, "end": 28.0, "speaker": "SPEAKER_00", "text": "انظر إلى جدول الإعراب"},
        ]
        visuals = [
            {"timestamp_sec": 5.0, "source": "scene", "backend_used": "slides_ocr", "visible_text": "علم النحو", "rel_path": "keyframes/kf_0001.jpg"},
            {"timestamp_sec": 13.5, "source": "deictic", "backend_used": "scene_vlm", "scene_summary": "Diagram", "rel_path": "keyframes/kf_0002.jpg"},
            {"timestamp_sec": 20.0, "source": "deictic", "backend_used": "slides_ocr", "visible_text": "جدول الإعراب", "rel_path": "keyframes/kf_0003.jpg"},
            {"timestamp_sec": 80.0, "source": "heartbeat", "backend_used": "scene_vlm", "scene_summary": "Outro", "rel_path": "keyframes/kf_0004.jpg"},
        ]
        yt_meta = {
            "title": "شرح الآجرومية",
            "duration": 90.0,
            "chapters": [
                {"title": "المقدمة", "start_time": 0.0, "end_time": 15.0},
                {"title": "باب الإعراب", "start_time": 15.0, "end_time": 90.0},
            ],
            "heatmap": [
                {"start_time": 15.0, "end_time": 25.0, "value": 0.98},
                {"start_time": 0.0, "end_time": 10.0, "value": 0.30},
            ],
        }
        tl = vmi.align_multimodal_timeline(segments, visuals, yt_metadata=yt_meta)
        self.assertEqual(tl["title"], "شرح الآجرومية")
        self.assertEqual(len(tl["chapters"]), 2)
        self.assertEqual(tl["heatmap_peaks"][0]["value"], 0.98)
        self.assertEqual(tl["stats"]["enclosing_count"], 2)
        self.assertEqual(tl["stats"]["standalone_count"], 1)
        # t=5.0 -> segment 0 (enclosing); t=13.5 -> nearest segment 0 or 1 (within 8s)
        self.assertEqual(tl["segments"][0]["visual_events"][0]["alignment"], "enclosing")
        self.assertEqual(tl["segments"][1]["visual_events"][-1]["timestamp_sec"], 20.0)
        self.assertEqual(tl["standalone_visuals"][0]["timestamp_sec"], 80.0)

        md = vmi.render_multimodal_markdown(tl, "lecture.mp4", vmi.normalize_recipe_params({"language": "ar"}))
        self.assertIn("شرح الآجرومية", md)
        self.assertIn("باب الإعراب", md)
        self.assertIn("جدول الإعراب", md)

    def test_utf8_byte_cap_for_arabic_summary_preserves_valid_codepoints(self):
        # Test reporting.truncate_utf8_bytes directly on Arabic text with harakat at every byte boundary
        sample = "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ " * 10
        for limit in range(15, 90):
            res = reporting.truncate_utf8_bytes(sample, max_bytes=limit, suffix="...")
            raw = res.encode("utf-8")
            self.assertLessEqual(len(raw), limit)
            decoded = raw.decode("utf-8", errors="strict")
            self.assertNotIn("\ufffd", decoded)
            prefix = decoded[:-3] if decoded.endswith("...") else decoded
            if prefix:
                self.assertNotIn(unicodedata.category(prefix[-1]), ("Mn", "Mc", "Me"))

        # Test build_summary_for_gemini stays <= 58 KB UTF-8 bytes even with massive Arabic timeline
        out_dir = self.tmp_path / "sum_out"
        out_dir.mkdir()
        (out_dir / "multimodal_full.md").write_text("test", encoding="utf-8")
        huge_segments = [
            {
                "segment_index": i + 1,
                "start": float(i * 5),
                "end": float(i * 5 + 4),
                "text": "الشَّرْحُ المُطَوَّلُ لِكِتَابِ الأَجُرُّومِيَّةِ فِي عِلْمِ النَّحْوِ " * 5,
                "visual_events": [
                    {
                        "timestamp_sec": float(i * 5 + 1),
                        "backend_used": "slides_ocr",
                        "visible_text": "بَابُ الإِعْرَابِ وَعَلَامَاتِهِ " * 5,
                    }
                ],
            }
            for i in range(600)
        ]
        tl = {
            "title": "درس النحو الكامل",
            "chapters": [{"title": f"الفصل {i} — شَرْحٌ طَوِيلٌ", "start_time": i * 30.0, "end_time": (i + 1) * 30.0} for i in range(40)],
            "segments": huge_segments,
            "standalone_visuals": [],
            "stats": {"segment_count": 600, "visual_event_count": 600, "enclosing_count": 600, "standalone_count": 0},
        }
        summary = vmi.build_summary_for_gemini(
            video_name="nahwu.mp4",
            params=vmi.normalize_recipe_params({"language": "ar", "visual_mode": "hybrid"}),
            timeline=tl,
            timings={"cold_start": 12.4, "audio": 35.1, "sampling": 4.2, "visual": 48.0, "align": 1.3},
            cache_status={"audio_whisper_large_v3": "drive", "vision_surya": "local", "vision_qwen25_vl_4bit": "drive"},
            output_dir=out_dir,
            max_bytes=58 * 1024,
        )
        raw_sum = summary.encode("utf-8")
        self.assertLessEqual(len(raw_sum), 58 * 1024)
        self.assertIn("cold_start=12.4s", summary)
        self.assertIn("vision_qwen25_vl_4bit", summary)
        self.assertIn("Chapter Map", summary)

    def test_video_multimodal_intel_two_venv_isolated_pipeline_offline(self):
        ctx, saved_cp, progress = make_ctx(
            self.tmp_path,
            params={
                "language": "ar",
                "visual_mode": "hybrid",
                "sampling_strategy": "smart_hybrid",
                "max_keyframes": 10,
                "denoise": False,
                "diarize": False,
                "tashkeel": False,
                "analysis_focus": "tabel nahwu",
                "export_anki": False,
            },
            cache_hf=True,
        )
        # Seed Stage 1 download_to_drive relay artifacts
        (ctx.input_dir / "lecture.mp4").write_bytes(b"fake-mp4")
        (ctx.input_dir / "manifest.json").write_text(json.dumps({"downloads": [{"url": "https://youtu.be/x"}]}), encoding="utf-8")
        (ctx.input_dir / "yt_metadata.json").write_text(
            json.dumps({"title": "درس النحو", "duration": 40.0, "chapters": [{"title": "مقدمة", "start_time": 0.0, "end_time": 40.0}]}),
            encoding="utf-8",
        )
        ctx.drive_io.cache_hits.add("audio_whisper_large_v3")
        ctx.drive_io.cache_hits.add("vision_surya")

        venv_calls = []

        def fake_ensure_venv(recipe, packages=None, constraints_path=None, system_site_packages=True, venv_root=Path("/tmp/colab_hub_venvs")):
            venv_calls.append((recipe, str(venv_root), constraints_path.name if constraints_path else None))
            return Path(f"/fake/{recipe}/bin/python")

        def fake_subproc(cmd, report_progress, progress_pct, label, env=None, heartbeat_sec=40.0, on_event=None):
            if "ffmpeg" in str(cmd[0]).lower():
                # Create dummy wav file (> 44B WAV header)
                Path(cmd[-1]).write_bytes(b"RIFF" + b"\x00" * 120)
                return []
            if "venv_audio" in str(cmd[0]):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                segs = [{"start": 0.0, "end": 20.0, "text": "انظر إلى الجدول على السبورة"}]
                Path(cfg["out_json"]).write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")
                Path(cfg["out_md"]).write_text("[0.0s] انظر إلى الجدول\n", encoding="utf-8")
                Path(cfg["out_srt"]).write_text("1\n00:00:00,000 --> 00:00:20,000\nانظر إلى الجدول\n", encoding="utf-8")
                return []
            if "venv_vision" in str(cmd[0]):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                evs = [
                    {
                        "index": kf["index"],
                        "timestamp_sec": kf["timestamp_sec"],
                        "source": kf["source"],
                        "filename": kf["filename"],
                        "rel_path": kf["rel_path"],
                        "backend_used": "slides_ocr",
                        "scene_summary": "",
                        "visible_text": "جدول علامات الإعراب",
                        "visual_elements": ["slide_text"],
                    }
                    for kf in cfg["keyframes"]
                ]
                Path(cfg["events_path"]).write_text(json.dumps(evs, ensure_ascii=False), encoding="utf-8")
                if on_event:
                    on_event({"completed_filenames": [kf["filename"] for kf in cfg["keyframes"]]})
                return []
            return []

        def fake_phase2(video_path, segments, output_dir, sampling_strategy, max_keyframes, report_progress):
            kf_dir = output_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)
            fname = "kf_0001_0001500ms.jpg"
            (kf_dir / fname).write_bytes(b"\xff\xd8\xff\xd9")
            idx = [
                {
                    "index": 1,
                    "timestamp_sec": 1.5,
                    "source": "deictic",
                    "priority": 3,
                    "filename": fname,
                    "rel_path": f"keyframes/{fname}",
                    "suggested_route": "slides_ocr",
                }
            ]
            (output_dir / "keyframes_index.json").write_text(json.dumps(idx), encoding="utf-8")
            return idx

        with (
            mock.patch.object(vmi, "ensure_recipe_venv", side_effect=fake_ensure_venv),
            mock.patch.object(vmi, "run_subprocess_with_heartbeat", side_effect=fake_subproc),
            mock.patch.object(vmi, "run_phase2_keyframe_sampling", side_effect=fake_phase2),
            mock.patch.object(vmi, "generate_preview_chart", return_value=None),
        ):
            vmi.run(ctx)

        # Verify 2 isolated venvs under /tmp with separate constraints
        self.assertEqual(venv_calls[0][0], "venv_audio")
        self.assertEqual(venv_calls[0][2], "audio.txt")
        self.assertEqual(venv_calls[1][0], "venv_vision")
        self.assertEqual(venv_calls[1][2], "video_multimodal_intel.txt")

        # Verify all expected Sprint 1 outputs exist
        for fname in (
            "segments.json",
            "transcript.srt",
            "keyframes_index.json",
            "visual_events.json",
            "multimodal_timeline.json",
            "multimodal_full.md",
            "report.pdf",
            "SUMMARY_FOR_GEMINI.md",
        ):
            self.assertTrue((ctx.output_dir / fname).exists(), f"Missing output: {fname}")

        self.assertTrue(saved_cp.get("phase_audio_done"))
        self.assertTrue(saved_cp.get("phase_sampling_done"))
        self.assertTrue(saved_cp.get("phase_visual_done"))
        self.assertTrue(saved_cp.get("phase_align_done"))
        self.assertEqual(saved_cp["cache_status"]["audio_whisper_large_v3"], "drive")
        self.assertEqual(saved_cp["cache_status"]["vision_surya"], "drive")
        self.assertEqual(saved_cp["cache_status"]["vision_qwen25_vl_4bit"], "miss")
        self.assertGreaterEqual(len(progress), 6)

    def test_download_to_drive_h264_720p_defaults_and_yt_metadata_extraction(self):
        # Default video mode -> 720p H.264 MP4 selector
        sel, merge = download_to_drive.build_video_format_selector("best", max_height=720, prefer_h264=True)
        self.assertIn("avc1", sel)
        self.assertIn("height<=720", sel)
        self.assertTrue(merge)

        # Explicit custom quality preserves 100% backward compatibility
        sel2, merge2 = download_to_drive.build_video_format_selector("bestvideo[height<=1080]+bestaudio", max_height=720, prefer_h264=True)
        self.assertEqual(sel2, "bestvideo[height<=1080]+bestaudio")
        self.assertFalse(merge2)

        # End-to-end mocked run writes yt_metadata.json + manifest.json
        ctx, saved_cp, _ = make_ctx(
            self.tmp_path,
            params={
                "urls": ["https://youtu.be/demo123"],
                "mode": "video",
                "max_height": 720,
                "prefer_h264": True,
                "extract_metadata": True,
            },
        )
        fake_dump = json.dumps(
            {
                "id": "demo123",
                "title": "Kajian Nahwu",
                "duration": 600,
                "description": "Ringkasan materi",
                "chapters": [{"title": "Bab 1", "start_time": 0, "end_time": 300}],
                "heatmap": [{"start_time": 120, "end_time": 140, "value": 0.95}],
                "subtitles": {"ar": [], "en": []},
                "automatic_captions": {"id": []},
            }
        )
        seen_cmds = []

        def fake_run(cmd, **kwargs):
            seen_cmds.append(cmd)
            if "--dump-json" in cmd:
                return SimpleNamespace(returncode=0, stdout=fake_dump + "\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(download_to_drive, "ensure_recipe_venv", return_value=Path("/fake/py")),
            mock.patch.object(download_to_drive.subprocess, "run", side_effect=fake_run),
        ):
            download_to_drive.run(ctx)

        yt_meta_path = ctx.output_dir / "yt_metadata.json"
        self.assertTrue(yt_meta_path.exists())
        meta = json.loads(yt_meta_path.read_text(encoding="utf-8"))
        self.assertEqual(meta["title"], "Kajian Nahwu")
        self.assertEqual(meta["duration"], 600)
        self.assertEqual(meta["chapters"][0]["title"], "Bab 1")
        self.assertEqual(meta["heatmap"][0]["value"], 0.95)
        self.assertEqual(meta["subtitles"], ["ar", "en"])
        self.assertEqual(saved_cp["completed_urls"], ["https://youtu.be/demo123"])
        self.assertTrue(any("--merge-output-format" in c for c in seen_cmds))

    def test_video_multimodal_intel_omni_mode_uses_isolated_venv_omni_and_audio_cues(self):
        ctx, saved_cp, _ = make_ctx(
            self.tmp_path,
            params={
                "language": "id",
                "visual_mode": "omni",
                "sampling_strategy": "smart_hybrid",
                "max_keyframes": 8,
                "analysis_focus": "pacing visual dan intonasi narator",
            },
            cache_hf=True,
        )
        (ctx.input_dir / "ref_video.mp4").write_bytes(b"fake-mp4")
        ctx.drive_io.cache_hits.add("audio_whisper_large_v3")
        ctx.drive_io.cache_hits.add("vision_qwen25_omni_7b")

        venv_calls = []

        def fake_ensure_venv(recipe, packages=None, constraints_path=None, system_site_packages=True, venv_root=Path("/tmp/colab_hub_venvs")):
            venv_calls.append((recipe, str(venv_root), constraints_path.name if constraints_path else None))
            return Path(f"/fake/{recipe}/bin/python")

        def fake_subproc(cmd, report_progress, progress_pct, label, env=None, heartbeat_sec=40.0, on_event=None):
            if "ffmpeg" in str(cmd[0]).lower():
                Path(cmd[-1]).write_bytes(b"RIFF" + b"\x00" * 120)
                return []
            if "venv_audio" in str(cmd[0]):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                segs = [{"start": 0.0, "end": 15.0, "text": "Lihat grafik lonjakan pada layar"}]
                Path(cfg["out_json"]).write_text(json.dumps(segs), encoding="utf-8")
                Path(cfg["out_md"]).write_text("[0.0s] Lihat grafik\n", encoding="utf-8")
                Path(cfg["out_srt"]).write_text("1\n00:00:00,000 --> 00:00:15,000\nLihat grafik\n", encoding="utf-8")
                return []
            if "venv_omni" in str(cmd[0]):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                self.assertTrue(cfg["video_path"].endswith("ref_video.mp4"))
                evs = [
                    {
                        "index": kf["index"],
                        "timestamp_sec": kf["timestamp_sec"],
                        "source": kf["source"],
                        "filename": kf["filename"],
                        "rel_path": kf["rel_path"],
                        "backend_used": "omni",
                        "scene_summary": "Transisi cepat menuju grafik tren",
                        "visible_text": "Growth +42%",
                        "audio_cues": "Nada antusias + musik latar naik",
                        "visual_elements": ["chart", "fast_cut"],
                    }
                    for kf in cfg["keyframes"]
                ]
                Path(cfg["events_path"]).write_text(json.dumps(evs, ensure_ascii=False), encoding="utf-8")
                return []
            return []

        def fake_phase2(video_path, segments, output_dir, sampling_strategy, max_keyframes, report_progress):
            kf_dir = output_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)
            fname = "kf_0001_0001500ms.jpg"
            (kf_dir / fname).write_bytes(b"\xff\xd8\xff\xd9")
            idx = [{"index": 1, "timestamp_sec": 1.5, "source": "deictic", "priority": 3, "filename": fname, "rel_path": f"keyframes/{fname}"}]
            (output_dir / "keyframes_index.json").write_text(json.dumps(idx), encoding="utf-8")
            return idx

        with (
            mock.patch.object(vmi, "ensure_recipe_venv", side_effect=fake_ensure_venv),
            mock.patch.object(vmi, "run_subprocess_with_heartbeat", side_effect=fake_subproc),
            mock.patch.object(vmi, "run_phase2_keyframe_sampling", side_effect=fake_phase2),
            mock.patch.object(vmi, "generate_preview_chart", return_value=None),
        ):
            vmi.run(ctx)

        self.assertEqual(venv_calls[0][0], "venv_audio")
        self.assertEqual(venv_calls[0][2], "audio.txt")
        self.assertEqual(venv_calls[1][0], "venv_omni")
        self.assertEqual(venv_calls[1][2], "video_multimodal_omni.txt")
        full_md = (ctx.output_dir / "multimodal_full.md").read_text(encoding="utf-8")
        self.assertIn("Audio cues: Nada antusias + musik latar naik", full_md)
        self.assertEqual(saved_cp["cache_status"]["vision_qwen25_omni_7b"], "drive")

    def test_stage_bundle_cache_dir_isolates_multi_bundle_hf_weights(self):
        hf_root = self.tmp_path / "hf_mixed"
        (hf_root / "hub" / "models--vikp--surya_det3").mkdir(parents=True)
        (hf_root / "hub" / "models--vikp--surya_det3" / "surya.bin").write_bytes(b"surya")
        (hf_root / "hub" / "models--unsloth--Qwen2.5-VL-7B-Instruct-bnb-4bit").mkdir(parents=True)
        (hf_root / "hub" / "models--unsloth--Qwen2.5-VL-7B-Instruct-bnb-4bit" / "vl.bin").write_bytes(b"vl")
        (hf_root / "hub" / "models--Qwen--Qwen2.5-Omni-7B").mkdir(parents=True)
        (hf_root / "hub" / "models--Qwen--Qwen2.5-Omni-7B" / "omni.bin").write_bytes(b"omni")

        staging = self.tmp_path / "staging"
        s_surya = vmi.stage_bundle_cache_dir("vision_surya", hf_root, staging)
        s_vl = vmi.stage_bundle_cache_dir("vision_qwen25_vl_4bit", hf_root, staging)
        s_omni = vmi.stage_bundle_cache_dir("vision_qwen25_omni_7b", hf_root, staging)

        self.assertIsNotNone(s_surya)
        self.assertEqual([p.name for p in (s_surya / "hub").iterdir()], ["models--vikp--surya_det3"])
        self.assertEqual([p.name for p in (s_vl / "hub").iterdir()], ["models--unsloth--Qwen2.5-VL-7B-Instruct-bnb-4bit"])
        self.assertEqual([p.name for p in (s_omni / "hub").iterdir()], ["models--Qwen--Qwen2.5-Omni-7B"])

    def test_video_omni_worker_bypasses_audioread_librosa_and_decodes_16k_wav_safely(self):
        import wave

        sys.path.insert(0, str(REPO_ROOT / "runner" / "workers"))
        import video_omni_worker  # noqa: E402

        src = (REPO_ROOT / "runner" / "workers" / "video_omni_worker.py").read_text(encoding="utf-8")
        # Must NOT call process_mm_info (which passes audioread.FFmpegAudioFile into librosa.load -> soundfile TypeError)
        self.assertNotIn("process_mm_info", src)
        self.assertIn("process_vision_info", src)
        self.assertIn("load_wav_16k_float32", src)

        # Empty / missing WAV returns None gracefully (no numpy required for missing/header-only file)
        self.assertIsNone(video_omni_worker.load_wav_16k_float32(self.tmp_path / "missing.wav"))
        hdr_only = self.tmp_path / "empty.wav"
        hdr_only.write_bytes(b"0" * 44)
        self.assertIsNone(video_omni_worker.load_wav_16k_float32(hdr_only))

        # Valid 16kHz mono PCM16 WAV decodes when numpy is available
        wav_p = self.tmp_path / "valid_16k.wav"
        with wave.open(str(wav_p), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x10" * 320)
        try:
            import numpy as _np  # noqa: F401

            arr = video_omni_worker.load_wav_16k_float32(wav_p)
            self.assertIsNotNone(arr)
            self.assertEqual(arr.shape, (320,))
        except ImportError:
            pass

    def test_silent_video_without_audio_stream_still_completes_visual_and_summary_highlights(self):
        ctx, saved_cp, progress = make_ctx(
            self.tmp_path,
            params={"language": "en", "visual_mode": "slides_ocr", "sampling_strategy": "interval", "max_keyframes": 5},
            cache_hf=False,
        )
        (ctx.input_dir / "silent_slides.mp4").write_bytes(b"fake-silent-mp4")

        def fake_subproc(cmd, report_progress, progress_pct, label, env=None, heartbeat_sec=40.0, on_event=None):
            if "ffmpeg" in str(cmd[0]).lower():
                raise RuntimeError("Output file #0 does not contain any stream")
            if "venv_vision" in str(cmd[0]):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                evs = [
                    {
                        "index": 1,
                        "timestamp_sec": 2.0,
                        "source": "heartbeat",
                        "filename": "kf_0001_0002000ms.jpg",
                        "rel_path": "keyframes/kf_0001_0002000ms.jpg",
                        "backend_used": "slides_ocr",
                        "scene_summary": "",
                        "visible_text": "Architecture Diagram: Zero Audio Needed",
                        "visual_elements": ["slide_text"],
                    }
                ]
                Path(cfg["events_path"]).write_text(json.dumps(evs), encoding="utf-8")
                return []
            return []

        def fake_phase2(video_path, segments, output_dir, sampling_strategy, max_keyframes, report_progress):
            kf_dir = output_dir / "keyframes"
            kf_dir.mkdir(parents=True, exist_ok=True)
            fname = "kf_0001_0002000ms.jpg"
            (kf_dir / fname).write_bytes(b"\xff\xd8\xff\xd9")
            idx = [{"index": 1, "timestamp_sec": 2.0, "source": "heartbeat", "priority": 1, "filename": fname, "rel_path": f"keyframes/{fname}"}]
            (output_dir / "keyframes_index.json").write_text(json.dumps(idx), encoding="utf-8")
            return idx

        with (
            mock.patch.object(vmi, "ensure_recipe_venv", return_value=Path("/fake/venv_vision/bin/python")),
            mock.patch.object(vmi, "run_subprocess_with_heartbeat", side_effect=fake_subproc),
            mock.patch.object(vmi, "run_phase2_keyframe_sampling", side_effect=fake_phase2),
            mock.patch.object(vmi, "generate_preview_chart", return_value=None),
        ):
            vmi.run(ctx)

        self.assertEqual(json.loads((ctx.output_dir / "segments.json").read_text(encoding="utf-8")), [])
        summary = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
        self.assertIn("Architecture Diagram: Zero Audio Needed", summary)
        self.assertTrue(any(level == "warn" and "trek audio" in msg for _, msg, level in progress))
        self.assertTrue(saved_cp.get("phase_align_done"))

    def test_run_subprocess_with_heartbeat_aborts_immediately_on_job_revoked(self):
        import time
        from drive_io import JobRevokedError

        def revoked_report(pct, msg, level="info"):
            raise JobRevokedError("401 cancelled by user")

        t0 = time.monotonic()
        with self.assertRaises(JobRevokedError):
            vmi.run_subprocess_with_heartbeat(
                [sys.executable, "-c", "import time; time.sleep(20)"],
                report_progress=revoked_report,
                progress_pct=50,
                label="Stress Cancel Test",
                heartbeat_sec=0.5,
            )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 4.0)

    def test_bootstrap_hub_warms_surya_and_qwen25_vl_4bit_tar_zst_caches(self):
        ctx, _, _ = make_ctx(
            self.tmp_path,
            params={"warm_caches": ["surya", "qwen25_vl_4bit", "qwen25_omni_7b"], "fetch_openiti_meta": False},
        )
        # Simulate surya already cached on Drive, qwen25_vl_4bit & qwen25_omni_7b need warming + atomic upload
        ctx.drive_io.cache_hits.add("vision_surya")
        warmed_calls = []

        def fake_warm_hf(cache_name, repo_ids, target_dir, hf_token=""):
            warmed_calls.append((cache_name, list(repo_ids)))
            (target_dir / "hub").mkdir(parents=True, exist_ok=True)
            (target_dir / "hub" / "weights.safetensors").write_bytes(b"weights")

        with mock.patch.object(bootstrap_hub, "_warm_hf_repos", side_effect=fake_warm_hf):
            bootstrap_hub.run(ctx)

        report = json.loads((ctx.output_dir / "bootstrap_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["warmed_caches"], ["surya", "qwen25_vl_4bit", "qwen25_omni_7b"])
        self.assertEqual(report["cache_details"]["surya"]["status"], "already_cached")
        self.assertEqual(report["cache_details"]["surya"]["bundle"], "vision_surya.tar.zst")
        self.assertEqual(report["cache_details"]["qwen25_vl_4bit"]["status"], "warmed_and_uploaded")
        self.assertEqual(report["cache_details"]["qwen25_vl_4bit"]["bundle"], "vision_qwen25_vl_4bit.tar.zst")
        self.assertEqual(report["cache_details"]["qwen25_omni_7b"]["status"], "warmed_and_uploaded")
        self.assertEqual(report["cache_details"]["qwen25_omni_7b"]["bundle"], "vision_qwen25_omni_7b.tar.zst")
        self.assertEqual(len(warmed_calls), 2)
        self.assertEqual([c[0] for c in warmed_calls], ["qwen25_vl_4bit", "qwen25_omni_7b"])
        self.assertEqual([u[0] for u in ctx.drive_io.uploaded_caches], ["vision_qwen25_vl_4bit", "vision_qwen25_omni_7b"])

    def test_a1_cross_vm_checkpoint_resume_skips_venv_and_cache_when_all_keyframes_done(self):
        ctx, saved_cp, progress = make_ctx(
            self.tmp_path,
            params={
                "language": "en",
                "visual_mode": "hybrid",
                "sampling_strategy": "smart_hybrid",
                "max_keyframes": 10,
            },
            checkpoint={
                "phase_audio_done": True,
                "phase_sampling_done": True,
                "phase_visual_done": False,
                "completed_keyframes": ["kf_0001_0001500ms.jpg"],
            },
            cache_hf=True,
        )
        (ctx.input_dir / "lecture.mp4").write_bytes(b"fake-mp4")

        # Simulate fresh VM: local output_dir is empty, but Drive job_output holds checkpoint artifacts
        remote_files = {
            "segments.json": json.dumps([{"start": 0.0, "end": 12.0, "text": "Look at the chart"}]).encode("utf-8"),
            "transcript.md": b"[0.0s] Look at the chart\n",
            "transcript.srt": b"1\n00:00:00,000 --> 00:00:12,000\nLook at the chart\n",
            "keyframes_index.json": json.dumps(
                [
                    {
                        "index": 1,
                        "timestamp_sec": 1.5,
                        "source": "deictic",
                        "priority": 3,
                        "filename": "kf_0001_0001500ms.jpg",
                        "rel_path": "keyframes/kf_0001_0001500ms.jpg",
                        "suggested_route": "scene_vlm",
                    }
                ]
            ).encode("utf-8"),
            "visual_events.json": json.dumps(
                [
                    {
                        "index": 1,
                        "timestamp_sec": 1.5,
                        "source": "deictic",
                        "filename": "kf_0001_0001500ms.jpg",
                        "rel_path": "keyframes/kf_0001_0001500ms.jpg",
                        "backend_used": "scene_vlm",
                        "scene_summary": "A line chart showing growth.",
                        "visible_text": "Q1-Q4 Revenue",
                        "visual_elements": ["chart"],
                    }
                ]
            ).encode("utf-8"),
        }

        def fake_list_files(parent_id, name_equals=None, page_size=50):
            if parent_id == "jo" and name_equals in remote_files:
                return [{"id": f"id_{name_equals}", "name": name_equals}]
            return []

        def fake_download_file(file_id, dst_path):
            name = file_id.replace("id_", "", 1)
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(remote_files[name])
            return dst_path

        ctx.drive_io.list_files = fake_list_files
        ctx.drive_io.download_file = fake_download_file

        extracted_frames = []

        def fake_extract_frame(vp, ts, dst):
            extracted_frames.append((ts, dst.name))
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"\xff\xd8\xff\xd9")
            return True

        with (
            mock.patch.object(vmi, "ensure_recipe_venv") as mock_venv,
            mock.patch.object(vmi, "run_subprocess_with_heartbeat") as mock_subproc,
            mock.patch.object(vmi, "extract_single_frame", side_effect=fake_extract_frame),
            mock.patch.object(vmi, "generate_preview_chart", return_value=None),
        ):
            vmi.run(ctx)

        # CRITICAL A1 acceptance criteria: zero venv builds, zero subprocesses, zero multi-GB cache syncs!
        mock_venv.assert_not_called()
        mock_subproc.assert_not_called()
        self.assertEqual(ctx.drive_io.synced, [])
        self.assertEqual(extracted_frames, [(1.5, "kf_0001_0001500ms.jpg")])
        self.assertTrue(saved_cp.get("phase_visual_done"))
        self.assertTrue(saved_cp.get("phase_align_done"))
        self.assertTrue((ctx.output_dir / "multimodal_timeline.json").exists())
        self.assertTrue((ctx.output_dir / "SUMMARY_FOR_GEMINI.md").exists())

    def test_a2_uv_env_cuda_ld_library_path_and_sibling_recipes(self):
        import audio_lecture_pipeline
        import ocr_pdf_to_drive
        import uv_env

        # 1. Verify build_cuda_ld_library_path in runner/uv_env.py
        venv_root = self.tmp_path / "venv_test"
        py_bin = venv_root / "bin" / "python"
        py_bin.parent.mkdir(parents=True)
        py_bin.write_text("", encoding="utf-8")
        cublas_lib = venv_root / "lib" / "python3.13" / "site-packages" / "nvidia" / "cublas" / "lib"
        cudnn_lib = venv_root / "lib" / "python3.13" / "site-packages" / "nvidia" / "cudnn" / "lib"
        cublas_lib.mkdir(parents=True)
        cudnn_lib.mkdir(parents=True)

        ld = uv_env.build_cuda_ld_library_path(py_bin, {"LD_LIBRARY_PATH": "/custom/lib"})
        parts = ld.split(uv_env.os.pathsep)
        self.assertIn(str(cublas_lib), parts)
        self.assertIn(str(cudnn_lib), parts)
        self.assertIn("/custom/lib", parts)
        # Ensure video_multimodal_intel uses uv_env directly (no local duplicate)
        self.assertFalse(hasattr(vmi, "_build_cuda_ld_library_path"))

        # 2. Verify audio_lecture_pipeline prepares isolated Cohere ASR venv, sets LD_LIBRARY_PATH, and uses cohere_asr_worker
        ctx_a, _, _ = make_ctx(
            self.tmp_path / "audio_case",
            params={"language": "auto", "enable_diarization": False, "export_srt": True},
        )
        (ctx_a.input_dir / "lecture.mp3").write_bytes(b"fake-mp3")
        seen_audio_pkgs = []
        seen_audio_envs = []

        def fake_audio_venv(
            recipe,
            packages=None,
            constraints_path=None,
            system_site_packages=True,
            venv_root=Path("/tmp/colab_hub_venvs"),
            **kwargs,
        ):
            seen_audio_pkgs.extend(packages or [])
            return py_bin

        def fake_audio_subproc(cmd, **kwargs):
            seen_audio_envs.append(kwargs.get("env") or {})
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(audio_lecture_pipeline, "ensure_recipe_venv", side_effect=fake_audio_venv),
            mock.patch.object(audio_lecture_pipeline, "_prepare_16k_mono_wav", side_effect=lambda src, td: src),
            mock.patch.object(audio_lecture_pipeline.subprocess, "run", side_effect=fake_audio_subproc),
        ):
            audio_lecture_pipeline.run(ctx_a)

        self.assertTrue(any("transformers[torch,audio]>=5.27.0" in p for p in seen_audio_pkgs))
        self.assertTrue(any(str(cublas_lib) in e.get("LD_LIBRARY_PATH", "") for e in seen_audio_envs))
        self.assertEqual(audio_lecture_pipeline.ASR_MODEL_ID, "CohereLabs/cohere-transcribe-2.0")

        # 3. Verify ocr_pdf_to_drive uses Surya FoundationPredictor + inspect.signature adaptor and sets MODEL_CACHE_DIR
        ctx_o, _, _ = make_ctx(self.tmp_path / "ocr_case", params={"engine": "surya", "languages": ["ar", "en"]})
        (ctx_o.input_dir / "kitab.pdf").write_bytes(b"%PDF-1.4")
        seen_ocr_cmds = []
        seen_ocr_envs = []

        def fake_ocr_subproc(cmd, **kwargs):
            seen_ocr_cmds.append(cmd)
            seen_ocr_envs.append(kwargs.get("env") or {})
            return SimpleNamespace(returncode=0, stdout="", stderr="")

        with (
            mock.patch.object(ocr_pdf_to_drive, "ensure_recipe_venv", return_value=py_bin),
            mock.patch.object(ocr_pdf_to_drive.subprocess, "run", side_effect=fake_ocr_subproc),
        ):
            ocr_pdf_to_drive.run(ctx_o)

        self.assertEqual(len(seen_ocr_cmds), 1)
        self.assertNotIn("surya.scripts.ocr_text", seen_ocr_cmds[0])
        self.assertIn("FoundationPredictor", ocr_pdf_to_drive._SURYA_OCR_WORKER_SCRIPT)
        self.assertIn("inspect.signature", ocr_pdf_to_drive._SURYA_OCR_WORKER_SCRIPT)
        self.assertIn("det_predictor", ocr_pdf_to_drive._SURYA_OCR_WORKER_SCRIPT)
        self.assertIn("pypdfium2", ocr_pdf_to_drive._SURYA_OCR_WORKER_SCRIPT)
        self.assertTrue(seen_ocr_envs[0].get("MODEL_CACHE_DIR", "").endswith("surya_models"))

    def test_a3_narrow_cuda_shared_lib_fallback_allows_cublas_and_blocks_oom(self):
        import uv_env

        # Missing shared libraries -> allowed to fall back to CPU int8
        self.assertTrue(uv_env.is_cuda_shared_lib_error(RuntimeError("Library libcublas.so.12 is not found")))
        self.assertTrue(uv_env.is_cuda_shared_lib_error(RuntimeError("libcudnn_ops.so.9: cannot open shared object file")))
        self.assertTrue(uv_env.is_cuda_shared_lib_error(RuntimeError("CUBLAS_STATUS_NOT_INITIALIZED")))
        self.assertTrue(uv_env.is_cuda_shared_lib_error(RuntimeError("CUDNN_STATUS_EXECUTION_FAILED")))

        # Fatal GPU errors (OOM / device-side assert) -> MUST fail-fast (raise), never fall back to CPU
        self.assertFalse(uv_env.is_cuda_shared_lib_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")))
        self.assertFalse(uv_env.is_cuda_shared_lib_error(RuntimeError("RuntimeError: OOM on cuda:0")))
        self.assertFalse(uv_env.is_cuda_shared_lib_error(RuntimeError("CUDA error: device-side assert triggered")))
        self.assertFalse(uv_env.is_cuda_shared_lib_error(RuntimeError("libcublas out of memory")))

    def test_a4_gpu_cache_size_cap_skips_large_bundle_and_surya_warmup_uses_model_cache_dir(self):
        ctx, _, progress = make_ctx(self.tmp_path / "a4_case", cache_hf=True)
        staged_dir = self.tmp_path / "staged_big"
        staged_dir.mkdir()
        (staged_dir / "weights.safetensors").write_bytes(b"0" * 2048)

        # 1. Exceeding threshold -> skipped with status 'miss_skipped_large_on_gpu' and recommendation in summary
        cache_status = {"vision_qwen25_vl_4bit": "miss"}
        uploaded = vmi._upload_cache_bundle_safe(
            ctx,
            bundle_name="vision_qwen25_vl_4bit",
            src_dir=staged_dir,
            progress_pct=85,
            cache_status=cache_status,
            allow_large=False,
            max_auto_bytes=1024,
        )
        self.assertFalse(uploaded)
        self.assertEqual(cache_status["vision_qwen25_vl_4bit"], "miss_skipped_large_on_gpu")
        self.assertEqual(ctx.drive_io.uploaded_caches, [])

        summary = vmi.build_summary_for_gemini(
            video_name="demo.mp4",
            params=vmi.normalize_recipe_params({"visual_mode": "hybrid"}),
            timeline={"segments": [], "standalone_visuals": [], "chapters": [], "stats": {"segment_count": 0, "visual_event_count": 0, "enclosing_count": 0, "standalone_count": 0}},
            timings={},
            cache_status=cache_status,
            output_dir=ctx.output_dir,
        )
        self.assertIn("bootstrap_hub", summary)
        self.assertIn("qwen25_vl_4bit", summary)
        self.assertIn("0.08 CU/jam", summary)

        # 2. Override allow_large=True (or small cache <= threshold) -> uploads with heartbeat support
        hb_msgs = []

        def fake_upload_with_hb(bundle_name, src_dir, on_heartbeat=None, heartbeat_interval_sec=40.0):
            if on_heartbeat:
                on_heartbeat(f"hb:{bundle_name}")
            ctx.drive_io.uploaded_caches.append((bundle_name, str(src_dir)))
            return "drv_ok"

        ctx.drive_io.upload_cache_bundle_atomic = fake_upload_with_hb
        cache_status2 = {"vision_surya": "miss"}
        uploaded2 = vmi._upload_cache_bundle_safe(
            ctx,
            bundle_name="vision_surya",
            src_dir=staged_dir,
            progress_pct=85,
            cache_status=cache_status2,
            allow_large=False,
            max_auto_bytes=4096,
        )
        self.assertTrue(uploaded2)
        self.assertTrue(any("hb:vision_surya" in msg for _, msg, _ in progress))

        # 3. Verify Surya staging supports surya_models/ (MODEL_CACHE_DIR) and bootstrap_hub calls _warm_surya_models
        hf_surya = self.tmp_path / "hf_surya_new"
        (hf_surya / "surya_models" / "text_recognition").mkdir(parents=True)
        (hf_surya / "surya_models" / "text_recognition" / "model.safetensors").write_bytes(b"surya17")
        staged_surya = vmi.stage_bundle_cache_dir("vision_surya", hf_surya, self.tmp_path / "stg_surya")
        self.assertIsNotNone(staged_surya)
        self.assertTrue((staged_surya / "surya_models" / "text_recognition" / "model.safetensors").exists())

        ctx_b, _, _ = make_ctx(self.tmp_path / "a4_boot", params={"warm_caches": ["surya"]})
        surya_warm_calls = []
        with mock.patch.object(bootstrap_hub, "_warm_surya_models", side_effect=lambda k, d, hf_token="": surya_warm_calls.append((k, d))):
            bootstrap_hub.run(ctx_b)
        self.assertEqual(len(surya_warm_calls), 1)
        self.assertEqual(surya_warm_calls[0][0], "surya")
        self.assertEqual(bootstrap_hub.WARM_CACHE_SPECS["surya"]["kind"], "surya_datalab")

    def test_a5_deictic_cooldown_window_and_vlm_omni_language_directive(self):
        # 1. Rapid Arabic/Indonesian deictic cues every 2-3s must be throttled by 6.0s cooldown
        rapid_segments = [
            {"start": 10.0, "end": 12.0, "text": "انظر إلى هذا الشكل"},
            {"start": 12.5, "end": 14.0, "text": "انظر مرة أخرى إلى الجدول"},
            {"start": 15.0, "end": 16.5, "text": "الشكل هنا واضح جدا"},
            {"start": 16.2, "end": 18.0, "text": "لاحظ الجدول الجديد"},  # +6.2s from first -> allowed!
            {"start": 19.0, "end": 21.0, "text": "lihat grafik lagi"},  # +2.8s from previous -> suppressed!
            {"start": 23.0, "end": 25.0, "text": "lihat slide berikutnya"},  # +6.8s from previous -> allowed!
        ]
        triggers = vmi.extract_deictic_triggers(rapid_segments, offset_sec=1.5, cooldown_sec=6.0)
        self.assertEqual([t["timestamp_sec"] for t in triggers], [11.5, 17.7, 24.5])

        # 2. Language directives injected cleanly into VLM and Omni prompts while keeping visible_text verbatim
        en_vlm = vmi.build_visual_prompt("en", analysis_focus="diagrams", omni=False)
        self.assertIn("strictly in English", en_vlm)
        self.assertIn("verbatim", en_vlm.lower())
        self.assertNotIn("Analisis frame video", en_vlm)

        id_omni = vmi.build_visual_prompt("id", analysis_focus="intonasi", omni=True)
        self.assertIn("Bahasa Indonesia", id_omni)
        self.assertIn("audio_cues", id_omni)
        self.assertIn("verbatim", id_omni.lower())

        ar_vlm = vmi.build_visual_prompt("ar", omni=False)
        self.assertIn("Arabic", ar_vlm)
        self.assertIn("verbatim", ar_vlm.lower())

        # Verify VisualBackend.build_subprocess_config passes visual_prompt for both hybrid and omni
        hybrid_cfg = vmi.get_visual_backend("hybrid").build_subprocess_config(
            keyframes=[],
            output_dir=self.tmp_path,
            cache_dir=self.tmp_path,
            params=vmi.normalize_recipe_params({"language": "en", "visual_mode": "hybrid"}),
            completed_filenames=[],
        )
        omni_cfg = vmi.get_visual_backend("omni").build_subprocess_config(
            keyframes=[],
            output_dir=self.tmp_path,
            cache_dir=self.tmp_path,
            params=vmi.normalize_recipe_params({"language": "en", "visual_mode": "omni"}),
            completed_filenames=[],
        )
        self.assertIn("strictly in English", hybrid_cfg["visual_prompt"])
        self.assertIn("strictly in English", omni_cfg["visual_prompt"])
        self.assertIn("audio_cues", omni_cfg["visual_prompt"])

    def test_download_to_drive_surfaces_ytdlp_stderr_and_resolves_relative_cookies_path(self):
        ctx, _, _ = make_ctx(
            self.tmp_path / "dl_err",
            params={
                "urls": ["https://www.youtube.com/watch?v=7AFxtH5-SUM"],
                "mode": "video",
                "cookies_drive_id": "inbox/cookies.txt",
                "extract_metadata": False,
            },
        )
        resolved_calls = []

        def fake_resolve(drive_input, dst_dir):
            resolved_calls.append(drive_input)
            dst_dir.mkdir(parents=True, exist_ok=True)
            p = dst_dir / "cookies.txt"
            p.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
            return [p]

        ctx.drive_io.resolve_and_download_input = fake_resolve

        def fake_fail_run(cmd, **kwargs):
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="ERROR: [youtube] 7AFxtH5-SUM: Sign in to confirm you're not a bot. Use --cookies",
            )

        with (
            mock.patch.object(download_to_drive, "ensure_recipe_venv", return_value=Path("/fake/py")),
            mock.patch.object(download_to_drive.subprocess, "run", side_effect=fake_fail_run),
        ):
            with self.assertRaises(RuntimeError) as err_ctx:
                download_to_drive.run(ctx)

        self.assertEqual(resolved_calls, ["inbox/cookies.txt"])
        msg = str(err_ctx.exception)
        self.assertIn("Sign in to confirm you're not a bot", msg)
        self.assertIn("cookies_drive_id", msg)


if __name__ == "__main__":
    unittest.main()
