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


class TestLabMorphologySemantics(unittest.TestCase):
    def test_extract_hijri_century_from_openiti_and_jsonl(self):
        import lab_morphology_semantics as m

        self.assertEqual(m.extract_hijri_century({}, "0310Tabari.Tarikh.mARkdown"), 4)
        self.assertEqual(m.extract_hijri_century({"death_ah": 505}, "book.jsonl"), 6)
        self.assertEqual(m.extract_hijri_century({"century_h": 8}, "book.jsonl"), 8)
        self.assertIsNone(m.extract_hijri_century({}, "undated_notes.txt"))

    def test_load_corpus_passages_preserves_shamela_citations(self):
        import lab_morphology_semantics as m

        with tempfile.TemporaryDirectory() as td:
            in_dir = Path(td)
            (in_dir / "kitab.jsonl").write_text(
                json.dumps({"book_id": "12", "vol": 2, "page": 145, "century_h": 4, "text": "العقل نور يفرق به بين الحق والباطل"}, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            passages = m.load_corpus_passages(in_dir, max_passages=100)
            self.assertEqual(len(passages), 1)
            self.assertEqual(passages[0]["citation"], "[ج 2 / ص 145]")
            self.assertEqual(passages[0]["century_h"], 4)

    def test_lab_morphology_semantics_runs_two_isolated_subprocesses_for_vram_safety(self):
        import lab_morphology_semantics as m

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "0310Tabari.jsonl").write_text(
                json.dumps({"vol": 1, "page": 10, "text": "باب في العقل والعلم"}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            stages_run = []
            checkpoints = []
            synced_bundles = []

            class _FakeDrive:
                def sync_cache_bundle(self, name, dst):
                    synced_bundles.append(name)
                    return False

                def upload_cache_bundle_atomic(self, name, src):
                    return "f_cache"

            def fake_subproc(cmd, check=True, **kwargs):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                stages_run.append(cfg["stage"])
                if cfg["stage"] == "morphology":
                    Path(cfg["morph_out"]).write_text(
                        json.dumps({"matched": [{"doc_id": "d1", "citation": "[ج 1 / ص 10]", "century_h": 4, "text": "باب في العقل", "roots": ["عقل"], "pos_counts": {"noun": 2}}]}),
                        encoding="utf-8",
                    )
                elif cfg["stage"] == "semantics":
                    (out_dir / "results.parquet").write_bytes(b"PAR1")
                    (out_dir / "semantic.index").write_bytes(b"FAISS")
                    (out_dir / "preview_chart.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                    (out_dir / "report.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
                    Path(cfg["sem_out"]).write_text(
                        json.dumps({"highlights": ["Tracked root عقل across 1 century."]}),
                        encoding="utf-8",
                    )
                return SimpleNamespace(returncode=0)

            ctx = SimpleNamespace(
                job_id="j_meja_a",
                recipe="lab_morphology_semantics",
                params={"target_root": "عقل", "century_range": [2, 9], "mode": "full", "disambiguator": "bert"},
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

            with mock.patch.object(m, "ensure_recipe_venv", return_value=Path("/fake/python")), mock.patch.object(
                m.subprocess, "run", side_effect=fake_subproc
            ):
                m.run(ctx)

            self.assertEqual(stages_run, ["morphology", "semantics"])
            self.assertTrue(any(c.get("stage") == "morphology_done" for c in checkpoints))
            self.assertIn("camel_data_bert", synced_bundles)
            self.assertIn("lab_meja_a_hf", synced_bundles)
            self.assertTrue((out_dir / "SUMMARY_FOR_GEMINI.md").exists())

    def test_lab_morphology_semantics_mle_mode_uses_mle_cache_key(self):
        import lab_morphology_semantics as m

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "sample.txt").write_text("العلم نور والجهل ظلام", encoding="utf-8")

            synced = []

            class _FakeDrive:
                def sync_cache_bundle(self, name, dst):
                    synced.append(name)
                    return False

                def upload_cache_bundle_atomic(self, name, src):
                    return "f_cache"

            def fake_subproc(cmd, check=True, **kwargs):
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                Path(cfg["morph_out"]).write_text(json.dumps({"matched": [], "highlights": ["MLE done"]}), encoding="utf-8")
                (out_dir / "results.parquet").write_bytes(b"PAR1")
                (out_dir / "report.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
                return SimpleNamespace(returncode=0)

            ctx = SimpleNamespace(
                job_id="j_meja_a_mle",
                recipe="lab_morphology_semantics",
                params={"mode": "morphology", "disambiguator": "mle"},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=_FakeDrive(),
                tokens={},
                checkpoint={},
                cache_hf_to_drive=True,
                save_checkpoint=lambda d: None,
                report_progress=lambda pct, msg, lvl="info": None,
            )
            with mock.patch.object(m, "ensure_recipe_venv", return_value=Path("/fake/python")), mock.patch.object(
                m.subprocess, "run", side_effect=fake_subproc
            ):
                m.run(ctx)

            self.assertIn("camel_data_mle", synced)


class TestLabAcousticPhonetics(unittest.TestCase):
    def test_format_textgrid_emits_valid_praat_ootextfile(self):
        import lab_acoustic_phonetics as ap

        tg = ap.format_textgrid(
            duration_sec=2.5,
            interval_tiers={"segments": [(0.0, 0.5, ""), (0.5, 1.4, "قال"), (1.4, 2.5, "")]},
            point_tiers={"vot_bursts": [(0.52, "VOT=38ms")]},
        )
        self.assertIn('File type = "ooTextFile"', tg)
        self.assertIn('Object class = "TextGrid"', tg)
        self.assertIn("xmax = 2.500000", tg)
        self.assertIn('class = "IntervalTier"', tg)
        self.assertIn('text = "قال"', tg)
        self.assertIn('class = "TextTier"', tg)
        self.assertIn('mark = "VOT=38ms"', tg)

    def test_lab_acoustic_phonetics_raises_on_no_audio(self):
        import lab_acoustic_phonetics as ap

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = SimpleNamespace(
                job_id="j_meja_b_empty",
                recipe="lab_acoustic_phonetics",
                params={},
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
                ap.run(ctx)

    def test_lab_acoustic_phonetics_converts_mp3_and_checkpoints(self):
        import lab_acoustic_phonetics as ap

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "in"
            out_dir = root / "out"
            in_dir.mkdir()
            out_dir.mkdir()
            (in_dir / "tilawah.mp3").write_bytes(b"ID3mock")

            ffmpeg_calls = []
            checkpoints = []

            def fake_subproc(cmd, check=True, **kwargs):
                if "ffmpeg" in str(cmd[0]):
                    ffmpeg_calls.append(list(cmd))
                    Path(cmd[-1]).write_bytes(b"RIFFmockwav")
                    return SimpleNamespace(returncode=0)
                cfg = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
                (out_dir / "measurements.csv").write_text("file,f0_mean_hz,f1_mean_hz,f2_mean_hz,vot_mean_ms\ntilawah.mp3,132.4,520.1,1480.2,36.5\n", encoding="utf-8")
                (out_dir / "tilawah.TextGrid").write_text('File type = "ooTextFile"\nObject class = "TextGrid"\n', encoding="utf-8")
                (out_dir / "preview_chart.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                (out_dir / "report.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
                Path(cfg["result_json"]).write_text(
                    json.dumps({"rows": [{"file": "tilawah.mp3", "f0_mean_hz": 132.4, "vot_mean_ms": 36.5}], "highlights": ["Mean F0: 132.4 Hz"]}),
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0)

            ctx = SimpleNamespace(
                job_id="j_meja_b",
                recipe="lab_acoustic_phonetics",
                params={"measure_vot": True, "export_textgrid": True, "align_arabic": False},
                input_dir=in_dir,
                output_dir=out_dir,
                cache_dir=root / "cache",
                drive_io=None,
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                save_checkpoint=lambda d: checkpoints.append(dict(d)),
                report_progress=lambda pct, msg, lvl="info": None,
            )

            with mock.patch.object(ap, "ensure_recipe_venv", return_value=Path("/fake/python")), mock.patch.object(
                ap.subprocess, "run", side_effect=fake_subproc
            ):
                ap.run(ctx)

            self.assertEqual(len(ffmpeg_calls), 1)
            self.assertIn("16000", ffmpeg_calls[0])
            self.assertTrue(any("tilawah.mp3" in (c.get("completed_files") or []) for c in checkpoints))
            self.assertTrue((out_dir / "SUMMARY_FOR_GEMINI.md").exists())


if __name__ == "__main__":
    unittest.main()
