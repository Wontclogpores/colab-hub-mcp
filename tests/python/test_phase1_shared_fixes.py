"""Unit tests for Phase 1 Shared Layer Fixes (S1-S5)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "runner"), str(_REPO_ROOT / "recipes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from recipes import lab_vllm_linguistic_miner, query_semantic_index
from runner import arabic_text, corpus_loader, reporting
from runner.colab_runner import RecipeContext
from runner.drive_io import DriveIO


class _FakeDriveIO(DriveIO):
    """In-memory DriveIO stub for testing idempotent cache sync and parallel uploads."""

    def __init__(self, drive_store: Path) -> None:
        super().__init__(
            worker_base_url="http://localhost:8787",
            job_id="job_test_s1",
            job_secret="secret_test",
            drive_folder_ids={"cache": "cache_fid", "job_output": "out_fid", "outputs": "root_out_fid"},
        )
        self.use_zstd = False
        self._store = drive_store
        self._store.mkdir(parents=True, exist_ok=True)
        self._files: dict[str, dict] = {}
        self._seq = 0
        self.download_calls = 0
        self.upload_calls = 0
        self.deleted_ids: list[str] = []

    def ensure_token(self, force_refresh: bool = False, max_reauth_wait_sec: float = 900.0) -> str:
        return "fake_token"

    def list_files(self, folder_id: str, name_equals=None, page_size: int = 50):
        res = []
        for fid, meta in self._files.items():
            if meta["parent_id"] != folder_id:
                continue
            if name_equals and meta["name"] != name_equals:
                continue
            res.append({"id": fid, "name": meta["name"], "appProperties": meta.get("appProperties", {})})
        return res[:page_size]

    def _list_all_children(self, folder_id: str):
        return self.list_files(folder_id, page_size=500)

    def ensure_subfolder(self, parent_id: str, name: str) -> str:
        for fid, meta in self._files.items():
            if meta["parent_id"] == parent_id and meta["name"] == name and meta.get("is_folder"):
                return fid
        self._seq += 1
        fid = f"dir_{self._seq}"
        self._files[fid] = {"parent_id": parent_id, "name": name, "is_folder": True}
        return fid

    def upload_file_resumable(
        self,
        local_path: Path,
        parent_id: str,
        name=None,
        mime_type: str = "application/octet-stream",
        app_properties=None,
        on_chunk=None,
    ):
        self.upload_calls += 1
        self._seq += 1
        fid = f"file_{self._seq}"
        dst = self._store / fid
        dst.write_bytes(local_path.read_bytes())
        self._files[fid] = {
            "parent_id": parent_id,
            "name": name or local_path.name,
            "path": dst,
            "appProperties": dict(app_properties or {}),
        }
        return {"id": fid, "name": name or local_path.name}

    def rename_file(self, file_id: str, new_name: str):
        self._files[file_id]["name"] = new_name
        return {"id": file_id, "name": new_name}

    def delete_file(self, file_id: str) -> None:
        self.deleted_ids.append(file_id)
        self._files.pop(file_id, None)

    def download_file(self, file_id: str, dst_path: Path) -> Path:
        self.download_calls += 1
        src = self._files[file_id]["path"]
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_bytes(src.read_bytes())
        return dst_path


class TestPhase1SharedFixes(unittest.TestCase):
    # --- S1: Idempotent cache sync & parallel output upload ---
    def test_s1_sync_cache_bundle_idempotent_on_reused_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dio = _FakeDriveIO(root / "drive")
            src = root / "src_bundle"
            src.mkdir()
            (src / "weights.bin").write_bytes(b"hello-model-weights")

            dio.upload_cache_bundle_atomic("lab_meja_a_hf", src)
            # Re-syncing into same src dir should be an instant local hit (0 downloads)
            self.assertTrue(dio.sync_cache_bundle("lab_meja_a_hf", src))
            self.assertEqual(dio.download_calls, 0)
            self.assertEqual(dio.cache_events[-1]["status"], "cache_hit_local")

            # Syncing into fresh dst dir should download once, then hit locally on 2nd call
            dst = root / "dst_bundle"
            self.assertTrue(dio.sync_cache_bundle("lab_meja_a_hf", dst))
            self.assertEqual(dio.download_calls, 1)
            self.assertEqual(dio.cache_events[-1]["status"], "cache_hit_drive")
            self.assertTrue((dst / "weights.bin").exists())

            self.assertTrue(dio.sync_cache_bundle("lab_meja_a_hf", dst))
            self.assertEqual(dio.download_calls, 1)
            self.assertEqual(dio.cache_events[-1]["status"], "cache_hit_local")

    def test_s1_s5_upload_output_dir_parallel_and_excludes_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dio = _FakeDriveIO(root / "drive")
            out = root / "output"
            (out / "notes").mkdir(parents=True)
            (out / "_checkpoints").mkdir(parents=True)
            for i in range(8):
                (out / "notes" / f"note_{i:02d}.md").write_text(f"# Note {i}", encoding="utf-8")
            (out / "SUMMARY_FOR_GEMINI.md").write_text("# Summary", encoding="utf-8")
            # Temporary checkpoint files that MUST be excluded
            (out / "_checkpoint.json").write_text("{}", encoding="utf-8")
            (out / "partial_tashkil.jsonl").write_text("{}\n", encoding="utf-8")
            (out / "job_123_extractions_ckpt.jsonl").write_text("{}\n", encoding="utf-8")
            (out / "_checkpoints" / "temp.json").write_text("{}", encoding="utf-8")

            uploaded = dio.upload_output_dir(out)
            names = [u["name"] for u in uploaded]
            self.assertIn("SUMMARY_FOR_GEMINI.md", names)
            self.assertEqual(len([n for n in names if n.startswith("notes/")]), 8)
            self.assertNotIn("_checkpoint.json", names)
            self.assertNotIn("partial_tashkil.jsonl", names)
            self.assertNotIn("job_123_extractions_ckpt.jsonl", names)
            self.assertFalse(any("_checkpoints" in n for n in names))

    def test_s1_recipe_context_log_stage(self) -> None:
        ctx = RecipeContext(
            job_id="job_obs",
            recipe="lab_turats_network",
            params={},
            input_dir=Path("."),
            output_dir=Path("."),
            cache_dir=Path("."),
            drive_io=MagicMock(),
            tokens={},
            checkpoint={},
            cache_hf_to_drive=True,
            save_checkpoint=lambda _: None,
            report_progress=lambda *_: None,
        )
        ev = ctx.log_stage("ner_inference", elapsed_s=1.2345, device="cuda", cache_status="cache_hit_local")
        self.assertEqual(ev["device"], "cuda")
        self.assertEqual(ev["cache_status"], "cache_hit_local")
        self.assertEqual(ev["elapsed_s"], 1.234)
        self.assertEqual(len(ctx.stage_timings), 1)

    # --- S2: Shared Arabic preprocessing helpers ---
    def test_s2_strip_tashkil_with_offsets_and_span_projection(self) -> None:
        vocalized = "حَدَّثَ الْحَارِثُ بْنُ هَمَّامٍ"
        stripped, offsets = arabic_text.strip_tashkil_with_offsets(vocalized)
        self.assertEqual(stripped, "حدث الحارث بن همام")
        self.assertEqual(len(stripped), len(offsets))

        start = stripped.index("الحارث")
        end = start + len("الحارث")
        orig_s, orig_e = arabic_text.project_span_to_original(vocalized, offsets, start, end)
        self.assertEqual(vocalized[orig_s:orig_e], "الْحَارِثُ")

    def test_s2_normalize_for_lexical_matching(self) -> None:
        a = "إِنَّ الْمَقَامَةَ الأُولَى، فِي الْبَيَانِ!"
        b = "ان المقامه الاولي في البيان"
        self.assertEqual(
            arabic_text.normalize_for_lexical_matching(a),
            arabic_text.normalize_for_lexical_matching(b),
        )

    # --- S3: Shamela metadata propagation ---
    def test_s3_corpus_loader_propagates_sidecar_manifest_and_death_ah(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            manifest = {
                "books_metadata": {
                    "26585": {
                        "book_title": "مقامات بديع الزمان الهمذاني",
                        "author": "بديع الزمان الهمذاني (ت 398 هـ)",
                        "death_ah": 398,
                    },
                    "28113": {
                        "book_title": "مقامات الحريري",
                        "author": "القاسم بن علي الحريري",
                        "death_ah": 516,
                    },
                }
            }
            (root / "index_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            rows = [
                {"book_id": "26585", "juz": 1, "page": 5, "text": "حدثنا عيسى بن هشام قال كنت ببغداد."},
                {"book_id": "28113", "juz": 2, "page": 12, "text": "حكى الحارث بن همام قال لما اقتعدت غارب الاغتراب."},
            ]
            (root / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
            )

            loaded = corpus_loader.load_corpus_records(root)
            self.assertEqual(len(loaded), 2)
            by_id = {r["book_id"]: r for r in loaded}
            self.assertEqual(by_id["26585"]["book_title"], "مقامات بديع الزمان الهمذاني")
            self.assertEqual(by_id["26585"]["death_ah"], 398)
            self.assertEqual(by_id["26585"]["century_h"], 4)
            self.assertEqual(by_id["26585"]["juz"], 1)
            self.assertEqual(by_id["28113"]["author"], "القاسم بن علي الحريري")
            self.assertEqual(by_id["28113"]["death_ah"], 516)
            self.assertEqual(by_id["28113"]["century_h"], 6)
            self.assertEqual(by_id["28113"]["juz"], 2)

    def test_s3_query_semantic_index_citation_fallback(self) -> None:
        rows = [
            {
                "doc_id": "28113",
                "citation": "[مقامات الحريري، ج 1 / ص 14]",
                "text": "حكى الحارث بن همام",
            }
        ]
        norm = query_semantic_index._normalize_metadata_rows(rows, fallback_book="fallback")
        self.assertEqual(len(norm), 1)
        self.assertEqual(norm[0]["book_title"], "مقامات الحريري")
        self.assertEqual(norm[0]["juz"], 1)
        self.assertEqual(norm[0]["page"], 14)

    # --- S4: Reporting Arabic label & chart size cap ---
    def test_s4_reporting_limits_and_label_helper(self) -> None:
        self.assertLessEqual(reporting.MAX_PREVIEW_CHART_BYTES, 262_144)
        self.assertEqual(reporting.format_arabic_label("Plain ASCII 123"), "Plain ASCII 123")
        shaped = reporting.format_arabic_label("مقامات الحريري")
        self.assertTrue(len(shaped) > 0)

    # --- S5: vLLM miner checkpoint folder isolation & cleanup ---
    def test_s5_vllm_checkpoint_isolated_from_root_outputs_and_cleaned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dio = _FakeDriveIO(root / "drive")
            ctx = MagicMock()
            ctx.job_id = "job_vllm_99"
            ctx.drive_io = dio
            ckpt_file = root / "extractions.jsonl"
            ckpt_file.write_text('{"ok": true}\n', encoding="utf-8")

            lab_vllm_linguistic_miner._persist_incremental_checkpoint(
                ctx, ckpt_file, {"completed_pages": 50, "total_pages": 100}
            )
            # Must NOT upload to root_out_fid!
            root_files = dio.list_files("root_out_fid")
            self.assertEqual(root_files, [])
            # Must upload into internal _checkpoints subfolder under job_output
            ckpt_folder_id = dio.drive_folder_ids.get("checkpoints")
            self.assertIsNotNone(ckpt_folder_id)
            self.assertEqual(len(dio.list_files(ckpt_folder_id)), 1)

            # Cleanup deletes the temporary checkpoint
            lab_vllm_linguistic_miner._cleanup_drive_checkpoint(ctx, "job_vllm_99_extractions_ckpt.jsonl")
            self.assertEqual(dio.list_files(ckpt_folder_id), [])


if __name__ == "__main__":
    unittest.main()
