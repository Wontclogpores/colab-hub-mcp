"""Unit tests for Zone 3 (Turats) Batch A recipes with mocked models (no heavy downloads)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "runner"))
if str(REPO_ROOT / "recipes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "recipes"))

import lab_tashkil_pipeline  # noqa: E402
import lab_text_alignment  # noqa: E402
import lab_turats_network  # noqa: E402
import query_semantic_index  # noqa: E402


class _FakeDriveIO:
    def __init__(self, remote_dir: Path):
        self.remote_dir = remote_dir
        self.remote_dir.mkdir(parents=True, exist_ok=True)
        self.drive_folder_ids = {"job_output": "folder_out_1"}
        self.synced_bundles: list[str] = []
        self.uploaded_bundles: list[str] = []
        self.uploaded_files: list[str] = []

    def sync_cache_bundle(self, bundle_name: str, target_dir: Path) -> bool:
        self.synced_bundles.append(bundle_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        return True

    def upload_cache_bundle_atomic(self, bundle_name: str, source_dir: Path) -> None:
        self.uploaded_bundles.append(bundle_name)

    def upload_file_resumable(self, local_path: Path, parent_id: str, name: str, mime_type: str = "") -> dict:
        dst = self.remote_dir / name
        dst.write_bytes(local_path.read_bytes())
        self.uploaded_files.append(name)
        return {"id": f"id_{name}_{len(self.uploaded_files)}", "name": name}

    def list_files(self, parent_id: str, name_equals: str | None = None, page_size: int = 50) -> list[dict]:
        out = []
        for p in sorted(self.remote_dir.iterdir()):
            if name_equals and p.name != name_equals:
                continue
            out.append({"id": f"remote_{p.name}", "name": p.name})
        return out

    def download_file(self, file_id: str, dest: Path) -> None:
        fname = file_id.replace("remote_", "", 1)
        src = self.remote_dir / fname
        if src.exists():
            dest.write_bytes(src.read_bytes())

    def delete_file(self, file_id: str) -> None:
        pass


def _make_ctx(tmp: Path, recipe: str, params: dict, drive_io: _FakeDriveIO | None = None):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    progress: list[tuple] = []
    checkpoint_box = {"data": {}}

    def report_progress(pct, msg, level="info"):
        progress.append((pct, msg, level))

    def load_checkpoint():
        return dict(checkpoint_box["data"])

    def save_checkpoint(data):
        checkpoint_box["data"] = dict(data)

    ctx = SimpleNamespace(
        job_id=f"job_{recipe}_01",
        recipe=recipe,
        params=params,
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        tokens={},
        cache_hf_to_drive=drive_io is not None,
        drive_io=drive_io,
        report_progress=report_progress,
        load_checkpoint=load_checkpoint,
        save_checkpoint=save_checkpoint,
    )
    return ctx, progress, checkpoint_box


class TestQuerySemanticIndex(unittest.TestCase):
    def test_query_obsidian_npz_with_reranker_and_group_by_book(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO(tmp / "remote")
            ctx, _, _ = _make_ctx(
                tmp,
                "query_semantic_index",
                {
                    "queries": ["مفهوم البلاغة والبيان", "نقد الشعر العربي"],
                    "top_k": 2,
                    "use_reranker": True,
                    "group_by_book": True,
                },
                drive_io=dio,
            )

            records = [
                {
                    "book_id": "b1",
                    "book_title": "البيان والتبيين",
                    "juz": 1,
                    "page": 45,
                    "text": "البيان اسم جامع لكل شيء كشف لك قناع المعنى وهتك الحجاب دون الضمير.",
                },
                {
                    "book_id": "b2",
                    "book_title": "نقد الشعر",
                    "juz": 2,
                    "page": 12,
                    "text": "الشعر قول موزون مقفى يدل على معنى، وللنقاد فيه مذاهب شتى.",
                },
                {
                    "book_id": "b1",
                    "book_title": "البيان والتبيين",
                    "juz": 1,
                    "page": 88,
                    "text": "البلاغة مطابقة الكلام لمقتضى الحال مع فصاحة ألفاظه.",
                },
            ]
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

            # Create Obsidian-style embeddings.npz keyed by content_sha256
            npz_dir = ctx.input_dir / ".colab_hub"
            npz_dir.mkdir(parents=True, exist_ok=True)
            keys = [hashlib.sha256(r["text"].encode("utf-8")).hexdigest() for r in records]
            doc_vecs = np.array(
                [
                    [0.95, 0.05, 0.0],
                    [0.05, 0.95, 0.0],
                    [0.90, 0.10, 0.0],
                ],
                dtype=np.float32,
            )
            np.savez_compressed(
                npz_dir / "embeddings.npz",
                embedding_model=np.array("Qwen/Qwen3-Embedding-4B", dtype=str),
                model_name=np.array("Qwen/Qwen3-Embedding-4B", dtype=str),
                keys=np.array(keys, dtype=str),
                vectors=doc_vecs,
            )

            def fake_embed(texts, model_name, cache_dir):
                out = []
                for t in texts:
                    if "البلاغة" in t:
                        out.append([1.0, 0.0, 0.0])
                    else:
                        out.append([0.0, 1.0, 0.0])
                return np.array(out, dtype=np.float32)

            def fake_rerank(pairs, model_name, cache_dir):
                # Boost exact keyword match
                scores = []
                for q, d in pairs:
                    if "البلاغة" in q and "البلاغة" in d:
                        scores.append(0.99)
                    elif "الشعر" in q and "الشعر" in d:
                        scores.append(0.98)
                    else:
                        scores.append(0.40)
                return scores

            with (
                patch.object(query_semantic_index, "_embed_texts", side_effect=fake_embed),
                patch.object(query_semantic_index, "_rerank_pairs", side_effect=fake_rerank),
            ):
                query_semantic_index.run(ctx)

            res_json = json.loads((ctx.output_dir / "query_results.json").read_text(encoding="utf-8"))
            res_md = (ctx.output_dir / "query_results.md").read_text(encoding="utf-8")
            summary_md = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")

            self.assertEqual(res_json["backend"], "obsidian_embeddings_npz")
            self.assertEqual(len(res_json["queries"]), 2)
            # First query reranked 'البلاغة مطابقة الكلام' to rank 1
            q0_top = res_json["queries"][0]["hits"][0]
            self.assertIn("البلاغة مطابقة", q0_top["text"])
            self.assertEqual(q0_top["formatted_citation"], "[البيان والتبيين، ج 1 / ص 88]")
            self.assertEqual(q0_top["rerank_score"], 0.99)
            self.assertIn("grouped_by_book", res_json["queries"][0])
            self.assertIn("[البيان والتبيين، ج 1 / ص 88]", res_md)
            self.assertIn("[نقد الشعر، ج 2 / ص 12]", res_md)
            self.assertIn("Semantic Index Query Results", summary_md)
            self.assertIn("qwen3-reranker-4b", dio.synced_bundles)


class TestLabTashkilPipeline(unittest.TestCase):
    def test_preserve_harakat_incremental_checkpoint_and_soft_slice_resume(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO(tmp / "remote")
            ctx, _, cp_box = _make_ctx(
                tmp,
                "lab_tashkil_pipeline",
                {
                    "engine": "auto",
                    "batch_size": 2,
                    "preserve_existing_harakat": True,
                    "checkpoint_interval_pages": 2,
                    "soft_slice_minutes": 0.0001,  # triggers soft-slice yield after first batch
                },
                drive_io=dio,
            )

            rows = [
                {"book_id": "10", "page_id": i, "juz": 1, "page": i, "text": f"قَالَ الشاعر بيتا رقم {i}"}
                for i in range(1, 6)
            ]
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

            calls = []

            def fake_diacritize(texts, engine, batch_size, cache_dir):
                calls.append(len(texts))
                # Return fully vocalized versions; first word 'قَالَ' already has harakat and should be preserved
                out = [t.replace("الشاعر", "الشَّاعِرُ").replace("بيتا", "بَيْتًا").replace("قَالَ", "قُلْ") for t in texts]
                return out, "catt"

            # Slice 1: yields mid-run with checkpoint saved
            with patch.object(lab_tashkil_pipeline.time, "monotonic", side_effect=[0.0, 100.0]):
                sig = lab_tashkil_pipeline.run(ctx, diacritize_fn=fake_diacritize)

            self.assertIsNotNone(sig)
            self.assertTrue(sig["checkpoint_yield"])
            self.assertEqual(cp_box["data"]["pages_done"], 2)
            self.assertIn("partial_tashkil.jsonl", dio.uploaded_files)

            # Slice 2: disable soft-slice and resume — must process only remaining 3 pages
            ctx.params["soft_slice_minutes"] = 0
            sig2 = lab_tashkil_pipeline.run(ctx, diacritize_fn=fake_diacritize)
            self.assertIsNone(sig2)
            self.assertEqual(sum(calls), 5)  # 2 in slice 1 + 3 in slice 2 (no duplicate work!)

            jsonl_lines = [
                json.loads(ln)
                for ln in (ctx.output_dir / "corpus_diacritized.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(jsonl_lines), 5)
            # Pre-vocalized 'قَالَ' was preserved (not overwritten with 'قُلْ'), while 'الشاعر' got harakat
            self.assertTrue(jsonl_lines[0]["text"].startswith("قَالَ الشَّاعِرُ"))
            self.assertGreater(jsonl_lines[0]["words_preserved"], 0)
            self.assertTrue((ctx.output_dir / "corpus_diacritized.parquet").exists())
            stats = json.loads((ctx.output_dir / "tashkil_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["pages_processed"], 5)
            self.assertEqual(stats["engine_used"], "catt")
            self.assertGreater(stats["harakat_density_after"], stats["harakat_density_before"])
            self.assertTrue((ctx.output_dir / "SUMMARY_FOR_GEMINI.md").exists())

    def test_vram_aware_batch_size(self):
        self.assertEqual(lab_tashkil_pipeline.resolve_vram_batch_size(None, vram_gb=40.0), 64)
        self.assertEqual(lab_tashkil_pipeline.resolve_vram_batch_size(None, vram_gb=24.0), 32)
        self.assertEqual(lab_tashkil_pipeline.resolve_vram_batch_size(None, vram_gb=15.0), 16)
        self.assertEqual(lab_tashkil_pipeline.resolve_vram_batch_size(None, vram_gb=0.0), 4)
        self.assertEqual(lab_tashkil_pipeline.resolve_vram_batch_size(12, vram_gb=40.0), 12)


class TestLabTextAlignment(unittest.TestCase):
    def test_two_stage_lexical_lsh_and_semantic_paraphrase_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _, _ = _make_ctx(
                tmp,
                "lab_text_alignment",
                {
                    "min_ngram_jaccard": 0.35,
                    "min_semantic_sim": 0.72,
                    "cross_book_only": True,
                    "max_pairs": 50,
                },
            )

            # Book 1 & Book 2 share: (a) verbatim poetry verse with different harakat/tatwil, (b) semantic paraphrase
            corpus = [
                {
                    "book_id": "book_a",
                    "book_title": "العقد الفريد",
                    "juz": 1,
                    "page": 10,
                    "text": "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ",
                },
                {
                    "book_id": "book_b",
                    "book_title": "الأغاني",
                    "juz": 3,
                    "page": 22,
                    "text": "قفا نبك من ذكرى حبيـب ومنزل بسقط اللوى بين الدخول فحومل",
                },
                {
                    "book_id": "book_a",
                    "book_title": "العقد الفريد",
                    "juz": 2,
                    "page": 50,
                    "text": "الكرم والجود من أشرف خصال العرب في الجاهلية والإسلام.",
                },
                {
                    "book_id": "book_b",
                    "book_title": "الأغاني",
                    "juz": 4,
                    "page": 77,
                    "text": "السخاء وبذل المال للضيوف أرفع مكارم الأخلاق عند أهل البادية.",
                },
            ]
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in corpus) + "\n",
                encoding="utf-8",
            )

            def fake_embed(texts, model_name, cache_dir):
                # Pair (0,1) high sim, pair (2,3) high semantic paraphrase sim, cross-pairs orthogonal
                return np.array(
                    [
                        [1.0, 0.0],
                        [0.98, 0.02],
                        [0.0, 1.0],
                        [0.05, 0.99],
                    ],
                    dtype=np.float32,
                )

            lab_text_alignment.run(ctx, embed_fn=fake_embed)

            data = json.loads((ctx.output_dir / "alignments.json").read_text(encoding="utf-8"))
            self.assertEqual(data["books_count"], 2)
            self.assertGreaterEqual(data["total_alignments"], 2)
            types_found = {a["alignment_type"] for a in data["alignments"]}
            self.assertIn("both", types_found)
            self.assertIn("semantic_paraphrase", types_found)
            # Ensure cross_book_only was respected
            for a in data["alignments"]:
                self.assertNotEqual(a["source_book_id"], a["target_book_id"])

            self.assertTrue((ctx.output_dir / "alignments.parquet").exists())
            import importlib.util as _iu
            if _iu.find_spec("matplotlib") is not None:
                self.assertTrue((ctx.output_dir / "preview_chart.png").exists())
            else:
                self.assertFalse((ctx.output_dir / "preview_chart.png").exists())
            self.assertTrue((ctx.output_dir / "report.pdf").exists())
            self.assertTrue((ctx.output_dir / "SUMMARY_FOR_GEMINI.md").exists())


class TestLabTuratsNetwork(unittest.TestCase):
    def test_entity_normalization_isnad_graphml_and_obsidian_wikilinks(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _, _ = _make_ctx(
                tmp,
                "lab_turats_network",
                {
                    "min_edge_weight": 1,
                    "include_locations": True,
                    "export_obsidian_notes": True,
                },
            )

            passages = [
                {
                    "book_id": "andalus_1",
                    "book_title": "نفح الطيب",
                    "juz": 1,
                    "page": 30,
                    "text": "أنشدني أبو تمام عن ابن الرومي في بغداد ودمشق أشعارا بديعة.",
                },
                {
                    "book_id": "andalus_1",
                    "book_title": "نفح الطيب",
                    "juz": 1,
                    "page": 35,
                    "text": "حدثني ابن عبد ربه عن أبي تمام في قرطبة ونيسابور حول فنون الأدب.",
                },
            ]
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in passages) + "\n",
                encoding="utf-8",
            )

            def fake_ner(texts, ner_model, cache_dir):
                return [
                    [
                        {"text": "أبو تمام", "type": "PERSON"},
                        {"text": "ابن الرومي", "type": "PERSON"},
                        {"text": "بغداد", "type": "LOC"},
                    ],
                    [
                        {"text": "أبي تمام", "type": "PERSON"},  # must normalize to 'أبو تمام'
                        {"text": "قرطبة", "type": "LOC"},
                    ],
                ]

            lab_turats_network.run(ctx, ner_fn=fake_ner)

            graphml_path = ctx.output_dir / "network.graphml"
            self.assertTrue(graphml_path.exists())
            tree = ET.parse(str(graphml_path))
            xml_text = graphml_path.read_text(encoding="utf-8")
            self.assertIn("أبو تمام", xml_text)
            self.assertIn("قرطبة", xml_text)
            self.assertIn("نيسابور", xml_text)
            self.assertIsNotNone(tree.getroot())

            self.assertTrue((ctx.output_dir / "entities.parquet").exists())
            notes_dir = ctx.output_dir / "obsidian_entity_notes"
            notes_zip = ctx.output_dir / "obsidian_entity_notes.zip"
            self.assertFalse(notes_dir.exists())
            self.assertTrue(notes_zip.is_file())
            import zipfile

            with zipfile.ZipFile(notes_zip, "r") as zf:
                names = zf.namelist()
                self.assertIn("obsidian_entity_notes/أبو تمام.md", names)
                note_body = zf.read("obsidian_entity_notes/أبو تمام.md").decode("utf-8")
            self.assertIn("[[", note_body)
            self.assertIn("]]", note_body)

            self.assertTrue((ctx.output_dir / "preview_chart.png").exists())
            self.assertTrue((ctx.output_dir / "report.pdf").exists())
            summary_md = ctx.output_dir / "SUMMARY_FOR_GEMINI.md"
            self.assertTrue(summary_md.exists())
            self.assertIn("obsidian_entity_notes.zip", summary_md.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
