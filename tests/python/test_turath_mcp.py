"""Unit tests for Turath.io Portal MCP bulk export in shamela_bulk_export.py."""

from __future__ import annotations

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

import colab_runner  # noqa: E402
import shamela_bulk_export  # noqa: E402


def _make_ctx(tmp_dir: Path, params: dict, tokens: dict | None = None, checkpoint: dict | None = None):
    input_dir = tmp_dir / "input"
    output_dir = tmp_dir / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_cp: list[dict] = []
    progress_log: list[tuple] = []
    ctx = SimpleNamespace(
        job_id="job_turath_test",
        params=params,
        tokens=tokens if tokens is not None else {},
        input_dir=input_dir,
        output_dir=output_dir,
        checkpoint=checkpoint or {},
        drive_io=None,
        report_progress=lambda pct, msg: progress_log.append((pct, msg)),
        save_checkpoint=lambda cp: saved_cp.append(dict(cp)),
    )
    return ctx, saved_cp, progress_log


class TestTurathMcpBulkExport(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_parse_turath_get_book_and_page_multivol_and_ocr(self) -> None:
        book_resp = {
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "### [الكتاب لسيبويه](https://turath.io/book/23018)\n"
                            "- **Book ID**: 23018\n"
                            "- **Koleksi**: مكتبة تراث (Turath) (`turath`)\n"
                            "- **Penulis**: [سيبويه](https://turath.io/author/123) (Author ID 123)\n"
                            "- **Kategori**: النحو والصرف (Category ID 10)\n"
                            "- **Jumlah Halaman**: 1982 (4 jilid)\n"
                            "- **المؤلف**: سيبويه (المتوفى: ١٨٠ هـ)\n"
                        ),
                    }
                ]
            }
        }
        meta = shamela_bulk_export._parse_turath_get_book_result(book_resp, "23018")
        self.assertEqual(meta["title"], "الكتاب لسيبويه")
        self.assertEqual(meta["author"], "سيبويه")
        self.assertEqual(meta["collection"], "turath")
        self.assertEqual(meta["total_pages"], 1982)
        self.assertEqual(meta["death_ah"], 180)
        self.assertEqual(meta["century_h"], 2)

        page_resp = {
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "### [الكتاب لسيبويه (٢ ‏/ ٦٥)](https://turath.io/book/23018?page=500)\n"
                            "- **Koleksi**: مكتبة تراث (Turath) (`turath`)\n"
                            "- **Penulis**: سيبويه\n"
                            "- **Halaman**: 500 / 1982 | Bab: باب الابتداء\n"
                            "- **Sumber**: 3 cache SQLite, 0 live fetch\n\n"
                            "---\n"
                            "#### Halaman 499 — ٢ \u200f/ ٦٤ *(konteks)*\n"
                            "_(Halaman kosong atau tidak memiliki teks OCR)_\n\n"
                            "---\n"
                            "#### Halaman 500 — ٢ \u200f/ ٦٥ *(halaman target)*\n"
                            "وزعم يونس أن من العرب من يقول هذا باب علم ما الكلم من العربية.\n\n"
                            "---\n"
                            "#### Halaman 501 — ص٦٦ *(konteks)*\n"
                            "والكلم اسم وفعل وحرف جاء لمعنى ليس باسم ولا فعل في كلام العرب.\n"
                        ),
                    }
                ]
            }
        }
        pages, total = shamela_bulk_export._parse_turath_get_page_result(page_resp)
        self.assertEqual(total, 1982)
        self.assertEqual(len(pages), 3)
        self.assertEqual(pages[0][:4], (499, 2, 64, ""))
        self.assertEqual(pages[1][:3], (500, 2, 65))
        self.assertEqual(pages[1][4], "باب الابتداء")
        self.assertEqual(pages[2][:3], (501, 1, 66))

    def test_turath_batch_window_export_checkpoint_and_resume(self) -> None:
        calls: list[tuple[str, dict]] = []

        def fake_mcp_call(url, tool_name, arguments, token=None, timeout=15.0, provider_label="Shamela MCP"):
            calls.append((tool_name, dict(arguments)))
            if tool_name == "turath_portal_get_book":
                return {
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "### [صلاة الغائب](https://turath.io/book/1723)\n"
                                    "- **Book ID**: 1723\n"
                                    "- **Koleksi**: مكتبة تراث (Turath) (`turath`)\n"
                                    "- **Penulis**: [حسام الدين عفانة](https://turath.io/author/596) (Author ID 596)\n"
                                    "- **Jumlah Halaman**: 15\n"
                                ),
                            }
                        ]
                    }
                }
            if tool_name == "turath_portal_get_page":
                center = int(arguments["page"])
                ctx_w = int(arguments.get("context", 0))
                lo = max(1, center - ctx_w)
                hi = min(15, center + ctx_w)
                chunks = [
                    f"### [صلاة الغائب](https://turath.io/book/1723?page={center})",
                    "- **Koleksi**: مكتبة تراث (Turath) (`turath`)",
                    "- **Penulis**: حسام الدين عفانة",
                    f"- **Halaman**: {center} / 15 | Bab: المقدمة",
                    "",
                ]
                for p in range(lo, hi + 1):
                    kind = "halaman target" if p == center else "konteks"
                    chunks.append("---")
                    chunks.append(f"#### Halaman {p} — {p + 3} *({kind})*")
                    chunks.append(f"بسم الله الرحمن الرحيم هذه صفحة رقم {p} من كتاب صلاة الغائب الفقهي.")
                    chunks.append("")
                return {"result": {"content": [{"type": "text", "text": "\n".join(chunks)}]}}
            raise AssertionError(f"Unexpected tool: {tool_name}")

        ctx, saved_cp, _ = _make_ctx(
            self.tmp_path / "turath_run",
            params={
                "source": "turath_mcp",
                "book_ids": ["1723"],
                "max_pages": 15,
                "turath_context_window": 5,
                "checkpoint_interval_pages": 10,
                "formats": ["jsonl", "markdown"],
                "soft_slice_minutes": 0,
            },
            tokens={"turath_mcp_url": "https://turath.example/mcp"},
        )

        with (
            mock.patch.object(shamela_bulk_export, "_mcp_call", side_effect=fake_mcp_call),
            mock.patch.object(shamela_bulk_export, "TURATH_DELAY_MAX_SEC", 0.0),
        ):
            res = shamela_bulk_export.run(ctx)

        self.assertIsNone(res)
        # 15 pages with context=5 (11 pages/req) should take 1 get_book + 2 get_page calls
        page_calls = [c for c in calls if c[0] == "turath_portal_get_page"]
        self.assertEqual(len(page_calls), 2)
        self.assertEqual(page_calls[0][1]["page"], 6)
        self.assertEqual(page_calls[1][1]["page"], 15)

        jsonl_lines = (ctx.output_dir / "corpus.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(jsonl_lines), 15)
        first = json.loads(jsonl_lines[0])
        self.assertEqual(first["source_type"], "turath")
        self.assertEqual(first["source_file"], "turath:1723")
        self.assertEqual(first["page_id"], 1)
        self.assertEqual(first["page"], 4)

        md = (ctx.output_dir / "book_1723.md").read_text(encoding="utf-8")
        self.assertIn("## [ج 1 / ص 4]", md)
        self.assertIn('source: "turath_mcp"', md)

        manifest = json.loads((ctx.output_dir / "index_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["source"], "turath_mcp")
        self.assertEqual(manifest["total_records"], 15)
        self.assertTrue(len(saved_cp) >= 1)

    def test_turath_missing_url_fails_fast_and_runner_skips_drive_input(self) -> None:
        ctx, _, _ = _make_ctx(
            self.tmp_path / "turath_no_url",
            params={"source": "turath_mcp", "book_ids": ["1723"]},
            tokens={},
        )
        with self.assertRaises(RuntimeError) as err:
            shamela_bulk_export.run(ctx)
        self.assertIn("TURATH_MCP_URL", str(err.exception))

        self.assertTrue(
            colab_runner._should_skip_drive_input_download("shamela_bulk_export", {"source": "turath_mcp"})
        )
        self.assertTrue(
            colab_runner._should_skip_drive_input_download("shamela_bulk_export", {"source": "shamela_mcp"})
        )
        self.assertFalse(
            colab_runner._should_skip_drive_input_download("shamela_bulk_export", {"source": "drive_dump"})
        )


if __name__ == "__main__":
    unittest.main()
