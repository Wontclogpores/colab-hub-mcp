"""Wave 3 Surgical Audit & Second-Layer Anti-Regression Unit Tests (Bug #17 - Bug #34 + Backlog G2)."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "runner", ROOT / "runner" / "workers", ROOT / "recipes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import corpus_utils  # noqa: E402
import drive_io  # noqa: E402
import lab_balaghah_rhetoric  # noqa: E402
import lab_comparative_semitic  # noqa: E402
import lab_morphology_semantics  # noqa: E402
import lab_nahwu_syntax_profiler  # noqa: E402
import lab_text_alignment  # noqa: E402
import lab_turats_network  # noqa: E402
import lab_vllm_linguistic_miner  # noqa: E402
import nuqta_ocr_worker  # noqa: E402
import obsidian_semantics  # noqa: E402
import obsidian_vault_builder  # noqa: E402
import ocr_pdf_to_drive  # noqa: E402
import plot_utils  # noqa: E402
import query_semantic_index  # noqa: E402
import reporting  # noqa: E402
import vllm_batch_worker  # noqa: E402


class TestWave3Bug17And19Ocr(unittest.TestCase):
    def test_bug17_kraken_preflight_downloads_and_passes_model_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in"
            out = root / "out"
            cache = root / "cache"
            inp.mkdir()
            out.mkdir()
            cache.mkdir()
            (inp / "ms_page.png").write_bytes(b"\x89PNG\r\n\x1a\n")

            fake_py = root / "venv" / "bin" / "python"
            fake_py.parent.mkdir(parents=True)
            fake_py.write_text("", encoding="utf-8")
            fake_kraken = fake_py.parent / "kraken"
            fake_kraken.write_text("", encoding="utf-8")

            recorded_cmds = []

            def _fake_run(cmd, **kwargs):
                recorded_cmds.append(list(cmd))
                if len(cmd) >= 2 and cmd[1] == "get":
                    (cache / "kraken").mkdir(parents=True, exist_ok=True)
                    (cache / "kraken" / "arabic_best.mlmodel").write_bytes(b"M" * 4096)
                elif "ocr" in cmd:
                    out_md_idx = cmd.index("-i") + 2
                    Path(cmd[out_md_idx]).write_text("نص مخطوط عربي\n", encoding="utf-8")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            ctx = SimpleNamespace(
                input_dir=inp,
                output_dir=out,
                cache_dir=cache,
                params={"engine": "kraken", "kraken_model": "10.5281/zenodo.10592716"},
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                drive_io=None,
                report_progress=lambda *a, **k: None,
                save_checkpoint=lambda *a, **k: None,
            )

            with (
                patch.object(ocr_pdf_to_drive, "ensure_recipe_venv", return_value=fake_py),
                patch.object(ocr_pdf_to_drive.subprocess, "run", side_effect=_fake_run),
            ):
                ocr_pdf_to_drive.run(ctx)

            get_cmds = [c for c in recorded_cmds if len(c) >= 2 and c[1] == "get"]
            ocr_cmds = [c for c in recorded_cmds if "ocr" in c]
            self.assertEqual(len(get_cmds), 1)
            self.assertEqual(get_cmds[0][2], "10.5281/zenodo.10592716")
            self.assertEqual(len(ocr_cmds), 1)
            self.assertIn("-m", ocr_cmds[0])
            m_arg = ocr_cmds[0][ocr_cmds[0].index("-m") + 1]
            self.assertTrue(m_arg.endswith("arabic_best.mlmodel"))

    def test_bug19_nuqta_prompt_and_outputs_jsonl_and_warning(self) -> None:
        self.assertIn("\\n", nuqta_ocr_worker.NUQTA_OCR_PROMPT)
        self.assertIn("footnote", nuqta_ocr_worker.NUQTA_OCR_PROMPT.lower())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in"
            out = root / "out"
            cache = root / "cache"
            inp.mkdir()
            out.mkdir()
            cache.mkdir()
            (inp / "kitab.png").write_bytes(b"\x89PNG\r\n\x1a\n")

            fake_py = root / "venv" / "bin" / "python"
            fake_py.parent.mkdir(parents=True)
            fake_py.write_text("", encoding="utf-8")

            def _fake_run(cmd, **kwargs):
                out_md = Path(cmd[3])
                out_json = Path(cmd[4])
                out_md.write_text("السطر الأول\nالسطر الثاني\n", encoding="utf-8")
                out_json.write_text(
                    json.dumps(
                        [
                            {
                                "page": 1,
                                "text": "السطر الأول\nالسطر الثاني",
                                "lines": ["السطر الأول", "السطر الثاني"],
                                "arabic_char_ratio": 0.95,
                                "model_id": ocr_pdf_to_drive.NUQTA_MODEL_ID,
                            }
                        ],
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            ctx = SimpleNamespace(
                input_dir=inp,
                output_dir=out,
                cache_dir=cache,
                params={"engine": "nuqta", "outputs": ["markdown", "jsonl", "searchable_pdf"]},
                tokens={},
                checkpoint={},
                cache_hf_to_drive=False,
                drive_io=None,
                report_progress=lambda *a, **k: None,
                save_checkpoint=lambda *a, **k: None,
            )

            with (
                patch.object(ocr_pdf_to_drive, "ensure_recipe_venv", return_value=fake_py),
                patch.object(ocr_pdf_to_drive.subprocess, "run", side_effect=_fake_run),
            ):
                ocr_pdf_to_drive.run(ctx)

            jsonl_path = out / "kitab.jsonl"
            self.assertTrue(jsonl_path.is_file())
            rows = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["lines"], ["السطر الأول", "السطر الثاني"])
            summary = (out / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("searchable_pdf", summary)
            self.assertIn("WARNING", summary)


class TestWave3Bug18Heartbeat(unittest.TestCase):
    def test_upload_cache_bundle_atomic_uses_default_cache_heartbeat_callback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src"
            src.mkdir()
            (src / "payload.bin").write_bytes(b"X" * 2048)

            dio = drive_io.DriveIO(
                worker_base_url="http://localhost",
                job_id="job_hb",
                job_secret="sec",
                drive_folder_ids={"cache": "folder_cache"},
            )
            received = []
            dio.set_cache_heartbeat_callback(lambda payload: received.append(payload))

            def _slow_compress(src_dir, dst_arch, proc_ref=None, include_paths=None):
                import time

                time.sleep(0.18)
                dst_arch.write_bytes(b"archive-bytes")

            with (
                patch.object(dio, "_compress_dir", side_effect=_slow_compress),
                patch.object(dio, "upload_file_resumable", return_value={"id": "file123"}),
                patch.object(dio, "rename_file", return_value={}),
                patch.object(dio, "list_files", return_value=[]),
            ):
                fid = dio.upload_cache_bundle_atomic(
                    "test_bundle",
                    src,
                    heartbeat_interval_sec=0.05,
                )

            self.assertEqual(fid, "file123")
            self.assertGreaterEqual(len(received), 1)
            self.assertIsInstance(received[0], dict)
            self.assertEqual(received[0]["event"], "heartbeat")
            self.assertEqual(received[0]["phase"], "cache_sync")
            self.assertEqual(received[0]["cache_sync"]["bundle"], "test_bundle")
            self.assertIsNone(dio.get_active_cache_sync_telemetry())

    def test_query_semantic_index_cold_hf_predownload_emits_heartbeats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hf_dir = Path(td) / "hf"
            hb_msgs = []

            def _slow_dl(**kwargs):
                import time

                time.sleep(0.16)
                snap = hf_dir / "hub" / "models--org--demo" / "snapshots" / "abc"
                snap.mkdir(parents=True, exist_ok=True)
                (snap / "config.json").write_text("{}", encoding="utf-8")
                (snap / "model.safetensors").write_bytes(b"W" * 16)
                return str(snap)

            fake_hf = types.SimpleNamespace(snapshot_download=_slow_dl)
            with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                res = query_semantic_index._ensure_hf_model_downloaded_with_heartbeat(
                    "org/demo",
                    hf_dir,
                    report_progress=lambda pct, msg: hb_msgs.append((pct, msg)),
                    heartbeat_interval_sec=0.05,
                )

            self.assertIsNotNone(res)
            self.assertGreaterEqual(len(hb_msgs), 2)


class TestWave3Bug20And21EditorialAndAlignment(unittest.TestCase):
    def test_bug20_canonical_strip_turats_editorial_apparatus_removes_all_audit_leaks(self) -> None:
        sample = (
            "قال عبد القاهر الجرجاني في دلائل الإعجاز سنة ٤٧١ هـ: النظم توخي معاني النحو في الكلام.\n"
            "وفي ش وأ: «المبتدلة»\n"
            "١ الشعر في ديوانه المطبوع في أوروبا ٢١٣\n"
            "٣ روى الدارقطني في سننه وتخريجه في تهذيب الآثار\n"
            "٤ في المطبوعة، أ، ب: زيادة ب، د، ساقط من الأصل\n"
            "(١) الفوات: أعذاره، وانظر الفقرة السابقة عند أبي فهر ورشيد رضا\n"
            "وقد تبعت في هذا الرسم أ، وفي المطبوعة وب.\n"
            "_________\n"
            "١ حاشية أسفل الخط الفاصل.\n"
        )
        cleaned, rem_chars, rem_blocks = corpus_utils.strip_turats_editorial_apparatus(sample)
        self.assertIn("قال عبد القاهر الجرجاني في دلائل الإعجاز سنة ٤٧١ هـ", cleaned)
        self.assertIn("النظم توخي معاني النحو في الكلام", cleaned)
        for leaked in (
            "الشعر في ديوانه",
            "روى الدارقطني",
            "في المطبوعة",
            "الفوات",
            "المبتدلة",
            "وقد تبعت في هذا الرسم",
            "أسفل الخط الفاصل",
        ):
            self.assertNotIn(leaked, cleaned)
        self.assertGreater(rem_chars, 100)
        self.assertGreaterEqual(rem_blocks, 6)

        # Wrapper in lab_text_alignment & lab_balaghah_rhetoric must match canonical behavior
        a_clean, _, _ = lab_text_alignment.strip_editorial_notes(sample)
        self.assertEqual(a_clean, cleaned)
        b_clean = lab_balaghah_rhetoric._strip_editorial_footnotes(sample)
        self.assertNotIn("في المطبوعة", b_clean)
        self.assertNotIn("الفوات", b_clean)

    def test_bug21_alignment_threshold_lexical_floor_and_khutbah_filter(self) -> None:
        self.assertAlmostEqual(lab_text_alignment.DEFAULT_MIN_SEMANTIC_SIM, 0.78, places=4)
        self.assertTrue(
            lab_text_alignment.is_formulaic_khutbah_opening(
                "بسم الله الرحمن الرحيم الحمد لله رب العالمين وصلى الله على سيدنا محمد وعلى آله وصحبه أجمعين أما بعد"
            )
        )
        self.assertFalse(
            lab_text_alignment.is_formulaic_khutbah_opening(
                "إن الفصاحة لا تظهر في أفراد الكلم وإنما تظهر بالضم على طريقة مخصوصة في نظم الكلام"
            )
        )

        # Run alignment with 2 cross-book pairs:
        # (a) 0%-lexical semantic_paraphrase (sim=0.85) -> MUST be rejected in match_mode="or"
        # (b) Two formulaic khutbah openings -> MUST be rejected even with high sim
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in"
            out = root / "out"
            cache = root / "cache"
            inp.mkdir()
            out.mkdir()
            cache.mkdir()
            rows = [
                {
                    "book_id": "b1",
                    "title": "دلائل الإعجاز",
                    "page": 1,
                    "text": "بسم الله الرحمن الرحيم الحمد لله رب العالمين وصلى الله على نبينا محمد وعلى آله وصحبه أجمعين أما بعد",
                },
                {
                    "book_id": "b2",
                    "title": "الخصائص",
                    "page": 1,
                    "text": "بسم الله الرحمن الرحيم الحمد لله رب العالمين وصلى الله على سيدنا محمد وعلى آله وصحبه أجمعين أما بعد",
                },
                {
                    "book_id": "b1",
                    "title": "دلائل الإعجاز",
                    "page": 2,
                    "text": "الكناية لفظ أطلق وأريد به لازم معناه مع جواز إرادة المعنى الأصلي عند البلغاء",
                },
                {
                    "book_id": "b2",
                    "title": "الخصائص",
                    "page": 2,
                    "text": "الإدغام التقاء حرفين متماثلين في كلمة واحدة فيسكن الأول ويدغم في الثاني للتخفيف",
                },
            ]
            (inp / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )

            ctx = SimpleNamespace(
                input_dir=inp,
                output_dir=out,
                cache_dir=cache,
                params={"match_mode": "or", "min_semantic_sim": 0.78},
                tokens={},
                cache_hf_to_drive=False,
                drive_io=None,
                report_progress=lambda *a, **k: None,
            )

            def _fake_embed(texts, model, cache_dir):
                # Pair (0,1) khutbah sim=0.99, pair (2,3) 0%-lexical semantic sim=0.85, cross-pairs orthogonal
                return np.array(
                    [
                        [1.0, 0.0],
                        [0.99, 0.14],
                        [0.0, 1.0],
                        [0.5268, 0.85],
                    ],
                    dtype=np.float32,
                )

            lab_text_alignment.run(ctx, embed_fn=_fake_embed)
            data = json.loads((out / "alignments.json").read_text(encoding="utf-8"))
            self.assertEqual(data["total_alignments"], 0)


class TestWave3Bug22And23MejaA(unittest.TestCase):
    def test_bug23_no_parquet_duplication_and_no_frontmatter_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inp = root / "in"
            inp.mkdir()
            rows = [
                {"book_id": "1", "book_title": "دلائل الإعجاز", "page": 1, "century_h": 5, "is_frontmatter": True, "text": "- ب - مقدمة المحقق محمود شاكر في طبعة القاهرة ١٩٨٤ م"},
                {"book_id": "1", "book_title": "دلائل الإعجاز", "page": 2, "century_h": 5, "is_frontmatter": False, "text": "النظم هو توخي معاني النحو في الكلام العربي الفصيح."},
                {"book_id": "1", "book_title": "دلائل الإعجاز", "page": 3, "century_h": 5, "is_frontmatter": False, "text": "البيان والكناية والاستعارة من أركان البلاغة العربية."},
            ]
            (inp / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq

                pq.write_table(pa.Table.from_pylist(rows), inp / "corpus.parquet")
            except ImportError:
                pass

            passages = lab_morphology_semantics.load_corpus_passages(inp, max_passages=500)
            self.assertEqual(len(passages), 2)
            self.assertTrue(all("محمود شاكر" not in p["text"] for p in passages))

    def test_bug22_norm_alif_maqsura_stopwords_stanza_strip_and_no_shape_arabic_text(self) -> None:
        worker_src = lab_morphology_semantics._STAGE_WORKER
        self.assertIn('.replace("ى", "ي")', worker_src)
        self.assertIn('"اذا"', worker_src)
        self.assertNotIn("reporting.shape_arabic_text(", worker_src)
        self.assertIn("reporting.format_arabic_label(", worker_src)
        self.assertIn("clean_stanza_text", worker_src)
        self.assertIn("disambig-bert-unfactored-msa", worker_src)
        self.assertIn("CAMEL_TOOLS_DATA", worker_src)


class TestWave3Bug24_25_33BidiAndCharts(unittest.TestCase):
    def test_bidi_idempotency_and_pair_order_preservation(self) -> None:
        # Always verify idempotency and unified RTL pair shaping deterministically even on minimal CI
        # environments without arabic_reshaper/python-bidi installed.
        reshape_calls: list[str] = []

        def _mock_reshape(s: str) -> str:
            reshape_calls.append(s)
            # Emit a Presentation Forms-B marker alongside text so idempotency guard triggers on 2nd call
            return "\uFE8D" + s

        def _mock_get_display(s: str, base_dir=None) -> str:
            return s[::-1]

        fake_ar = types.ModuleType("arabic_reshaper")
        fake_ar.reshape = _mock_reshape
        fake_bidi = types.ModuleType("bidi")
        fake_bidi.get_display = _mock_get_display
        fake_bidi_alg = types.ModuleType("bidi.algorithm")
        fake_bidi_alg.get_display = _mock_get_display

        word = "نظم"
        with (
            patch.dict(
                sys.modules,
                {
                    "arabic_reshaper": fake_ar,
                    "bidi": fake_bidi,
                    "bidi.algorithm": fake_bidi_alg,
                },
            ),
            patch.object(plot_utils, "_matplotlib_has_native_bidi", return_value=False),
        ):
            once_ar = plot_utils.ar(word)
            calls_after_first = len(reshape_calls)
            twice_ar = plot_utils.ar(once_ar)
            self.assertEqual(once_ar, twice_ar)
            self.assertEqual(len(reshape_calls), calls_after_first)

            once_sh = reporting.shape_arabic_text(word)
            calls_after_sh = len(reshape_calls)
            twice_sh = reporting.shape_arabic_text(once_sh)
            self.assertEqual(once_sh, twice_sh)
            self.assertEqual(len(reshape_calls), calls_after_sh)

            # Pair order preservation on LTR-led line: `الرحيم / القديم` must be shaped as ONE RTL unit
            # so `القديم` sits left of `/` and `الرحيم` sits right of `/` (reading R->L: الرحيم / القديم).
            ltr_line = "- [tibaq/tibaq_ijab] [Kitab]: الرحيم / القديم — Kontras"
            shaped_pair = reporting.shape_arabic_text(ltr_line, force_ltr=True)
            self.assertIn("الرحيم / القديم", reshape_calls)
            rev_rahim = "الرحيم"[::-1]
            rev_qadim = "القديم"[::-1]
            self.assertIn(rev_rahim, shaped_pair)
            self.assertIn(rev_qadim, shaped_pair)
            self.assertLess(shaped_pair.index(rev_qadim), shaped_pair.index(rev_rahim))

        # Also verify with real arabic_reshaper + python-bidi when installed in environment
        try:
            import arabic_reshaper  # noqa: F401
            import bidi  # noqa: F401
        except ImportError:
            return

        with patch.object(plot_utils, "_matplotlib_has_native_bidi", return_value=False):
            real_once = plot_utils.ar(word)
            self.assertEqual(real_once, plot_utils.ar(real_once))
        real_sh = reporting.shape_arabic_text(word)
        self.assertEqual(real_sh, reporting.shape_arabic_text(real_sh))
        real_pair = reporting.shape_arabic_text(
            "- [tibaq/tibaq_ijab] [Kitab]: الرحيم / القديم — Kontras",
            force_ltr=True,
        )
        real_rahim = reporting.shape_arabic_text("الرحيم", force_ltr=False)
        real_qadim = reporting.shape_arabic_text("القديم", force_ltr=False)
        self.assertLess(real_pair.index(real_qadim), real_pair.index(real_rahim))

    def test_no_matplotlib_recipe_calls_shape_arabic_text_directly(self) -> None:
        recipes_dir = ROOT / "recipes"
        for py_file in sorted(recipes_dir.glob("*.py")):
            text = py_file.read_text(encoding="utf-8", errors="ignore")
            self.assertNotRegex(
                text,
                r"\bshape_arabic_text\s*\(",
                msg=f"{py_file.name} still calls shape_arabic_text() directly!",
            )

    def test_vault_theme_label_separates_ltr_prefix(self) -> None:
        with patch.object(plot_utils, "_matplotlib_has_native_bidi", return_value=False):
            lbl = obsidian_vault_builder._format_theme_bar_label(1, "النظم — المعنى")
            self.assertTrue(lbl.startswith("T1: "))
            self.assertEqual(lbl, "T1: " + plot_utils.ar("النظم — المعنى"))

    def test_meja_k_preset_tugas_no_double_parentheses(self) -> None:
        src = (ROOT / "recipes" / "lab_vllm_linguistic_miner.py").read_text(encoding="utf-8")
        self.assertIn("f\"Preset Tugas: {stats['task_preset']} — {stats['task_title']}\"", src)
        self.assertNotIn("f\"Preset Tugas: {stats['task_preset']} ({stats['task_title']})\"", src)


class TestWave3Bug26ObsidianAndSemanticQuery(unittest.TestCase):
    def test_ctfidf_rejects_single_doc_spike_and_stopwords(self) -> None:
        # 4 docs in cluster: doc 0 repeats "الضربة" 11x, while 3 docs share "البلاغة" and "البيان"
        secs = [
            SimpleNamespace(section_title="s0", text=" ".join(["الضربة"] * 11 + ["يضر", "كفى", "البلاغة", "البيان"])),
            SimpleNamespace(section_title="s1", text="البلاغة والبيان في النظم العربي"),
            SimpleNamespace(section_title="s2", text="البلاغة والبيان والإعجاز القرآني"),
            SimpleNamespace(section_title="s3", text="النظم والبيان في دلائل الإعجاز"),
        ]
        from collections import Counter

        df = Counter({"الضربة": 1, "البلاغة": 3, "البيان": 4, "النظم": 2, "الإعجاز": 2})
        label = obsidian_semantics._extract_ctfidf_theme_label(
            [0, 1, 2, 3],
            secs,
            df,
            total_docs=10,
            fallback="Theme",
        )
        self.assertNotIn("الضربة", label)
        self.assertNotIn("يضر", label)
        self.assertNotIn("كفى", label)
        self.assertIn("البيان", label)

    def test_query_semantic_index_filters_biblio_selects_subwindow_and_emits_wikilink(self) -> None:
        biblio = "بطاقة الكتاب\nالكتاب: دلائل الإعجاز\nالمؤلف: الجرجاني\nالناشر: مكتبة الخانجي\n[ترقيم الكتاب موافق للمطبوع]"
        self.assertTrue(query_semantic_index.is_shamela_biblio_card(biblio))
        self.assertFalse(query_semantic_index.is_shamela_biblio_card("النظم توخي معاني النحو في الكلام."))

        # Long 6000-char doc with relevant paragraph near the end -> sub-window must capture it!
        filler = "كلام عام في التاريخ والأدب والسير. " * 140
        target_part = "سر الإعجاز في نظم الكلام وتوخي معاني النحو عند عبد القاهر الجرجاني."
        long_doc = filler + "\n" + target_part
        win = query_semantic_index.select_best_rerank_window("معاني النحو عند الجرجاني", long_doc, window_chars=800)
        self.assertLessEqual(len(win), 850)
        self.assertIn("توخي معاني النحو", win)

        # Wikilink + note_path preserved in JSON and Markdown
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            note_dir = root / "01_Buku" / "dalail"
            note_dir.mkdir(parents=True)
            (note_dir / "001_biblio.md").write_text(
                "---\ngenerated_by: colab-hub\nbook_title: دلائل الإعجاز\n---\n" + biblio,
                encoding="utf-8",
            )
            (note_dir / "002_nazm.md").write_text(
                "---\ngenerated_by: colab-hub\nbook_title: دلائل الإعجاز\nsection_index: 2\n---\n[ج 1 / ص 81] النظم توخي معاني النحو في الكلام.",
                encoding="utf-8",
            )
            recs = query_semantic_index.load_metadata_records(root)
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["note_stem"], "002_nazm")
            self.assertEqual(recs[0]["note_path"], "01_Buku/dalail/002_nazm.md")

            res = query_semantic_index.run_semantic_queries(
                queries=["معاني النحو"],
                records=recs,
                top_k=5,
                use_reranker=False,
                embed_fn=lambda texts, m, c: np.ones((len(texts), 4), dtype=np.float32),
            )
            hit = res["queries"][0]["hits"][0]
            self.assertEqual(hit["note_path"], "01_Buku/dalail/002_nazm.md")
            self.assertTrue(str(hit["wikilink"]).startswith("[[002_nazm|"))
            md = query_semantic_index.render_query_results_markdown(res["queries"], use_reranker=False)
            self.assertIn("[[002_nazm|", md)


class TestWave3Bug27MejaH(unittest.TestCase):
    def test_bug27_bge_embed_worker_has_single_guarded_del_model(self) -> None:
        src = lab_comparative_semitic._BGE_EMBED_WORKER
        self.assertEqual(src.count("del model"), 1)
        self.assertIn('if "model" in locals() and model is not None:', src)


class TestWave3Bug28_30_32MejaF(unittest.TestCase):
    def test_bug28_no_sabu_anchor_kinayah_negation_and_adat_guard(self) -> None:
        self.assertNotIn("السبع", lab_balaghah_rhetoric.MAJAZ_SYSTEM_PROMPT)
        # Hallucinated "السبع" without predator qarinah must be dropped
        hallucinated = [
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "أشرق نور العلم في الصدور",
                "tenor_mushabbah": "العلم",
                "vehicle_mushabbah_bih": "السبع (محذوف)",
                "explanation": "استعارة مكنية شبه فيها العلم بالسبع في القوة.",
                "confidence": 0.9,
            }
        ]
        kept, counts = lab_balaghah_rhetoric.postprocess_majaz_items(
            hallucinated,
            page_text="أشرق نور العلم في الصدور واهتدى به الطلاب.",
        )
        self.assertEqual(len(kept), 0)
        self.assertEqual(counts["non_majaz_filtered_count"], 1)

        # Kinayah with negated tasybih ("لا تشبيه فيه") must NOT be dropped
        kinayah_item = [
            {
                "majaz_type": "kinayah",
                "subtype": "كناية عن صفة",
                "phrase": "طويل النجاد رفيع العماد",
                "tenor_mushabbah": "طول النجاد",
                "vehicle_mushabbah_bih": "طول القامة والسيادة",
                "explanation": "كناية عن صفة طول القامة والسيادة لا تشبيه فيه ولا استعارة.",
                "confidence": 0.92,
            }
        ]
        kept_k, _ = lab_balaghah_rhetoric.postprocess_majaz_items(
            kinayah_item,
            page_text="هو طويل النجاد رفيع العماد كثير الرماد إذا ما شتا.",
        )
        self.assertEqual(len(kept_k), 1)

        # Exemplification "مثل قولهم" and ordinary ك-word "كشف الحقائق" must NOT trigger tasybih adat
        self.assertFalse(lab_balaghah_rhetoric._has_explicit_tasybih_adat("مثل قولهم جاء زيد"))
        self.assertFalse(lab_balaghah_rhetoric._has_explicit_tasybih_adat("كشف الرجل عن مراده"))
        self.assertTrue(lab_balaghah_rhetoric._has_explicit_tasybih_adat("وجهه كالبدر المنير"))

    def test_bug30_jinas_rejects_proclitic_same_definiteness_and_saj_rejects_dual_pronoun(self) -> None:
        self.assertNotIn("منايا", lab_balaghah_rhetoric._CLASSICAL_HOMONYM_STEMS)
        res_manaya = lab_balaghah_rhetoric.detect_jinas(
            "تعرض للمنايا وهو يخشى المنايا في كل حين.",
            morph_analyzer=lambda toks: [{"lemma": "", "root": ""} for _ in toks],
        )
        self.assertEqual(res_manaya["jinas_tamm_count"], 0)

        res_saah_same_def = lab_balaghah_rhetoric.detect_jinas(
            "استعد للساعة قبل قيام الساعة في الآخرة.",
            morph_analyzer=lambda toks: [{"lemma": "", "root": ""} for _ in toks],
        )
        self.assertEqual(res_saah_same_def["jinas_tamm_count"], 0)

        res_saah_true = lab_balaghah_rhetoric.detect_jinas(
            "ويوم تقوم الساعة يقسم المجرمون ما لبثوا غير ساعة.",
            morph_analyzer=lambda toks: [{"lemma": "", "root": ""} for _ in toks],
        )
        self.assertEqual(res_saah_true["jinas_tamm_count"], 1)

        # Saj' rejects dual pronominal rhyme عذلكما / مثلكما
        self.assertIn("كما", lab_balaghah_rhetoric._SAJ_PRONOMINAL_2CHAR)
        self.assertIn("هما", lab_balaghah_rhetoric._SAJ_PRONOMINAL_2CHAR)
        saj_res = lab_balaghah_rhetoric.detect_saj("كفا عن عذلكما، فلم أر مثلكما.")
        self.assertEqual(saj_res["rhymed_clauses"], 0)

    def test_bug32_tibaq_dedup_and_majaz_drop_telemetry_invariant(self) -> None:
        tb = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah(
            "الليل والنهار يتعاقبان. الليل والنهار يتعاقبان مرة أخرى."
        )
        self.assertEqual(tb["tibaq_count"], 1)

        items = [
            {"majaz_type": "tasybih", "subtype": "تشبيه مرسل", "phrase": "وجهه كالبدر المنير", "explanation": "تشبيه مرسل واضح المعالم بأداة الكاف.", "confidence": 0.9},
            {"majaz_type": "istiarah", "phrase": "الأحbab في الدار", "explanation": "استعارة مكنية مزعومة فيها خلل.", "confidence": 0.8},
            {"majaz_type": "istiarah", "phrase": "قصير", "explanation": "قصير", "confidence": 0.8},
            {"majaz_type": "majaz_mursal", "phrase": "أرسل القائد عيونه في المدينة", "explanation": "مجاز مرسل علاقته الجزئية في الجملة.", "confidence": 0.8},
            {"majaz_type": "kinayah", "phrase": "زيد منطلق إلى السوق", "explanation": "كناية مزعومة في مثال نحوي قياسي.", "confidence": 0.8},
        ]
        kept, counts = lab_balaghah_rhetoric.postprocess_majaz_items(items)
        dropped_sum = (
            counts["language_leak_filtered_count"]
            + counts["phrase_mismatch_filtered_count"]
            + counts["persian_or_short_filtered_count"]
            + counts["device_explanation_dropped_count"]
            + counts["non_majaz_filtered_count"]
            + counts["deduped_phrase_count"]
        )
        self.assertEqual(len(items) - dropped_sum, len(kept))


class TestWave3Bug29_31_32_34MejaKAndVllm(unittest.TestCase):
    def test_bug31_english_leak_regex_catches_3char_mixed_corruption(self) -> None:
        self.assertTrue(
            vllm_batch_worker.has_language_leak_in_parsed(
                {"items": [{"illah_text": "الأحbab في النحو", "example_quote": "زيد"}]}
            )
        )
        self.assertTrue(
            vllm_batch_worker.has_language_leak_in_parsed(
                {"items": [{"illah_text": "الأموals العربية", "example_quote": "زيد"}]}
            )
        )
        self.assertFalse(
            vllm_batch_worker.has_language_leak_in_parsed(
                {"items": [{"illah_type": "qiyas", "illah_text": "علة نحوية عربية خالصة", "example_quote": "ضرب زيد عمرا"}]}
            )
        )

    def test_bug29_and_32_ilal_postprocess_prefilter_and_parity(self) -> None:
        # Genre pre-filter detects grammar+ta'lil vs poetry/biography
        self.assertTrue(
            lab_vllm_linguistic_miner.has_grammatical_talil_signal(
                "ومنع أحمد من الصرف للعلمية ووزن الفعل لأنه أشبه الفعل المضارع عند النحاة."
            )
        )
        self.assertFalse(
            lab_vllm_linguistic_miner.has_grammatical_talil_signal(
                "ولد أبو الطيب المتنبي بالكوفة وسار إلى حلب ومدح سيف الدولة بقصائد حسان."
            )
        )

        items = [
            # Valid Arabic causal illah
            {
                "rule_topic": "منع الصرف",
                "illah_type": "qiyas",
                "illah_text": "منع أحمد من الصرف للعلمية ووزن الفعل لأنه أشبه الفعل المضارع",
                "example_quote": "أحمدُ",
                "confidence": 0.92,
            },
            # Low confidence (< 0.70) -> rejected
            {
                "rule_topic": "حذف النون",
                "illah_type": "takhfif",
                "illah_text": "حذفت النون من لم يك تخفيفا لكثرة الاستعمال",
                "example_quote": "لم يكُ",
                "confidence": 0.55,
            },
            # Missing causality marker -> rejected
            {
                "rule_topic": "رفع الفاعل",
                "illah_type": "other",
                "illah_text": "الفاعل يأتي مرفوعا في الجملة الفعلية العربية",
                "example_quote": "قام زيد",
                "confidence": 0.90,
            },
            # Dangling fragment ending with ':' or '؛ لأنه' -> rejected
            {
                "rule_topic": "الشاهد الشعري",
                "illah_type": "sama",
                "illah_text": "أنشدنا في ذلك قوله: وجاءت العلة؛ لأنه",
                "example_quote": "قوله:",
                "confidence": 0.90,
            },
            # English rule_topic -> rejected
            {
                "rule_topic": "istihsan",
                "illah_type": "istihsan",
                "illah_text": "حذفت النون للتخفيف واستثقال التوالي",
                "example_quote": "لم يك",
                "confidence": 0.90,
            },
            # Language leak -> rejected
            {
                "rule_topic": "الإعراب",
                "illah_type": "qiyas",
                "illah_text": "لأنه في الأحbab يرفع الفاعل للتمييز",
                "example_quote": "زيد",
                "confidence": 0.90,
            },
        ]
        cleaned, counts = lab_vllm_linguistic_miner.postprocess_ilal_items(items)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(counts["rejected_low_confidence"], 1)
        self.assertEqual(counts["rejected_missing_causality"], 1)
        self.assertEqual(counts["rejected_dangling_fragment"], 1)
        self.assertEqual(counts["rejected_invalid_topic"], 1)
        self.assertEqual(counts["rejected_language_leak"], 1)

        # Ensure worker_cfg sets reject_language_leak=True
        src = (ROOT / "recipes" / "lab_vllm_linguistic_miner.py").read_text(encoding="utf-8")
        self.assertIn('"reject_language_leak": True', src)

    def test_bug34_vllm_worker_teardown_on_success_and_exception_and_cli_flag(self) -> None:
        self.assertEqual(
            vllm_batch_worker._resolve_cli_config_path(["w.py", "--config", "/tmp/c.json"]),
            "/tmp/c.json",
        )
        self.assertEqual(
            vllm_batch_worker._resolve_cli_config_path(["w.py", "/tmp/c.json"]),
            "/tmp/c.json",
        )

        # Test teardown runs both on success and on exception
        for should_fail in (False, True):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                pages_p = root / "pages.json"
                out_jsonl = root / "out.jsonl"
                ckpt_p = root / "ckpt.json"
                pages_p.write_text(
                    json.dumps([{"page_id": "p1", "text": "نص عربي للاختبار"}]),
                    encoding="utf-8",
                )

                shutdown_calls = []
                destroy_mp_calls = []
                destroy_dist_calls = []
                empty_cache_calls = []
                sync_calls = []

                class _FakeCore:
                    def shutdown(self):
                        shutdown_calls.append(True)

                class _FakeLLM:
                    def __init__(self, **kwargs):
                        self.llm_engine = SimpleNamespace(engine_core=_FakeCore())

                    def get_tokenizer(self):
                        return None

                    def generate(self, prompts, sp):
                        if should_fail:
                            raise RuntimeError("boom during generate")
                        return [
                            SimpleNamespace(
                                prompt_token_ids=[1, 2, 3],
                                outputs=[SimpleNamespace(text='{"has_ilal": false, "items": []}', token_ids=[4, 5])],
                            )
                        ]

                fake_vllm = types.ModuleType("vllm")
                fake_vllm.LLM = _FakeLLM
                fake_vllm.SamplingParams = lambda **kw: SimpleNamespace(**kw)
                fake_vllm_dist = types.ModuleType("vllm.distributed")
                fake_vllm_ps = types.ModuleType("vllm.distributed.parallel_state")
                fake_vllm_ps.destroy_model_parallel = lambda: destroy_mp_calls.append(True)
                fake_vllm_ps.destroy_distributed_environment = lambda: destroy_dist_calls.append(True)

                fake_torch = types.ModuleType("torch")
                fake_torch.cuda = SimpleNamespace(
                    is_available=lambda: True,
                    empty_cache=lambda: empty_cache_calls.append(True),
                    synchronize=lambda: sync_calls.append(True),
                    get_device_properties=lambda idx: SimpleNamespace(total_memory=24 * (1024**3)),
                )
                fake_torch.distributed = SimpleNamespace(is_initialized=lambda: False)

                cfg = {
                    "pages_path": str(pages_p),
                    "output_jsonl": str(out_jsonl),
                    "checkpoint_state_path": str(ckpt_p),
                    "model_id": "Qwen/Qwen3-14B-AWQ",
                    "json_schema": {"type": "object", "properties": {"has_ilal": {"type": "boolean"}, "items": {"type": "array"}}},
                    "system_prompt": "sys",
                    "user_prompt_template": "{text}",
                }

                with patch.dict(
                    sys.modules,
                    {
                        "vllm": fake_vllm,
                        "vllm.distributed": fake_vllm_dist,
                        "vllm.distributed.parallel_state": fake_vllm_ps,
                        "torch": fake_torch,
                    },
                ):
                    if should_fail:
                        with self.assertRaises(RuntimeError):
                            vllm_batch_worker.run_batch_inference(cfg)
                    else:
                        summary = vllm_batch_worker.run_batch_inference(cfg)
                        self.assertIn("elapsed_sec", summary)
                        self.assertIn("pages_per_min", summary)
                        self.assertIn("tok_per_sec", summary)

                self.assertEqual(len(shutdown_calls), 1)
                self.assertEqual(len(destroy_mp_calls), 1)
                self.assertEqual(len(destroy_dist_calls), 1)
                self.assertEqual(len(empty_cache_calls), 1)
                self.assertEqual(len(sync_calls), 1)

        # Verify all 3 vLLM callers use start_new_session + killpg
        for fname in ("lab_balaghah_rhetoric.py", "lab_vllm_linguistic_miner.py", "lab_tahqiq_stemma.py"):
            src = (ROOT / "recipes" / fname).read_text(encoding="utf-8")
            self.assertIn("start_new_session", src, msg=f"{fname} missing start_new_session")
            self.assertIn("killpg", src, msg=f"{fname} missing os.killpg teardown")


class TestWave3BacklogG2(unittest.TestCase):
    def test_meja_g_nakirah_sifah_guard_covers_advcl_and_xcomp(self) -> None:
        # "شخصا واحدًا يلقى الورى" must NOT be extracted as hal whether Stanza tags يلقى as advcl or xcomp
        for dep_tag in ("advcl", "xcomp"):
            sent_words = [
                {"id": 1, "text": "رأيتُ", "lemma": "رأى", "upos": "VERB", "head": 0, "deprel": "root", "feats": ""},
                {"id": 2, "text": "شخصا", "lemma": "شخص", "upos": "NOUN", "head": 1, "deprel": "obj", "feats": "Case=Acc|Definite=Ind"},
                {"id": 3, "text": "واحدًا", "lemma": "واحد", "upos": "ADJ", "head": 2, "deprel": "amod", "feats": "Case=Acc|Definite=Ind"},
                {"id": 4, "text": "يلقى", "lemma": "لقي", "upos": "VERB", "head": 1, "deprel": dep_tag, "feats": ""},
                {"id": 5, "text": "الورى", "lemma": "ورى", "upos": "NOUN", "head": 4, "deprel": "obj", "feats": "Definite=Def"},
            ]
            res = lab_nahwu_syntax_profiler.detect_constructions(
                sent_words,
                raw_sentence="رأيتُ شخصا واحدًا يلقى الورى",
            )
            hal_items = [c for c in res if c.get("type") == "hal"]
            self.assertEqual(hal_items, [], msg=f"False positive hal for dep={dep_tag}: {hal_items}")

    def test_turats_network_recursive_split_3plus_entities(self) -> None:
        parts = lab_turats_network._split_coordinated_entity("ابن أبي الدنيا والبيهقي والحاكم", "PERSON")
        self.assertEqual(parts, ["ابن أبي الدنيا", "البيهقي", "الحاكم"])


if __name__ == "__main__":
    unittest.main()
