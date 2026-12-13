"""Unit tests for v1.7 Zone 3 Turats: isolated vLLM venv/worker, Meja K (lab_vllm_linguistic_miner), and Meja F (lab_balaghah_rhetoric)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT / "runner", REPO_ROOT / "runner" / "workers", REPO_ROOT / "recipes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bootstrap_hub  # noqa: E402
import lab_balaghah_rhetoric  # noqa: E402
import lab_vllm_linguistic_miner  # noqa: E402
import uv_env  # noqa: E402
import vllm_batch_worker  # noqa: E402


class _FakeDriveIO:
    def __init__(self, cache_hit: bool = False) -> None:
        self.cache_hit = cache_hit
        self.synced_bundles: list[str] = []
        self.uploaded_bundles: list[str] = []
        self.uploaded_files: list[str] = []
        self.drive_folder_ids = {"checkpoints": "fld_ckpt", "outputs": "fld_out"}
        self.archive_ext = ".tar.zst"

    def sync_cache_bundle(self, bundle_name: str, target_dir: Path) -> bool:
        self.synced_bundles.append(bundle_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        if self.cache_hit:
            py_rel = Path("Scripts/python.exe") if sys.platform.startswith("win") else Path("bin/python")
            py_path = target_dir / py_rel
            py_path.parent.mkdir(parents=True, exist_ok=True)
            py_path.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            return True
        return False

    def upload_cache_bundle_atomic(self, bundle_name: str, source_dir: Path, on_heartbeat=None) -> str:
        self.uploaded_bundles.append(bundle_name)
        return f"drive_id_{bundle_name}"

    def upload_file_resumable(self, local_path: Path, parent_id: str, name: str, mime_type: str = "") -> str:
        self.uploaded_files.append(name)
        return f"drive_file_{name}"


def _make_ctx(tmp: Path, recipe: str, recipe_opts: dict, drive_io: _FakeDriveIO | None = None):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    progress: list[tuple] = []
    checkpoints: list[dict] = []

    ctx = SimpleNamespace(
        job_id=f"job_{recipe}_01",
        recipe=recipe,
        params=recipe_opts,
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        tokens={"hf_token": "hf_test_dummy"},
        cache_hf_to_drive=drive_io is not None,
        drive_io=drive_io,
        report_progress=lambda pct, msg, level="info": progress.append((pct, msg, level)),
        load_checkpoint=lambda: {},
        save_checkpoint=lambda d: checkpoints.append(dict(d)),
    )
    return ctx, progress, checkpoints


class TestIsolatedVllmVenvAndWorker(unittest.TestCase):
    def test_vllm_constraints_file_exists_and_pins_core_deps(self):
        cpath = REPO_ROOT / "recipes" / "constraints" / "vllm.txt"
        self.assertTrue(cpath.exists())
        content = cpath.read_text(encoding="utf-8")
        for pkg in ("vllm", "pydantic", "huggingface_hub", "jsonschema"):
            self.assertIn(pkg, content)

    def test_vram_tier_auto_selection(self):
        l4 = vllm_batch_worker.select_vllm_model_profile(24.0)
        self.assertEqual(l4["tier"], "l4_24gb")
        self.assertEqual(l4["model_id"], "Qwen/Qwen2.5-14B-Instruct-AWQ")
        self.assertEqual(l4["quantization"], "awq_marlin")
        self.assertEqual(l4["dtype"], "half")

        a100_40 = vllm_batch_worker.select_vllm_model_profile(40.0)
        self.assertEqual(a100_40["tier"], "a100_40gb")
        self.assertEqual(a100_40["model_id"], "Qwen/Qwen2.5-32B-Instruct-AWQ")

        a100_80 = vllm_batch_worker.select_vllm_model_profile(80.0)
        self.assertEqual(a100_80["tier"], "a100_80gb")
        self.assertEqual(a100_80["model_id"], "Qwen/Qwen2.5-32B-Instruct-AWQ")
        self.assertEqual(a100_80["max_model_len"], 8192)

        t4 = vllm_batch_worker.select_vllm_model_profile(15.0)
        self.assertEqual(t4["tier"], "t4_16gb")
        self.assertEqual(t4["model_id"], "Qwen/Qwen2.5-7B-Instruct-AWQ")
        self.assertEqual(t4["quantization"], "awq")
        self.assertEqual(t4["dtype"], "half")

        fp8 = vllm_batch_worker.select_vllm_model_profile(24.0, requested_model_id="Qwen/Qwen2.5-14B-Instruct-FP8")
        self.assertEqual(fp8["quantization"], "fp8")

    def test_parse_and_validate_json_output(self):
        schema = lab_vllm_linguistic_miner.PRESET_SPECS["ilal_nahwiyyah"]["json_schema"]
        raw_ok = '```json\n{"has_ilal": true, "items": [{"rule_topic": "رفع الفاعل", "illah_type": "qiyas", "illah_text": "للتمييز بين الفاعل والمفعول", "example_quote": "ضرب زيد عمرا"}]}\n```'
        parsed, err = vllm_batch_worker.parse_and_validate_json_output(raw_ok, json_schema=schema)
        self.assertIsNone(err)
        assert parsed is not None
        self.assertTrue(parsed["has_ilal"])
        self.assertEqual(len(parsed["items"]), 1)

        raw_bad_schema = '{"has_ilal": true, "items": [{"rule_topic": "x", "illah_type": "invalid_enum"}]}'
        _, err_bad = vllm_batch_worker.parse_and_validate_json_output(raw_bad_schema, json_schema=schema)
        self.assertIsNotNone(err_bad)

        _, err_empty = vllm_batch_worker.parse_and_validate_json_output("", json_schema=schema)
        self.assertEqual(err_empty, "empty_output")

    def test_ensure_vllm_venv_uses_drive_cache_and_isolated_build(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            # Case 1: Cache hit restores /tmp/venv_vllm without calling ensure_recipe_venv
            dio_hit = _FakeDriveIO(cache_hit=True)
            with mock.patch.object(uv_env, "ensure_recipe_venv") as mock_ensure:
                py_bin = uv_env.ensure_vllm_venv(drive_io=dio_hit, venv_root=tmp)
                self.assertTrue(py_bin.exists())
                self.assertIn("vllm_env", dio_hit.synced_bundles)
                mock_ensure.assert_not_called()

            # Case 2: Cache miss calls ensure_recipe_venv(system_site_packages=False) & uploads bundle
            dio_miss = _FakeDriveIO(cache_hit=False)
            fake_py = tmp / "venv_vllm_miss" / "python"
            fake_py.parent.mkdir(parents=True, exist_ok=True)
            fake_py.write_text("", encoding="utf-8")
            with mock.patch.object(uv_env, "ensure_recipe_venv", return_value=fake_py) as mock_ensure:
                py_bin = uv_env.ensure_vllm_venv(
                    drive_io=dio_miss,
                    venv_root=tmp,
                    venv_name="venv_vllm_miss",
                )
                self.assertEqual(py_bin, fake_py)
                mock_ensure.assert_called_once()
                _, kwargs = mock_ensure.call_args
                self.assertFalse(kwargs["system_site_packages"])
                self.assertIn("vllm_env", dio_miss.uploaded_bundles)

    def test_bootstrap_hub_supports_vllm_env_warm_cache(self):
        self.assertIn("vllm_env", bootstrap_hub.WARM_CACHE_SPECS)
        self.assertEqual(bootstrap_hub.WARM_CACHE_SPECS["vllm_env"]["kind"], "uv_venv")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO(cache_hit=False)
            ctx, _, _ = _make_ctx(tmp, "bootstrap_hub", {"warm_caches": ["vllm_env"]}, drive_io=dio)
            with mock.patch.object(bootstrap_hub, "ensure_recipe_venv") as mock_ensure:
                detail = bootstrap_hub.warm_named_cache(ctx, "vllm_env")
                self.assertEqual(detail["status"], "warmed_and_uploaded")
                self.assertEqual(detail["bundle"], "vllm_env.tar.zst")
                mock_ensure.assert_called_once()
                self.assertIn("vllm_env", dio.uploaded_bundles)


class TestMejaKVllmLinguisticMiner(unittest.TestCase):
    def test_schema_validation_presets_and_custom_schema(self):
        for preset in ("ilal_nahwiyyah", "syawahid_syiriyyah", "speech_acts"):
            spec = lab_vllm_linguistic_miner.resolve_task_spec(preset)
            self.assertEqual(spec["preset"], preset)
            self.assertEqual(spec["json_schema"]["type"], "object")
            self.assertIn("items", spec["json_schema"]["properties"])

        custom = {
            "type": "object",
            "properties": {
                "terms": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["terms"],
        }
        spec_c = lab_vllm_linguistic_miner.resolve_task_spec(
            "custom_schema",
            custom_json_schema=custom,
            custom_instruction="Extract Usul al-Fiqh terms.",
        )
        self.assertEqual(spec_c["json_schema"], custom)
        self.assertIn("Usul al-Fiqh", spec_c["system_prompt"])

        with self.assertRaises(ValueError):
            lab_vllm_linguistic_miner.resolve_task_spec("custom_schema", custom_json_schema=None)
        with self.assertRaises(ValueError):
            lab_vllm_linguistic_miner.resolve_task_spec("custom_schema", custom_json_schema={"type": "array"})
        with self.assertRaises(ValueError):
            lab_vllm_linguistic_miner.resolve_task_spec("unknown_preset")

    def test_meja_k_end_to_end_with_mocked_uv_env_and_worker_subprocess(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO(cache_hit=True)
            ctx, progress, checkpoints = _make_ctx(
                tmp,
                "lab_vllm_linguistic_miner",
                {
                    "task_preset": "ilal_nahwiyyah",
                    "model_id": "Qwen/Qwen2.5-14B-Instruct-AWQ",
                    "max_pages": 10,
                },
                drive_io=dio,
            )
            sample_pages = [
                {
                    "page_id": "sibawayh_p001",
                    "book_title": "الكتاب",
                    "author": "سيبويه",
                    "century_h": 2,
                    "vol": 1,
                    "page": 14,
                    "text": "وإنما رفع الفاعل ونصب المفعول للفرق بينهما، ولأن الفاعل واحد والمفاعيل كثيرة.",
                },
                {
                    "page_id": "sibawayh_p002",
                    "book_title": "الكتاب",
                    "author": "سيبويه",
                    "century_h": 2,
                    "vol": 1,
                    "page": 15,
                    "text": "والتخفيف علة شائعة في كلام العرب عند توالي الحركات استثقالاً للجمع بينها.",
                },
            ]
            (ctx.input_dir / "sibawayh.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in sample_pages) + "\n",
                encoding="utf-8",
            )

            class _FakePopen:
                def __init__(self, cmd, **kwargs):
                    self.cmd = cmd
                    cfg_path = Path(cmd[2])
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                    out_jsonl = Path(cfg["output_jsonl"])
                    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    records = [
                        {
                            "page_id": "sibawayh_p001",
                            "book_title": "الكتاب",
                            "author": "سيبويه",
                            "century_h": 2,
                            "chapter": "",
                            "citation": "[الكتاب، ج 1 / ص 14]",
                            "source_file": "sibawayh.jsonl",
                            "parsed": {
                                "has_ilal": True,
                                "items": [
                                    {
                                        "rule_topic": "رفع الفاعل ونصب المفعول",
                                        "illah_type": "qiyas",
                                        "illah_text": "للفرق بين الفاعل والمفعول",
                                        "cited_grammarian": "سيبويه",
                                        "example_quote": "رفع الفاعل ونصب المفعول",
                                        "confidence": 0.96,
                                    }
                                ],
                            },
                            "schema_error": None,
                            "raw_response": "",
                        },
                        {
                            "page_id": "sibawayh_p002",
                            "book_title": "الكتاب",
                            "author": "سيبويه",
                            "century_h": 2,
                            "chapter": "",
                            "citation": "[الكتاب، ج 1 / ص 15]",
                            "source_file": "sibawayh.jsonl",
                            "parsed": {
                                "has_ilal": True,
                                "items": [
                                    {
                                        "rule_topic": "توالي الحركات",
                                        "illah_type": "takhfif",
                                        "illah_text": "استثقالاً للجمع بين الحركات",
                                        "cited_grammarian": "سيبويه",
                                        "example_quote": "التخفيف علة شائعة",
                                        "confidence": 0.93,
                                    }
                                ],
                            },
                            "schema_error": None,
                            "raw_response": "",
                        },
                    ]
                    out_jsonl.write_text(
                        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                        encoding="utf-8",
                    )
                    self.stdout = iter(
                        [
                            "@@COLAB_HUB_EVENT " + json.dumps({"type": "loading_model", "model_id": cfg["model_id"]}) + "\n",
                            "@@COLAB_HUB_EVENT "
                            + json.dumps(
                                {
                                    "type": "checkpoint",
                                    "completed_pages": 2,
                                    "total_pages": 2,
                                    "valid_json_count": 2,
                                    "invalid_json_count": 0,
                                    "model_id": cfg["model_id"],
                                    "tier": "l4_24gb",
                                }
                            )
                            + "\n",
                            "@@COLAB_HUB_EVENT "
                            + json.dumps(
                                {
                                    "type": "done",
                                    "status": "completed",
                                    "profile": vllm_batch_worker.select_vllm_model_profile(24.0, cfg["model_id"]),
                                    "total_pages": 2,
                                    "processed_now": 2,
                                    "valid_json_count": 2,
                                    "invalid_json_count": 0,
                                }
                            )
                            + "\n",
                        ]
                    )

                def wait(self) -> int:
                    return 0

            with (
                mock.patch.object(lab_vllm_linguistic_miner, "detect_gpu_vram_gb", return_value=24.0),
                mock.patch.object(lab_vllm_linguistic_miner, "ensure_vllm_venv", return_value=Path("/tmp/venv_vllm/bin/python")),
                mock.patch.object(lab_vllm_linguistic_miner.subprocess, "Popen", side_effect=_FakePopen),
            ):
                lab_vllm_linguistic_miner.run(ctx)

            for fname in ("extractions.jsonl", "extractions.parquet", "miner_stats.json", "report.pdf", "SUMMARY_FOR_GEMINI.md"):
                out_f = ctx.output_dir / fname
                self.assertTrue(out_f.exists(), f"Missing output artifact: {fname}")
                self.assertGreater(out_f.stat().st_size, 0)

            stats = json.loads((ctx.output_dir / "miner_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["total_pages_processed"], 2)
            self.assertEqual(stats["valid_json_pages"], 2)
            self.assertEqual(stats["total_items_extracted"], 2)
            self.assertEqual(stats["category_distribution"]["qiyas"], 1)
            self.assertEqual(stats["category_distribution"]["takhfif"], 1)
            self.assertTrue((ctx.output_dir / "extractions.parquet").read_bytes().startswith(b"PAR1"))
            self.assertGreaterEqual(len(checkpoints), 1)
            self.assertTrue(any("extractions_ckpt.jsonl" in name for name in dio.uploaded_files))


class TestMejaFBalaghahRhetoric(unittest.TestCase):
    def test_saj_detector_on_classical_arabic_rhymed_prose(self):
        # Classical rhymed prose (Maqamat-style Saj' on -ار / -ير)
        rhymed = (
            "الحمد لله الذي أبدع الأكوان باقتدار، وقدر الأرزاق في الليل والنهار، "
            "وجعل العلم نوراً للأبصار، وهدىً للمتقين الأخيار."
        )
        plain = (
            "ذهب الطالب إلى المكتبة صباحاً، وقرأ فصلاً من كتاب التاريخ، "
            "ثم كتب ملاحظات قصيرة في دفتره، وعاد إلى بيته قبل المغرب."
        )
        res_rhymed = lab_balaghah_rhetoric.detect_saj(rhymed, min_run=2)
        res_plain = lab_balaghah_rhetoric.detect_saj(plain, min_run=2)

        self.assertGreaterEqual(res_rhymed["saj_density"], 0.75)
        self.assertGreaterEqual(len(res_rhymed["chains"]), 1)
        self.assertLess(res_plain["saj_density"], res_rhymed["saj_density"])

    def test_jinas_tamm_qalb_and_naqis_on_classical_arabic_texts(self):
        # Jinas Tamm: الساعة / ساعة
        tamm_text = "ويوم تقوم الساعة يقسم المجرمون ما لبثوا غير ساعة."
        res_tamm = lab_balaghah_rhetoric.detect_jinas(tamm_text)
        self.assertGreaterEqual(res_tamm["jinas_tamm_count"], 1)

        # Jinas Qalb (Abu Tammam): الصفائح / الصحائف
        qalb_text = "بيض الصفائح لا سود الصحائف في متونهن جلاء الشك والريب."
        res_qalb = lab_balaghah_rhetoric.detect_jinas(qalb_text)
        self.assertGreaterEqual(res_qalb["jinas_naqis_count"], 1)
        self.assertTrue(any(h["subtype"] == "jinas_qalb" for h in res_qalb["naqis_examples"]))

        # Jinas Naqis (Mudari'/Lahiq): ينهون / ينأون
        naqis_text = "وهم ينهون عنه وينأون عنه."
        res_naqis = lab_balaghah_rhetoric.detect_jinas(naqis_text)
        self.assertGreaterEqual(res_naqis["jinas_naqis_count"], 1)

    def test_tibaq_ijab_salb_and_muqabalah_on_classical_arabic_texts(self):
        # Tibaq Ijab: أيقاظاً / رقود + النور / الظلمات
        ijab_text = "وتحسبهم أيقاظاً وهم رقود. وقد أخرجهم من الظلمات إلى النور."
        res_ijab = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah(ijab_text)
        self.assertGreaterEqual(res_ijab["tibaq_count"], 2)
        self.assertIn("awake_sleep", res_ijab["axis_distribution"])
        self.assertIn("light_dark", res_ijab["axis_distribution"])

        # Tibaq Salb: يعلمون / لا يعلمون
        salb_text = "قل هل يستوي الذين يعلمون والذين لا يعلمون."
        res_salb = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah(salb_text)
        self.assertTrue(any(h["subtype"] == "tibaq_salb" for h in res_salb["tibaq_examples"]))

        # Muqabalah: يضحكوا قليلاً / يبكوا كثيراً + يحل الطيبات / يحرم الخبائث
        muq_text = "فليضحكوا قليلاً وليبكوا كثيراً. ويحل لهم الطيبات ويحرم عليهم الخبائث."
        res_muq = lab_balaghah_rhetoric.detect_tibaq_and_muqabalah(muq_text)
        self.assertGreaterEqual(res_muq["muqabalah_count"], 2)

    def test_meja_f_end_to_end_deterministic_and_hybrid_majaz(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO(cache_hit=True)
            ctx, _, checkpoints = _make_ctx(
                tmp,
                "lab_balaghah_rhetoric",
                {
                    "enable_majaz_llm": True,
                    "group_by": "chapter",
                    "max_pages": 20,
                    "min_saj_run": 2,
                },
                drive_io=dio,
            )
            sample_pages = [
                {
                    "page_id": "maqamat_01",
                    "book_title": "مقامات الحريري",
                    "author": "الحريري",
                    "century_h": 6,
                    "chapter": "المقامة الصنعانية",
                    "page": 10,
                    "text": (
                        "الحمد لله الذي أبدع الأكوان باقتدار، وقدر الأرزاق في الليل والنهار، "
                        "بيض الصفائح لا سود الصحائف، فليضحكوا قليلاً وليبكوا كثيراً."
                    ),
                },
                {
                    "page_id": "jahiz_01",
                    "book_title": "البيان والتبيين",
                    "author": "الجاحظ",
                    "century_h": 3,
                    "chapter": "باب البيان",
                    "page": 22,
                    "text": (
                        "والبيان اسم جامع لكل شيء كشف لك قناع المعنى، وأخرج الحق من ظلام الشبهة إلى نور اليقين."
                    ),
                },
            ]
            (ctx.input_dir / "balaghah_corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in sample_pages) + "\n",
                encoding="utf-8",
            )

            class _FakeMajazPopen:
                def __init__(self, cmd, **kwargs):
                    cfg = json.loads(Path(cmd[2]).read_text(encoding="utf-8"))
                    in_pages = json.loads(Path(cfg["pages_path"]).read_text(encoding="utf-8"))
                    first_pid = in_pages[0]["page_id"] if in_pages else "jahiz_01"
                    out_jsonl = Path(cfg["output_jsonl"])
                    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    recs = [
                        {
                            "page_id": first_pid,
                            "parsed": {
                                "has_majaz": True,
                                "items": [
                                    {
                                        "majaz_type": "istiarah",
                                        "subtype": "makniyyah",
                                        "phrase": "كشف لك قناع المعنى",
                                        "tenor_mushabbah": "المعنى",
                                        "vehicle_mushabbah_bih": "وجه مقنّع",
                                        "explanation": "استعارة مكنية تشبه المعنى بشخص يلبس قناعاً.",
                                        "confidence": 0.94,
                                    },
                                    {
                                        "majaz_type": "tasybih",
                                        "subtype": "baligh",
                                        "phrase": "نور اليقين",
                                        "tenor_mushabbah": "اليقين",
                                        "vehicle_mushabbah_bih": "النور",
                                        "explanation": "تشبيه بليغ أضيف فيه المشبه به إلى المشبه.",
                                        "confidence": 0.95,
                                    },
                                ],
                            },
                            "schema_error": None,
                        }
                    ]
                    out_jsonl.write_text(
                        "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n",
                        encoding="utf-8",
                    )
                    self.stdout = iter(
                        [
                            "@@COLAB_HUB_EVENT "
                            + json.dumps({"type": "checkpoint", "completed_pages": 2, "total_pages": 2})
                            + "\n",
                            "@@COLAB_HUB_EVENT " + json.dumps({"type": "done", "status": "completed"}) + "\n",
                        ]
                    )

                def wait(self) -> int:
                    return 0

            with (
                mock.patch.object(lab_balaghah_rhetoric, "detect_gpu_vram_gb", return_value=24.0),
                mock.patch.object(lab_balaghah_rhetoric, "ensure_vllm_venv", return_value=Path("/tmp/venv_vllm/bin/python")),
                mock.patch.object(lab_balaghah_rhetoric.subprocess, "Popen", side_effect=_FakeMajazPopen),
            ):
                lab_balaghah_rhetoric.run(ctx)

            for fname in (
                "rhetoric_profile.parquet",
                "rhetoric_examples.jsonl",
                "preview_chart.png",
                "report.pdf",
                "SUMMARY_FOR_GEMINI.md",
            ):
                out_f = ctx.output_dir / fname
                self.assertTrue(out_f.exists(), f"Missing output artifact: {fname}")
                self.assertGreater(out_f.stat().st_size, 0)

            self.assertTrue((ctx.output_dir / "rhetoric_profile.parquet").read_bytes().startswith(b"PAR1"))
            examples = [
                json.loads(line)
                for line in (ctx.output_dir / "rhetoric_examples.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            devices = {ex["device"] for ex in examples}
            self.assertIn("saj", devices)
            self.assertIn("jinas", devices)
            self.assertIn("tibaq", devices)
            self.assertIn("istiarah", devices)
            self.assertIn("tasybih", devices)
            summary_md = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("المقامة الصنعانية", summary_md)
            self.assertIn("باب البيان", summary_md)
            self.assertGreaterEqual(len(checkpoints), 1)


if __name__ == "__main__":
    unittest.main()
