"""Unit and end-to-end tests for Zone 3 (Turats) Meja H (lab_comparative_semitic)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "runner"))
if str(REPO_ROOT / "recipes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "recipes"))

import lab_comparative_semitic  # noqa: E402


class _FakeDriveIO:
    def __init__(self) -> None:
        self.synced_bundles: list[str] = []
        self.uploaded_bundles: list[str] = []

    def sync_cache_bundle(self, bundle_name: str, target_dir: Path) -> bool:
        self.synced_bundles.append(bundle_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        return True

    def upload_cache_bundle_atomic(self, bundle_name: str, source_dir: Path) -> None:
        self.uploaded_bundles.append(bundle_name)


def _make_ctx(tmp: Path, params: dict, drive_io: _FakeDriveIO | None = None):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    progress: list[tuple] = []

    def report_progress(pct, msg, level="info"):
        progress.append((pct, msg, level))

    ctx = SimpleNamespace(
        job_id="job_meja_h_01",
        recipe="lab_comparative_semitic",
        params=params,
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        tokens={},
        cache_hf_to_drive=drive_io is not None,
        drive_io=drive_io,
        report_progress=report_progress,
        load_checkpoint=lambda: {},
        save_checkpoint=lambda _d: None,
    )
    return ctx, progress


class TestMejaHComparativeSemitic(unittest.TestCase):
    def test_root_permutations_triliteral_geminate_and_quadriliteral(self):
        perms_qwl = lab_comparative_semitic.generate_root_permutations("قَوْل")
        self.assertEqual(len(perms_qwl), 6)
        self.assertEqual(perms_qwl[0], "قول")
        self.assertEqual(set(perms_qwl), {"قول", "قلو", "وقل", "ولق", "لقو", "لوق"})

        perms_qlb = lab_comparative_semitic.generate_root_permutations("قلب")
        self.assertEqual(len(perms_qlb), 6)
        self.assertIn("قبل", perms_qlb)
        self.assertIn("لبق", perms_qlb)

        perms_wdd = lab_comparative_semitic.generate_root_permutations("ودد")
        self.assertEqual(len(perms_wdd), 3)
        self.assertEqual(set(perms_wdd), {"ودد", "دود", "ددو"})

        # Quadriliteral roots are skipped in 3-letter Ishtiqaaq Akbar permutations
        # while still supported in Semitic cognate projection.
        self.assertEqual(lab_comparative_semitic.generate_root_permutations("زلزل"), [])
        proj = lab_comparative_semitic.project_arabic_root_to_semitic("زلزل", ["ar", "he", "syc"])
        self.assertEqual(proj["forms"]["ar"], "زلزل")
        self.assertEqual(proj["forms"]["he"], "זלזל")

    def test_proto_semitic_sound_laws_and_alignment(self):
        # *θ: ar ث /θ/ <-> he שׁ /ʃ/ <-> syc ܬ /t/
        aln_th_he = lab_comparative_semitic.align_semitic_cognates("ثور", "שׁור", "ar", "he")
        self.assertGreaterEqual(aln_th_he["similarity"], 0.75)
        self.assertTrue(any("*θ" in law for law in aln_th_he["sound_laws"]))

        aln_th_syc = lab_comparative_semitic.align_semitic_cognates("ثور", "ܬܘܪܐ", "ar", "syc")
        self.assertTrue(any("*θ" in law for law in aln_th_syc["sound_laws"]))

        # *ð: ar ذ /ð/ <-> he ז /z/ <-> syc ܕ /d/
        aln_dh = lab_comparative_semitic.align_semitic_cognates("ذهب", "זהב", "ar", "he")
        self.assertTrue(any("*ð" in law for law in aln_dh["sound_laws"]))
        aln_dh_syc = lab_comparative_semitic.align_semitic_cognates("ذهب", "ܕܗܒܐ", "ar", "syc")
        self.assertTrue(any("*ð" in law for law in aln_dh_syc["sound_laws"]))

        # *θʼ: ar ظ <-> he צ <-> syc ܛ
        aln_zh = lab_comparative_semitic.align_semitic_cognates("ظل", "צל", "ar", "he")
        self.assertTrue(any("*θʼ" in law for law in aln_zh["sound_laws"]))

        # *ɬʼ: ar ض <-> he צ <-> syc ܥ
        aln_dad = lab_comparative_semitic.align_semitic_cognates("ضرب", "צרב", "ar", "he")
        self.assertTrue(any("*ɬʼ" in law for law in aln_dad["sound_laws"]))

        # *ɬ: ar ش /ʃ/ <-> he שׂ /s/ <-> syc ܣ /s/
        aln_shin = lab_comparative_semitic.align_semitic_cognates("شعر", "שׂער", "ar", "he")
        self.assertTrue(any("*ɬ" in law for law in aln_shin["sound_laws"]))

        # Ge'ez Unicode Fidäl + Akkadian transliteration (hollow *qwl -> qāl / qālu, plus triliteral ktb)
        aln_gez = lab_comparative_semitic.align_semitic_cognates("قول", "ቃል", "ar", "gez")
        self.assertEqual(aln_gez["ipa_b"], "q.l")
        self.assertGreaterEqual(aln_gez["similarity"], 0.55)
        aln_gez_ktb = lab_comparative_semitic.align_semitic_cognates("كتب", "ከተበ", "ar", "gez")
        self.assertEqual(aln_gez_ktb["ipa_b"], "k.t.b")
        self.assertEqual(aln_gez_ktb["similarity"], 1.0)
        aln_akk = lab_comparative_semitic.align_semitic_cognates("قول", "qālu", "ar", "akk")
        self.assertEqual(aln_akk["ipa_b"], "q.l")

    def test_tsv_parsing_with_quoted_fields(self):
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td)
            tsv_path = inp / "cognates.tsv"
            tsv_path.write_text(
                "root_id\tproto_semitic\tar\the\tsyc\tgez\takk\tuga\tgloss\n"
                '1\t*qwl\t"قول"\t"קול"\t"ܩܠܐ"\t"ቃል"\t"qālu"\t"ql"\t"to speak, ""utter"", voice"\n'
                '2\t*θawr\t"ثور"\t"שׁור"\t"ܬܘܪܐ"\t"ሰውር"\t"šūru"\t"ṯr"\t"bull\t(ox)"\n',
                encoding="utf-8",
            )
            rows = lab_comparative_semitic.load_cognate_table(inp)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["forms"]["ar"], "قول")
            self.assertEqual(rows[0]["forms"]["uga"], "ql")
            self.assertIn('"utter"', rows[0]["gloss"])
            self.assertEqual(rows[1]["forms"]["he"], "שׁור")
            self.assertIn("\t", rows[1]["gloss"])

    def test_monte_carlo_ishtiqaaq_akbar_with_mock_embedding(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO()
            ctx, _ = _make_ctx(
                tmp,
                {
                    "mode": "both",
                    "target_roots": ["قلب", "ودد"],
                    "languages": ["ar", "he", "syc", "gez", "akk", "uga"],
                    "n_permutations": 200,
                    "max_corpus_entries": 500,
                },
                drive_io=dio,
            )

            # Synthetic Lisan al-'Arab lexicon entries + rich background vocabulary for null pool
            bg_words = [
                "شمس", "قمر", "نجم", "ماء", "بحر", "جبل", "شجر", "حجر",
                "ذهب", "فضة", "سيف", "رمح", "فرس", "طير", "سماء", "أرض",
                "ليل", "نهار", "علم", "حكم", "عدل", "صدق", "نور", "روح",
            ]
            qlb_seed_texts = [
                ("قلب", "القلب تحويل الشيء عن وجهه، وقد قلبه يقلبه قلبا."),
                ("قبل", "أقبل عليه إقبالا وتقابل القوم في المجال."),
                ("لقب", "اللقب النبز، ولقبه تلقيبا بذلك."),
                ("لبق", "اللبق الحاذق اللطيف، رجل لبيق يلبق بالأمر."),
                ("بقل", "البقل نبات الأرض، أبقل المكان وكثر بقله."),
                ("بلق", "بلق الباب فتحه كله، وانبلق الشيء وتبلق."),
            ]
            records = []
            pg_counter = 101
            for _perm, txt in qlb_seed_texts:
                for rep_i in range(5):
                    records.append(
                        {
                            "book_id": "lisan",
                            "book_title": "لسان العرب",
                            "vol": 1,
                            "page": pg_counter,
                            "page_id": f"lisan_1_{pg_counter}",
                            "text": f"{txt} (شاهد رقم {rep_i + 1})",
                        }
                    )
                    pg_counter += 1
            records.extend(
                [
                    {
                        "book_id": "lisan",
                        "book_title": "لسان العرب",
                        "vol": 3,
                        "page": 45,
                        "page_id": "lisan_3_45",
                        "text": "الود المحبة، وده يوده ودا ومودة وتودد إليه.",
                    },
                    {
                        "book_id": "lisan",
                        "book_title": "لسان العرب",
                        "vol": 3,
                        "page": 46,
                        "page_id": "lisan_3_46",
                        "text": "الدود معروف، ودود الطعام إذا وقع فيه الدود.",
                    },
                ]
            )
            for idx, w in enumerate(bg_words, start=200):
                records.append(
                    {
                        "book_id": "lisan",
                        "book_title": "لسان العرب",
                        "vol": 2,
                        "page": idx,
                        "text": f"باب {w} في اللغة: ذكر أهل اللغة معنى {w} واستعماله في الكلام.",
                    }
                )
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

            # Mock embeddings:
            # - All 'قلب' permutations cluster tightly near axis 0 (simulating strong semantic cohesion)
            # - All 'ودد' permutations split into orthogonal axes
            # - Background contexts spread orthogonally across remaining dims
            dim = 64
            qlb_markers = ("قلب", "قبل", "لقب", "لبق", "بقل", "بلق")
            wdd_markers = ("ود", "دود")

            def fake_embed(texts: list[str], _model: str, _cache_dir: Path) -> np.ndarray:
                vecs = []
                for idx, txt in enumerate(texts):
                    v = np.zeros(dim, dtype=np.float32)
                    if any(tok in txt for tok in qlb_markers):
                        v[0] = 1.0
                        v[1 + (idx % 3)] = 0.08
                    elif any(tok in txt for tok in wdd_markers):
                        v[4 + (idx % 2)] = 1.0
                    else:
                        v[6 + (idx % (dim - 6))] = 1.0
                    v /= np.linalg.norm(v)
                    vecs.append(v)
                return np.vstack(vecs)

            lab_comparative_semitic.run(ctx, embed_fn=fake_embed)

            self.assertIn("qwen3-embedding-4b", dio.synced_bundles)
            for fname in (
                "cognate_matrix.parquet",
                "semitic_analysis.json",
                "ishtiqaaq_stats.parquet",
                "preview_chart.png",
                "report.pdf",
                "SUMMARY_FOR_GEMINI.md",
            ):
                p = ctx.output_dir / fname
                self.assertTrue(p.exists(), f"Missing output {fname}")

            chart_bytes = (ctx.output_dir / "preview_chart.png").read_bytes()
            self.assertTrue(chart_bytes.startswith(b"\x89PNG"))
            self.assertLessEqual(len(chart_bytes), 256 * 1024)

            pdf_bytes = (ctx.output_dir / "report.pdf").read_bytes()
            self.assertTrue(pdf_bytes.startswith(b"%PDF"))

            analysis = json.loads((ctx.output_dir / "semitic_analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(analysis["mode"], "both")
            self.assertEqual(analysis["embedding_backend"], "custom_embed_fn")
            self.assertGreater(analysis["cognate_alignment"]["pairs_count"], 0)
            qlb_res = next(r for r in analysis["ishtiqaaq_akbar"]["roots"] if r["root"] == "قلب")
            self.assertEqual(qlb_res["active_permutations"], 6)
            self.assertGreater(qlb_res["cohesion_score"], 0.9)
            self.assertGreater(qlb_res["z_score"], 2.0)
            self.assertGreater(qlb_res["cohens_d"], 2.0)
            self.assertNotAlmostEqual(qlb_res["cohens_d"], qlb_res["z_score"], places=3)
            self.assertLess(qlb_res["p_value"], 0.05)
            self.assertTrue(qlb_res["significant_05"])
            self.assertIn("لسان العرب", qlb_res["representative_citation"])
            self.assertIn("ج 1 / ص", qlb_res["representative_citation"])

            summary_md = (ctx.output_dir / "SUMMARY_FOR_GEMINI.md").read_text(encoding="utf-8")
            self.assertIn("Ishtiqāq Akbar Statistical Table", summary_md)
            self.assertIn("| `قلب` |", summary_md)
            self.assertIn("p-value", summary_md)

    def test_cpu_tfidf_fallback_and_cognate_only_mode(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _ = _make_ctx(
                tmp,
                {
                    "mode": "both",
                    "target_roots": ["قول", "رئة"],
                    "languages": ["ar", "he", "syc"],
                    "n_permutations": 100,
                },
            )
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(
                    json.dumps(r, ensure_ascii=False)
                    for r in [
                        {"book_id": "1", "book_title": "الخصائص", "vol": 1, "page": 5, "text": "القول كلام، ولقو ووقل وقلو ولوق."},
                        {"book_id": "1", "book_title": "الخصائص", "vol": 1, "page": 6, "text": "الشمس والقمر والنجوم والبحر والجبل."},
                        {"book_id": "1", "book_title": "الخصائص", "vol": 1, "page": 7, "text": "الماء والنار والهواء والتراب والحجر."},
                        {"book_id": "1", "book_title": "الخصائص", "vol": 1, "page": 8, "text": "العلم والحكمة والعدل والصدق والنور."},
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with mock.patch.object(lab_comparative_semitic, "_has_cuda_device", return_value=False):
                lab_comparative_semitic.run(ctx)

            analysis = json.loads((ctx.output_dir / "semitic_analysis.json").read_text(encoding="utf-8"))
            self.assertEqual(analysis["embedding_backend"], "tfidf_cpu_fallback")
            self.assertEqual(analysis["cognate_alignment"]["entries_count"], 2)
            self.assertTrue((ctx.output_dir / "cognate_matrix.parquet").exists())
            self.assertTrue((ctx.output_dir / "ishtiqaaq_stats.parquet").exists())

    def test_morphological_root_extractor_rejects_false_subsequence_matches(self):
        # Must NOT match false subsequence permutations (قالوا->قلو, وقيل->وقل, كتبت->كبت)
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("قالوا", use_camel=False), "قول")
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("وقيل", use_camel=False), "قول")
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("كتبت", use_camel=False), "كتب")

        # Positive matches for genuine permutation forms
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("مقلي", use_camel=False), "قلو")
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("الوقل", use_camel=False), "وقل")
        self.assertEqual(lab_comparative_semitic.extract_arabic_root("مكبوت", use_camel=False), "كبت")
        for perm in ("قلب", "قبل", "لقب", "لبق", "بقل", "بلق"):
            self.assertEqual(lab_comparative_semitic.extract_arabic_root(perm, use_camel=False), perm)

    def test_passage_dedup_and_min_contexts_per_perm_threshold(self):
        # A single passage containing tokens from 2 permutations must enter at most 1 permutation
        records = [
            {
                "page_id": "shared_p1",
                "citation": "[ص 1]",
                "text": "القلب والقبول: قلب يقلب قلبا، وأقبل إقبالا.",
            },
        ]
        # Add 5 distinct passages for 'قلب' and 4 distinct passages for 'قبل' (< min_contexts_per_perm=5)
        for i in range(5):
            records.append({"page_id": f"qlb_{i}", "citation": f"[ص {i+10}]", "text": f"قلب الشيء قلبا {i}"})
        for i in range(4):
            records.append({"page_id": f"qbl_{i}", "citation": f"[ص {i+20}]", "text": f"أقبل الرجل إقبالا {i}"})

        grouped, _counts, _bg = lab_comparative_semitic._extract_contexts_from_corpus(records, target_roots=["قلب"])
        seen_ids: list[str] = []
        for _perm, items in grouped["قلب"].items():
            for it in items:
                seen_ids.append(it["passage_id"])
        self.assertEqual(len(seen_ids), len(set(seen_ids)), "passage_id duplicated across permutations")

        # Verify min_contexts_per_perm >= 5 excludes 'قبل' (4 contexts) when run end-to-end
        with tempfile.TemporaryDirectory() as td:
            ctx, _ = _make_ctx(Path(td), {"mode": "ishtiqaaq_akbar", "target_roots": ["قلب"], "n_permutations": 100})
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            with mock.patch.object(lab_comparative_semitic, "_has_cuda_device", return_value=False):
                lab_comparative_semitic.run(ctx)
            analysis = json.loads((ctx.output_dir / "semitic_analysis.json").read_text(encoding="utf-8"))
            qlb_res = analysis["ishtiqaaq_akbar"]["roots"][0]
            self.assertEqual(qlb_res["active_permutations"], 1)
            by_perm = {p["permutation"]: p for p in qlb_res["permutations"]}
            self.assertTrue(by_perm["قلب"]["included_in_cohesion"])
            self.assertFalse(by_perm["قبل"]["included_in_cohesion"])

    def test_curated_lexicon_fixes_and_cognate_status_nulls(self):
        qlb = lab_comparative_semitic.project_arabic_root_to_semitic("قلب", ["ar", "he", "syc", "gez", "akk", "uga"])
        self.assertEqual(qlb["forms"]["ar"], "قلب")
        for lang in ("he", "syc", "gez", "akk", "uga"):
            self.assertIsNone(qlb["forms"][lang])
            self.assertEqual(qlb["cognate_status"][lang], "unattested")

        lbb = lab_comparative_semitic.project_arabic_root_to_semitic("لبب", ["ar", "he", "syc", "gez", "akk", "uga"])
        self.assertEqual(lbb["forms"]["he"], "לבב")
        self.assertEqual(lbb["forms"]["syc"], "ܠܒܐ")
        self.assertEqual(lbb["forms"]["gez"], "ልብ")
        self.assertEqual(lbb["forms"]["akk"], "libbu")
        self.assertEqual(lbb["cognate_status"]["akk"], "inherited")

        ilm = lab_comparative_semitic.project_arabic_root_to_semitic("علم", ["ar", "he", "syc", "gez", "akk", "uga"])
        self.assertIsNone(ilm["forms"]["akk"])
        self.assertEqual(ilm["cognate_status"]["akk"], "unattested")

        ktb = lab_comparative_semitic.project_arabic_root_to_semitic("كتب", ["ar", "he", "syc", "gez", "akk", "uga"])
        self.assertIsNone(ktb["forms"]["akk"])
        self.assertEqual(ktb["cognate_status"]["akk"], "unattested")

    def test_arabic_anchor_disambiguates_ayn_vs_ghayn_and_strips_affixes(self):
        # Consonantal skeleton strips Syriac -ā, Hebrew matres lectionis, Akkadian -etu
        self.assertEqual(lab_comparative_semitic.extract_consonantal_root_skeleton("ܥܠܡܐ", "syc"), ["ʕ", "l", "m"])
        self.assertEqual(lab_comparative_semitic.extract_consonantal_root_skeleton("עולם", "he"), ["ʕ", "l", "m"])
        self.assertEqual(lab_comparative_semitic.extract_consonantal_root_skeleton("erṣetu", "akk"), ["r", "sˤ"])

        # Arabic anchor 'ع' vs 'غ' disambiguates PS *ʕ vs PS *ɣ in he/syc/gez
        aln_ilm = lab_comparative_semitic.align_semitic_cognates("עולם", "ܥܠܡܐ", "he", "syc", anchor_ar="علم")
        self.assertEqual(aln_ilm["aligned_pairs"][0]["ps_rule"], "*ʕ")
        aln_grb = lab_comparative_semitic.align_semitic_cognates("ערב", "ܥܪܒܐ", "he", "syc", anchor_ar="غرب")
        self.assertEqual(aln_grb["aligned_pairs"][0]["ps_rule"], "*ɣ")

    def test_vectorized_monte_carlo_speed_and_distinct_cohens_d(self):
        import time

        rng = np.random.default_rng(42)
        bg = lab_comparative_semitic._l2_normalize_rows(rng.normal(size=(500, 1024)).astype(np.float32))
        cluster = lab_comparative_semitic._l2_normalize_rows(
            np.tile(np.eye(1, 1024, 0, dtype=np.float32), (6, 1))
            + 0.05 * rng.normal(size=(6, 1024)).astype(np.float32)
        )
        t0 = time.perf_counter()
        results = [
            lab_comparative_semitic.run_monte_carlo_cohesion_test(
                cluster, bg, n_permutations=500, seed=123 + i
            )
            for i in range(4)
        ]
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0, f"4x500x6 Monte Carlo took {elapsed:.3f}s (>= 1.0s)")
        for res in results:
            self.assertGreater(abs(res["cohens_d"] - res["z_score"]), 0.1)

    def test_checkpoint_resume_timings_granular_progress_and_t4_threads(self):
        import os

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            dio = _FakeDriveIO()
            saved_ckpts: list[dict] = []
            ctx, progress = _make_ctx(
                tmp,
                {
                    "mode": "ishtiqaaq_akbar",
                    "target_roots": ["قلب", "قول"],
                    "n_permutations": 500,
                },
                drive_io=dio,
            )
            ctx.gpu_profile = "t4"
            ctx.save_checkpoint = lambda d: saved_ckpts.append(dict(d))

            records = []
            for idx, txt in enumerate(
                [
                    "القلب تحويل الشيء عن وجهه وقد قلبه قلبا",
                    "أقبل عليه إقبالا وتقابل القوم",
                    "اللقب النبز ولقبه تلقيبا",
                    "اللبق الحاذق اللطيف يلبق بالأمر",
                    "القول كلام وقوله يقال قولا",
                    "الشمس والقمر والنجوم والبحر",
                    "الماء والنار والهواء والتراب",
                    "العلم والحكمة والعدل والصدق",
                ]
            ):
                for rep in range(5):
                    records.append(
                        {
                            "book_id": "1",
                            "book_title": "لسان العرب",
                            "vol": 1,
                            "page": idx * 10 + rep + 1,
                            "page_id": f"p_{idx}_{rep}",
                            "text": f"{txt} {rep}",
                        }
                    )
            (ctx.input_dir / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )

            embed_calls = 0

            def fake_embed(texts: list[str], _model: str, _cache_dir: Path) -> np.ndarray:
                nonlocal embed_calls
                embed_calls += 1
                rng = np.random.default_rng(7)
                return lab_comparative_semitic._l2_normalize_rows(
                    rng.normal(size=(len(texts), 32)).astype(np.float32)
                )

            lab_comparative_semitic.run(ctx, embed_fn=fake_embed)
            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "2")
            self.assertEqual(os.environ.get("MKL_NUM_THREADS"), "2")
            self.assertEqual(embed_calls, 1)
            self.assertTrue((ctx.output_dir / "embeddings_cache.npz").exists())
            self.assertTrue((ctx.output_dir / "_checkpoint.json").exists())
            self.assertTrue(any(c.get("stage") == "embeddings_ready" for c in saved_ckpts))

            pcts = [p[0] for p in progress]
            self.assertIn(82, pcts)
            self.assertIn(85, pcts)
            self.assertIn(94, pcts)
            self.assertIn(95, pcts)

            analysis = json.loads((ctx.output_dir / "semitic_analysis.json").read_text(encoding="utf-8"))
            for key in ("t_cache_sync_s", "t_embed_target_s", "t_embed_bg_s", "t_monte_carlo_s", "embedding_device"):
                self.assertIn(key, analysis)

            # Resume from checkpoint must skip sync_cache_bundle and embed_fn
            dio.synced_bundles.clear()
            ctx_resume, _ = _make_ctx(
                tmp,
                {
                    "mode": "ishtiqaaq_akbar",
                    "target_roots": ["قلب", "قول"],
                    "n_permutations": 500,
                },
                drive_io=dio,
            )
            ctx_resume.checkpoint = saved_ckpts[-1]
            lab_comparative_semitic.run(ctx_resume, embed_fn=fake_embed)
            self.assertEqual(embed_calls, 1)
            self.assertEqual(dio.synced_bundles, [])

    def test_monte_carlo_soft_timeout_raises_explicit_error(self):
        rng = np.random.default_rng(9)
        bg = lab_comparative_semitic._l2_normalize_rows(rng.normal(size=(60, 16)).astype(np.float32))
        cluster = lab_comparative_semitic._l2_normalize_rows(rng.normal(size=(4, 16)).astype(np.float32))
        with self.assertRaises(TimeoutError) as err_ctx:
            lab_comparative_semitic.run_monte_carlo_cohesion_test(
                cluster, bg, n_permutations=200, timeout_sec=-1.0, root_label="قلب"
            )
        self.assertIn("soft timeout", str(err_ctx.exception).lower())


if __name__ == "__main__":
    unittest.main()
