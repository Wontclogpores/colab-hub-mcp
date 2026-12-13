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
            records = [
                {
                    "book_id": "lisan",
                    "book_title": "لسان العرب",
                    "vol": 1,
                    "page": 101,
                    "text": "القلب تحويل الشيء عن وجهه، وقد قلبه يقلبه قلبا.",
                },
                {
                    "book_id": "lisan",
                    "book_title": "لسان العرب",
                    "vol": 1,
                    "page": 102,
                    "text": "أقبل عليه إقبالا وتقابل القوم في المجال.",
                },
                {
                    "book_id": "lisan",
                    "book_title": "لسان العرب",
                    "vol": 1,
                    "page": 103,
                    "text": "اللقب النبز، ولقبه تلقيبا فتلقلب بذلك.",
                },
                {
                    "book_id": "lisan",
                    "book_title": "لسان العرب",
                    "vol": 1,
                    "page": 104,
                    "text": "اللبق الحاذق اللطيف، رجل لبيق يلبق بالأمر.",
                },
                {
                    "book_id": "lisan",
                    "book_title": "لسان العرب",
                    "vol": 1,
                    "page": 105,
                    "text": "البقل نبات الأرض، أبقل المكان وكثر بقله.",
                },
                {
                    "book_id": "lisan",
                    "book_title": "لسان العرب",
                    "vol": 1,
                    "page": 106,
                    "text": "بلق الباب فتحه كله، وانبلق الشيء وتبلق.",
                },
                {
                    "book_id": "lisan",
                    "book_title": "لسان العرب",
                    "vol": 3,
                    "page": 45,
                    "text": "الود المحبة، وده يوده ودا ومودة وتودد إليه.",
                },
                {
                    "book_id": "lisan",
                    "book_title": "لسان العرب",
                    "vol": 3,
                    "page": 46,
                    "text": "الدود معروف، ودود الطعام إذا وقع فيه الدود.",
                },
            ]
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

            self.assertIn("lab_meja_a_hf", dio.synced_bundles)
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


if __name__ == "__main__":
    unittest.main()
