"""Unit and end-to-end tests for Zone 3 (Turats) Meja J (lab_qiraat_phonology)."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "runner") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "runner"))
if str(REPO_ROOT / "recipes") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "recipes"))

import lab_qiraat_phonology  # noqa: E402


def _make_ctx(tmp: Path, params: dict):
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
        job_id="job_meja_j_01",
        recipe="lab_qiraat_phonology",
        params=params,
        input_dir=input_dir,
        output_dir=output_dir,
        cache_dir=cache_dir,
        tokens={},
        cache_hf_to_drive=False,
        drive_io=None,
        report_progress=report_progress,
        load_checkpoint=lambda: {},
        save_checkpoint=lambda _d: None,
    )
    return ctx, progress


def _synthesize_vowel_segment(
    duration_ms: float,
    f1_hz: float,
    f2_hz: float,
    f3_hz: float,
    *,
    f0_hz: float = 135.0,
    sr: int = 16000,
) -> np.ndarray:
    """Synthesize a voiced vowel segment via cascaded 2nd-order all-pole formant resonators."""
    n = max(160, int(round(sr * (duration_ms / 1000.0))))
    # Glottal impulse train at f0_hz
    period = max(1, int(round(sr / f0_hz)))
    src = np.zeros(n, dtype=np.float64)
    src[::period] = 1.0

    # Cascade 3 formant resonators (F1, F2, F3) with narrow bandwidths
    y = src.copy()
    for freq, bw in ((f1_hz, 60.0), (f2_hz, 90.0), (f3_hz, 120.0)):
        r = math.exp(-math.pi * bw / sr)
        a1 = -2.0 * r * math.cos(2.0 * math.pi * freq / sr)
        a2 = r * r
        out = np.zeros(n, dtype=np.float64)
        for i in range(n):
            val = y[i]
            if i >= 1:
                val -= a1 * out[i - 1]
            if i >= 2:
                val -= a2 * out[i - 2]
            out[i] = val
        y = out

    # Smooth 8ms fade-in/out envelope
    fade = min(n // 4, int(sr * 0.008))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade)
        y[:fade] *= ramp
        y[-fade:] *= ramp[::-1]

    peak = float(np.max(np.abs(y)))
    if peak > 1e-9:
        y = (y / peak) * 0.85
    return y


def _write_synthetic_qiraat_wav(
    path: Path,
    segment_specs: list[tuple[float, float, float, float]],
    *,
    gap_ms: float = 70.0,
    sr: int = 16000,
) -> None:
    """Write a 16-bit mono PCM WAV made of (duration_ms, F1, F2, F3) vowel segments."""
    silence = np.zeros(int(sr * (gap_ms / 1000.0)), dtype=np.float64)
    parts = [silence]
    for dur_ms, f1, f2, f3 in segment_specs:
        parts.append(_synthesize_vowel_segment(dur_ms, f1, f2, f3, sr=sr))
        parts.append(silence)
    audio = np.concatenate(parts)
    pcm16 = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


class TestMejaJQiraatPhonology(unittest.TestCase):
    def test_bark_and_imalah_classification_unit(self):
        b1 = lab_qiraat_phonology.hz_to_bark(400.0)
        b2 = lab_qiraat_phonology.hz_to_bark(720.0)
        b3 = lab_qiraat_phonology.hz_to_bark(2000.0)
        self.assertLess(b1, b2)
        self.assertLess(b2, b3)

        # Standalone & relative classification: fath -> taqlil -> imalah_kubra
        c_fath = lab_qiraat_phonology.classify_imalah_degree(720.0, 1220.0, ref_f1_hz=720.0, ref_f2_hz=1220.0)
        c_taqlil = lab_qiraat_phonology.classify_imalah_degree(560.0, 1600.0, ref_f1_hz=720.0, ref_f2_hz=1220.0)
        c_kubra = lab_qiraat_phonology.classify_imalah_degree(410.0, 2020.0, ref_f1_hz=720.0, ref_f2_hz=1220.0)

        self.assertEqual(c_fath["imalah_class"], "fath")
        self.assertEqual(c_taqlil["imalah_class"], "taqlil")
        self.assertEqual(c_kubra["imalah_class"], "imalah_kubra")
        self.assertLess(c_taqlil["delta_f1_hz"], 0.0)
        self.assertGreater(c_taqlil["delta_f2_hz"], 0.0)
        self.assertGreater(c_kubra["bark_shift_distance"], c_taqlil["bark_shift_distance"])

    def test_madd_harakat_normalization_hadr_vs_tahqiq(self):
        # Fast recitation (ḥadr): short vowels ~80 ms, madd 4h = 320 ms, madd 6h = 480 ms
        ref_hadr = lab_qiraat_phonology.estimate_reference_harakah_ms([78.0, 82.0, 80.0, 320.0, 480.0])
        self.assertAlmostEqual(ref_hadr, 80.0, delta=3.0)
        self.assertEqual(lab_qiraat_phonology.classify_tempo_style(ref_hadr)[0], "hadr")
        m4 = lab_qiraat_phonology.classify_madd_harakat(320.0, ref_hadr)
        m6 = lab_qiraat_phonology.classify_madd_harakat(480.0, ref_hadr)
        self.assertEqual(m4["canonical_harakat"], 4)
        self.assertEqual(m6["canonical_harakat"], 6)

        # Slow recitation (taḥqīq): short vowels ~160 ms, madd 2h = 320 ms, madd 4h = 640 ms
        ref_tahqiq = lab_qiraat_phonology.estimate_reference_harakah_ms([155.0, 160.0, 165.0, 320.0, 640.0])
        self.assertAlmostEqual(ref_tahqiq, 160.0, delta=5.0)
        self.assertEqual(lab_qiraat_phonology.classify_tempo_style(ref_tahqiq)[0], "tahqiq")
        m2_slow = lab_qiraat_phonology.classify_madd_harakat(320.0, ref_tahqiq)
        m4_slow = lab_qiraat_phonology.classify_madd_harakat(640.0, ref_tahqiq)
        self.assertEqual(m2_slow["canonical_harakat"], 2)
        self.assertEqual(m4_slow["canonical_harakat"], 4)

    def test_audio_qiraat_end_to_end_imalah_shift_and_madd_ratios(self):
        """End-to-end Path A with synthetic formant WAVs for Ḥafṣ (fatḥ), Warsh (taqlīl), al-Kisāʾī (imālah kubrā)."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _progress = _make_ctx(
                tmp,
                {
                    "mode": "audio_qiraat",
                    "riwayah_labels": {
                        "hafs.wav": "حفص",
                        "warsh.wav": "ورش",
                        "kisai.wav": "الكسائي",
                    },
                    "target_phenomena": ["imalah", "madd", "idgham", "tashil"],
                    "f0_min": 75,
                    "f0_max": 500,
                    "max_formant_hz": 5500,
                },
            )

            # Ḥafṣ: pure fatḥ (F1=720, F2=1220), 3 short vowels (100ms) + 2h (200ms) + 4h (400ms)
            _write_synthetic_qiraat_wav(
                ctx.input_dir / "hafs.wav",
                [
                    (100, 720, 1220, 2550),
                    (100, 720, 1220, 2550),
                    (100, 720, 1220, 2550),
                    (200, 720, 1220, 2550),
                    (400, 720, 1220, 2550),
                ],
            )
            # Warsh: taqlīl / imālah ṣughrā (F1=560, F2=1620), 3 short vowels (100ms) + 6h ishbāʿ (600ms)
            _write_synthetic_qiraat_wav(
                ctx.input_dir / "warsh.wav",
                [
                    (100, 560, 1620, 2600),
                    (100, 560, 1620, 2600),
                    (100, 560, 1620, 2600),
                    (600, 560, 1620, 2600),
                ],
            )
            # al-Kisāʾī: imālah kubrā (F1=410, F2=2020), 3 short vowels (100ms) + 5h (500ms)
            _write_synthetic_qiraat_wav(
                ctx.input_dir / "kisai.wav",
                [
                    (100, 410, 2020, 2680),
                    (100, 410, 2020, 2680),
                    (100, 410, 2020, 2680),
                    (500, 410, 2020, 2680),
                ],
            )

            lab_qiraat_phonology.run(ctx)

            # Verify required artifacts
            for fname in (
                "qiraat_acoustics.parquet",
                "hafs.TextGrid",
                "warsh.TextGrid",
                "kisai.TextGrid",
                "phonology_summary.json",
                "preview_chart.png",
                "report.pdf",
                "SUMMARY_FOR_GEMINI.md",
            ):
                fpath = ctx.output_dir / fname
                self.assertTrue(fpath.exists(), f"Missing output artifact: {fname}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty output artifact: {fname}")

            # preview_chart.png must be a valid PNG <= 256 KB
            chart_bytes = (ctx.output_dir / "preview_chart.png").read_bytes()
            self.assertTrue(chart_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertLessEqual(len(chart_bytes), 256_000)

            # TextGrid must contain IntervalTiers
            tg = (ctx.output_dir / "warsh.TextGrid").read_text(encoding="utf-8")
            self.assertIn('Object class = "TextGrid"', tg)
            self.assertIn('name = "imalah_class"', tg)
            self.assertIn('name = "madd_harakat"', tg)

            summary = json.loads((ctx.output_dir / "phonology_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["mode"], "audio_qiraat")
            audio = summary["audio_qiraat"]
            self.assertEqual(audio["files_analyzed"], 3)

            by_riw = {fs["riwayah"]: fs for fs in audio["file_summaries"]}
            self.assertEqual(by_riw["حفص"]["imalah_class"], "fath")
            self.assertEqual(by_riw["ورش"]["imalah_class"], "taqlil")
            self.assertEqual(by_riw["الكسائي"]["imalah_class"], "imalah_kubra")

            # F1 drops & F2 rises monotonically from Ḥafṣ -> Warsh -> al-Kisāʾī
            self.assertGreater(by_riw["حفص"]["f1_mean_hz"], by_riw["ورش"]["f1_mean_hz"])
            self.assertGreater(by_riw["ورش"]["f1_mean_hz"], by_riw["الكسائي"]["f1_mean_hz"])
            self.assertLess(by_riw["حفص"]["f2_mean_hz"], by_riw["ورش"]["f2_mean_hz"])
            self.assertLess(by_riw["ورش"]["f2_mean_hz"], by_riw["الكسائي"]["f2_mean_hz"])
            self.assertLess(by_riw["ورش"]["delta_f1_hz"], -80.0)
            self.assertGreater(by_riw["ورش"]["delta_f2_hz"], 200.0)
            self.assertGreater(by_riw["الكسائي"]["bark_shift_distance"], by_riw["ورش"]["bark_shift_distance"])

            # Verify normalized madd ratios: Ḥafṣ ~4h, Warsh ~6h, al-Kisāʾī ~5h
            self.assertAlmostEqual(by_riw["حفص"]["max_harakat_ratio"], 4.0, delta=0.5)
            self.assertAlmostEqual(by_riw["ورش"]["max_harakat_ratio"], 6.0, delta=0.6)
            self.assertAlmostEqual(by_riw["الكسائي"]["max_harakat_ratio"], 5.0, delta=0.5)
            self.assertGreaterEqual(by_riw["حفص"]["madd_counts"]["4"], 1)
            self.assertGreaterEqual(by_riw["ورش"]["madd_counts"]["6"], 1)
            self.assertGreaterEqual(by_riw["الكسائي"]["madd_counts"]["5"], 1)

    def test_text_lahajat_sibawayh_khasais_extraction_and_citations(self):
        """End-to-end Path B on classical Kitāb Sībawayh & al-Khaṣāʾiṣ excerpts with citations."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _progress = _make_ctx(
                tmp,
                {
                    "mode": "text_lahajat",
                    "max_passages": 500,
                },
            )

            corpus_records = [
                {
                    "book_id": "sibawayh",
                    "book_title": "الكتاب لسيبويه",
                    "volume": 3,
                    "page_num": 542,
                    "page_id": "sib_3_542",
                    "text": (
                        "وأما أهل الحجاز فلا يهمزون ويختارون تسهيل الهمز في أكثر كلامهم، "
                        "وأما بنو تميم فيحققون الهمز ويميلون الألف في الإمالة إمالة شديدة."
                    ),
                },
                {
                    "book_id": "sibawayh",
                    "book_title": "الكتاب لسيبويه",
                    "volume": 4,
                    "page_num": 199,
                    "page_id": "sib_4_199",
                    "text": (
                        "وفي لغة بني تميم العنعنة، وهي قلب الهمزة عينا في أن المفتوحة. "
                        "وفي لغة بكر وربيعة الكسكسة بإلحاق السين، وعند أسد الكشكشة بإبدال كاف المؤنث شينا."
                    ),
                },
                {
                    "book_id": "khasais",
                    "book_title": "الخصائص لابن جني",
                    "volume": 2,
                    "page_num": 11,
                    "page_id": "kha_2_11",
                    "text": (
                        "وحكي في لغة هذيل الفخفخة وهي إبدال الحاء عينا نحو قراءة عتى حين. "
                        "وفي لغة طيئ واليمن الطمطمانية وهي إبدال لام التعريف ميما نحو ليس من امبر امصيام في امسفر."
                    ),
                },
                {
                    "book_id": "muhtasab",
                    "book_title": "المحتسب لابن جني",
                    "volume": 1,
                    "page_num": 88,
                    "page_id": "muh_1_88",
                    "text": "وفي لغة قيس وتميم الإدغام في المثلين بخلاف أهل الحجاز الذين يختارون الإظهار وفك الإدغام.",
                },
            ]
            with (ctx.input_dir / "corpus.jsonl").open("w", encoding="utf-8") as fh:
                for rec in corpus_records:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            lab_qiraat_phonology.run(ctx)

            for fname in (
                "lahajat_extractions.jsonl",
                "lahajat_matrix.parquet",
                "phonology_summary.json",
                "preview_chart.png",
                "report.pdf",
                "SUMMARY_FOR_GEMINI.md",
            ):
                fpath = ctx.output_dir / fname
                self.assertTrue(fpath.exists(), f"Missing output artifact: {fname}")
                self.assertGreater(fpath.stat().st_size, 0, f"Empty output artifact: {fname}")

            extractions = [
                json.loads(ln)
                for ln in (ctx.output_dir / "lahajat_extractions.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertGreaterEqual(len(extractions), 5)

            citations = [e["citation"] for e in extractions]
            self.assertTrue(any("الكتاب لسيبويه" in c and "ج 3 / ص 542" in c for c in citations))
            self.assertTrue(any("الخصائص لابن جني" in c and "ج 2 / ص 11" in c for c in citations))

            summary = json.loads((ctx.output_dir / "phonology_summary.json").read_text(encoding="utf-8"))
            text_res = summary["text_lahajat"]
            self.assertIsNotNone(text_res)
            self.assertGreaterEqual(text_res["tribes_detected"], 7)

            for tribe in ("حجاز", "تميم", "هذيل", "طيئ", "يمن", "بكر", "ربيعة", "أسد", "قيس"):
                self.assertGreater(text_res["tribe_totals"].get(tribe, 0), 0, f"Expected tribe {tribe} detected")

            for phenom in (
                "imalah",
                "hamz_tahqiq_tashil",
                "ananah",
                "kaskasah",
                "kashkashah",
                "fakhfakhah",
                "tamtamaniyyah",
                "idgham",
            ):
                self.assertGreater(
                    text_res["phenomena_totals"].get(phenom, 0),
                    0,
                    f"Expected phenomenon {phenom} detected",
                )

    def test_mode_both_combined(self):
        """End-to-end mode='both' producing both audio_qiraat and text_lahajat artifacts."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ctx, _progress = _make_ctx(
                tmp,
                {
                    "mode": "both",
                    "riwayah_labels": {"hafs.wav": "حفص"},
                    "tribes_filter": ["حجاز", "تميم", "هذيل"],
                },
            )
            _write_synthetic_qiraat_wav(
                ctx.input_dir / "hafs.wav",
                [(100, 720, 1220, 2550), (100, 720, 1220, 2550), (200, 720, 1220, 2550)],
            )
            (ctx.input_dir / "book_sibawayh.md").write_text(
                "---\ntitle: الكتاب لسيبويه\n---\n### [ج 3 / ص 542]\n"
                "وفي لغة تميم الإمالة وتحقيق الهمز، أما أهل الحجاز فيسهلون الهمز.\n",
                encoding="utf-8",
            )

            lab_qiraat_phonology.run(ctx)

            for fname in (
                "qiraat_acoustics.parquet",
                "hafs.TextGrid",
                "lahajat_extractions.jsonl",
                "lahajat_matrix.parquet",
                "phonology_summary.json",
                "preview_chart.png",
                "report.pdf",
                "SUMMARY_FOR_GEMINI.md",
            ):
                self.assertTrue((ctx.output_dir / fname).exists(), f"Missing combined artifact: {fname}")

            summary = json.loads((ctx.output_dir / "phonology_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["mode"], "both")
            self.assertIsNotNone(summary["audio_qiraat"])
            self.assertIsNotNone(summary["text_lahajat"])
            self.assertEqual(summary["audio_qiraat"]["files_analyzed"], 1)
            self.assertGreaterEqual(summary["text_lahajat"]["extractions_count"], 1)

    def test_expanded_tribes_dictionary_has_25_plus_entries(self):
        self.assertGreaterEqual(len(lab_qiraat_phonology.CLASSICAL_TRIBE_GEO), 25)
        self.assertGreaterEqual(len(lab_qiraat_phonology.DEFAULT_TRIBES), 25)
        for req_tribe in (
            "عقيل", "قريش", "كنانة", "ثقيف", "خزاعة", "كلب", "قضاعة",
            "عبد القيس", "غطفان", "هوازن", "سليم",
            "أهل العالية", "أهل مكة", "أهل المدينة", "أهل الحرمين",
        ):
            self.assertIn(req_tribe, lab_qiraat_phonology.CLASSICAL_TRIBE_GEO)
            self.assertIn(req_tribe, lab_qiraat_phonology.DEFAULT_TRIBES)

    def test_proximity_window_and_strict_non_empty_cues(self):
        passages = [
            {
                "page_id": "far_1",
                "book_title": "الاختبار",
                "page": 1,
                "text": "وفي لغة أهل البصرة والكوفة والبغداديين والنحاة المتأخرين كلام طويل جداً في المسألة النحوية عن قيس.",
            },
            {
                "page_id": "near_1",
                "book_title": "الاختبار",
                "page": 2,
                "text": "وفي لغة قيس إبدال الهمزة.",
            },
        ]
        res = lab_qiraat_phonology.extract_lahajat_from_passages(passages)
        self.assertEqual(res["extractions_count"], 1)
        self.assertEqual(res["extractions"][0]["passage_id"], "near_1")
        for ext in res["extractions"]:
            self.assertTrue(ext["attribution_cues"], "attribution_cues must never be empty")

    def test_al_muhtasab_regression_negative_and_positive_cases(self):
        passages = [
            # Negative cases (must be 0% FP)
            {"page_id": "neg_1", "book_title": "المحتسب", "page": 10, "text": "قرأ ابن عمرو الأسدي والمنهال بن عمرو الأسدي في القراءة."},
            {"page_id": "neg_2", "book_title": "المحتسب", "page": 12, "text": "ذكر أبو بكر أحمد بن موسى في كتابه هذا الحرف."},
            {"page_id": "neg_3", "book_title": "المحتسب", "page": 14, "text": "قال امرؤ القيس في شعره وهو شاهد معروف."},
            {"page_id": "neg_4", "book_title": "المحتسب", "page": 54, "text": "فأمالوا نحو: السيال والصياح، كما أمالوا نحو: شيبان وقيس عيلان."},
            {"page_id": "neg_5", "book_title": "المحتسب", "page": 16, "text": "وقرأ الأشهب العقيلي وعيسى الثقفي وكطي السجل والأسد في الغار."},
            # Positive cases (must be extracted)
            {"page_id": "pos_55", "book_title": "المحتسب", "page": 55, "text": "قال: وقيس تقول: اشترءوا الضلالة."},
            {"page_id": "pos_17", "book_title": "المحتسب", "page": 17, "text": "وذلك أنني سمعت عامة عقيل تقول ذاك ولا تقف فيه."},
            {"page_id": "pos_18", "book_title": "المحتسب", "page": 18, "text": "وعلى ذلك ما رويناه عن قطرب: أن لغة عقيل أن يقولوا في أعطيتك: أعطاتك."},
            {"page_id": "pos_60", "book_title": "المحتسب", "page": 60, "text": "فيقول الحجازيون: نبقة وفخذ، وبنو تميم تقول: نبقه وفخذ."},
            {"page_id": "pos_61", "book_title": "المحتسب", "page": 61, "text": "التميميون يميلون والهذليون يبدلون."},
        ]
        res = lab_qiraat_phonology.extract_lahajat_from_passages(passages)
        extracted_pids = {e["passage_id"] for e in res["extractions"]}
        for neg_id in ("neg_1", "neg_2", "neg_3", "neg_4", "neg_5"):
            self.assertNotIn(neg_id, extracted_pids, f"False positive on {neg_id}")
        for pos_id in ("pos_55", "pos_17", "pos_18", "pos_60", "pos_61"):
            self.assertIn(pos_id, extracted_pids, f"Missed true positive on {pos_id}")

        by_pid = {e["passage_id"]: e for e in res["extractions"]}
        self.assertIn("قيس", by_pid["pos_55"]["tribes"])
        self.assertIn("عقيل", by_pid["pos_17"]["tribes"])
        self.assertIn("عقيل", by_pid["pos_18"]["tribes"])
        self.assertIn("حجاز", by_pid["pos_60"]["tribes"])
        self.assertIn("تميم", by_pid["pos_60"]["tribes"])
        self.assertIn("تميم", by_pid["pos_61"]["tribes"])
        self.assertIn("هذيل", by_pid["pos_61"]["tribes"])

    def test_matrix_rows_include_general_lughah_for_map_heatmap_sync(self):
        passages = [
            {"page_id": "g1", "book_title": "المحتسب", "page": 55, "text": "قال: وقيس تقول: هلموا إلى الدار."},
        ]
        res = lab_qiraat_phonology.extract_lahajat_from_passages(passages)
        qays_row = next(r for r in res["matrix_rows"] if r["tribe"] == "قيس")
        self.assertIn("general_lughah", qays_row)
        self.assertEqual(qays_row["general_lughah"], 1)
        synced = lab_qiraat_phonology._get_synced_lahajat_rows(res)
        self.assertEqual([r["tribe"] for r in synced], ["قيس"])

    def test_parse_ctc_chunks_extends_20ms_vowel_spikes_and_excludes_ayn_E(self):
        # Simulate w2v-bert-2.0-arabic-phoneme-asr 20ms CTC spikes with blank-frame sustain
        chunks = [
            {"text": "s", "timestamp": (0.00, 0.02)},
            {"text": "a", "timestamp": (0.02, 0.04)},     # short vowel -> extends to 0.10
            {"text": "j", "timestamp": (0.10, 0.12)},
            {"text": "aa", "timestamp": (0.12, 0.14)},    # sustained madd -> extends to sil at 0.52 (400ms)
            {"text": "sil", "timestamp": (0.52, 0.60)},
            {"text": "E", "timestamp": (0.60, 0.62)},     # uppercase E = ayn (consonant!), must NOT be vowel
            {"text": "ii", "timestamp": (0.62, 0.64)},    # sustained vowel -> extends to sil at 0.90 (280ms)
            {"text": "sil", "timestamp": (0.90, 0.98)},
        ]
        analysis_segs, phrase_segs, transcript = lab_qiraat_phonology._parse_ctc_chunks(chunks)
        self.assertEqual(len(analysis_segs), 3)
        self.assertEqual([s[2] for s in analysis_segs], ["a", "aa", "ii"])
        # Verify 20ms spike on 'aa' extended across blank frames to 0.52 (400ms)
        self.assertAlmostEqual(analysis_segs[1][1] - analysis_segs[1][0], 0.40, places=2)
        self.assertEqual(len(phrase_segs), 2)
        self.assertIn("sajaa", transcript)
        self.assertIn("Eii", transcript)

    def test_imalah_candidate_filter_and_focused_file_shift(self):
        self.assertEqual(lab_qiraat_phonology._classify_vowel_type("sajaa"), "long_a")
        self.assertEqual(lab_qiraat_phonology._classify_vowel_type("sajii"), "long_i")
        self.assertEqual(lab_qiraat_phonology._classify_vowel_type("nuu"), "long_u")
        self.assertFalse(lab_qiraat_phonology._is_imalah_candidate({"label": "nuu", "f1_hz": 380.0, "f2_hz": 900.0, "canonical_harakat": 2}))
        self.assertTrue(lab_qiraat_phonology._is_imalah_candidate({"label": "sajii", "f1_hz": 440.0, "f2_hz": 1880.0, "canonical_harakat": 2}))
        self.assertFalse(lab_qiraat_phonology._is_imalah_candidate({"label": "bis", "f1_hz": 550.0, "f2_hz": 1500.0, "canonical_harakat": 1}))

        # Even if whole-file f1_mean_hz is diluted (645 Hz), focused imalah_f1_mean_hz drives accurate classification
        summaries = [
            {
                "file": "hafs.mp3",
                "riwayah": "حفص",
                "f1_mean_hz": 677.0,
                "f2_mean_hz": 1360.0,
                "imalah_f1_mean_hz": 710.0,
                "imalah_f2_mean_hz": 1320.0,
            },
            {
                "file": "kisai.mp3",
                "riwayah": "الكسائي",
                "f1_mean_hz": 645.0,
                "f2_mean_hz": 1410.0,
                "imalah_f1_mean_hz": 450.0,
                "imalah_f2_mean_hz": 1920.0,
            },
        ]
        comp = lab_qiraat_phonology.compute_imalah_shifts(summaries)
        self.assertEqual(comp["imalah_focus_mode"], "long_non_u_targets")
        self.assertEqual(summaries[0]["imalah_class"], "fath")
        self.assertEqual(summaries[1]["imalah_class"], "imalah_kubra")


if __name__ == "__main__":
    unittest.main()
