"""Comprehensive regression tests for linguistic precision & sampling fixes across 4 Turats recipes:
1. lab_nahwu_syntax_profiler (Meja G)
2. lab_vllm_linguistic_miner (Meja K) + vllm_batch_worker
3. lab_diachronic_lexicon (Meja E)
4. lab_balaghah_rhetoric (Meja F)
"""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT), str(REPO_ROOT / "runner"), str(REPO_ROOT / "runner" / "workers"), str(REPO_ROOT / "recipes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import lab_balaghah_rhetoric  # noqa: E402
import lab_diachronic_lexicon  # noqa: E402
import lab_nahwu_syntax_profiler  # noqa: E402
import lab_vllm_linguistic_miner  # noqa: E402
import vllm_batch_worker  # noqa: E402


def _make_ctx(tmp: Path, recipe: str, params: dict):
    input_dir = tmp / "input"
    output_dir = tmp / "output"
    cache_dir = tmp / "cache"
    for d in (input_dir, output_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)
    events = []

    def report_progress(pct, msg, level="info"):
        events.append((pct, msg, level))

    ctx = SimpleNamespace(
        job_id=f"job_{recipe}_p3",
        recipe=recipe,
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
    return ctx, events


class TestMejaGNahwuPrecision(unittest.TestCase):
    def test_clean_shamela_and_split_on_newlines_and_hemistich(self) -> None:
        raw = "باب في النحو١٢\nذهب زيد إلى المسجد\nشطر أول ... شطر ثانٍ في البيت"
        sents = lab_nahwu_syntax_profiler.split_arabic_sentences(raw)
        self.assertEqual(len(sents), 4)
        self.assertEqual(sents[0], "باب في النحو")
        self.assertEqual(sents[1], "ذهب زيد إلى المسجد")
        self.assertEqual(sents[2], "شطر أول")
        self.assertEqual(sents[3], "شطر ثانٍ في البيت")

    def test_syart_excludes_innama_and_inna_enclitics_requires_mark_advcl_verb(self) -> None:
        # 1. إنما (whole token & MWT-split) must NOT trigger syart
        w_innama = [
            {"id": 1, "text": "إنما", "lemma": "إنما", "upos": "PART", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "الأعمال", "lemma": "عمل", "upos": "NOUN", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_innama, enabled=("syart",)), [])

        w_innama_split = [
            {"id": 1, "text": "إن", "lemma": "إن", "upos": "PART", "head": 3, "deprel": "mark", "start_char": 0, "end_char": 2},
            {"id": 2, "text": "ما", "lemma": "ما", "upos": "PART", "head": 1, "deprel": "fixed", "start_char": 2, "end_char": 4},
            {"id": 3, "text": "تدرس", "lemma": "درس", "upos": "VERB", "head": 4, "deprel": "advcl", "start_char": 5, "end_char": 9},
            {"id": 4, "text": "تنجح", "lemma": "نجح", "upos": "VERB", "head": 0, "deprel": "root", "start_char": 10, "end_char": 14},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_innama_split, enabled=("syart",)), [])

        # 2. إنها / إنك / إنه (whole & MWT-split) must NOT trigger syart
        for tok in ("إنها", "إنك", "إنه", "فإنها"):
            w_clitic = [
                {"id": 1, "text": tok, "lemma": "إن", "upos": "SCONJ", "head": 2, "deprel": "mark"},
                {"id": 2, "text": "تنجح", "lemma": "نجح", "upos": "VERB", "head": 3, "deprel": "advcl"},
                {"id": 3, "text": "قال", "lemma": "قال", "upos": "VERB", "head": 0, "deprel": "root"},
            ]
            self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_clitic, enabled=("syart",)), [], msg=tok)

        w_split_pron = [
            {"id": 1, "text": "إن", "lemma": "إن", "upos": "SCONJ", "head": 3, "deprel": "mark", "start_char": 0, "end_char": 2},
            {"id": 2, "text": "ها", "lemma": "هو", "upos": "PRON", "head": 3, "deprel": "nsubj", "start_char": 2, "end_char": 4},
            {"id": 3, "text": "تحضر", "lemma": "حضر", "upos": "VERB", "head": 4, "deprel": "advcl", "start_char": 5, "end_char": 9},
            {"id": 4, "text": "نسعد", "lemma": "سعد", "upos": "VERB", "head": 0, "deprel": "root", "start_char": 10, "end_char": 14},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_split_pron, enabled=("syart",)), [])

        # 3. Require deprel == "mark" on advcl with VERB predicate
        w_non_verb_head = [
            {"id": 1, "text": "إن", "lemma": "إن", "upos": "SCONJ", "head": 2, "deprel": "mark"},
            {"id": 2, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 3, "deprel": "advcl"},
            {"id": 3, "text": "حاضر", "lemma": "حاضر", "upos": "ADJ", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_non_verb_head, enabled=("syart",)), [])

        w_not_mark = [
            {"id": 1, "text": "لو", "lemma": "لو", "upos": "PART", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "شاء", "lemma": "شاء", "upos": "VERB", "head": 3, "deprel": "advcl"},
            {"id": 3, "text": "فعل", "lemma": "فعل", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_not_mark, enabled=("syart",)), [])

    def test_istithna_excludes_ghair_verbs_enclitics_dhalika_and_adj(self) -> None:
        # Verb غيرت / يغير must NOT trigger istithna
        w_verb = [
            {"id": 1, "text": "قد", "lemma": "قد", "upos": "PART", "head": 2, "deprel": "advmod"},
            {"id": 2, "text": "الأيام", "lemma": "يوم", "upos": "NOUN", "head": 3, "deprel": "nsubj"},
            {"id": 3, "text": "غيرت", "lemma": "غير", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 4, "text": "الحال", "lemma": "حال", "upos": "NOUN", "head": 3, "deprel": "obj"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_verb, enabled=("istithna",)), [])

        # وغير ذلك / وغيره / غير + ADJ must NOT trigger istithna
        w_dhalika = [
            {"id": 1, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "الكتب", "lemma": "كتاب", "upos": "NOUN", "head": 1, "deprel": "obj"},
            {"id": 3, "text": "وغير", "lemma": "غير", "upos": "NOUN", "head": 2, "deprel": "conj"},
            {"id": 4, "text": "ذلك", "lemma": "ذلك", "upos": "DET", "head": 3, "deprel": "nmod"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_dhalika, enabled=("istithna",)), [])

        w_ghairuhu = [
            {"id": 1, "text": "ذكر", "lemma": "ذكر", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "زيدا", "lemma": "زيد", "upos": "PROPN", "head": 1, "deprel": "obj"},
            {"id": 3, "text": "وغيره", "lemma": "غير", "upos": "NOUN", "head": 2, "deprel": "conj"},
            {"id": 4, "text": "كثيرا", "lemma": "كثير", "upos": "ADJ", "head": 1, "deprel": "advmod"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_ghairuhu, enabled=("istithna",)), [])

        w_ghair_adj = [
            {"id": 1, "text": "هذا", "lemma": "هذا", "upos": "DET", "head": 2, "deprel": "nsubj"},
            {"id": 2, "text": "قول", "lemma": "قول", "upos": "NOUN", "head": 0, "deprel": "root"},
            {"id": 3, "text": "غير", "lemma": "غير", "upos": "NOUN", "head": 2, "deprel": "nmod"},
            {"id": 4, "text": "صحيح", "lemma": "صحيح", "upos": "ADJ", "head": 3, "deprel": "amod"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_ghair_adj, enabled=("istithna",)), [])

    def test_hal_excludes_talil_kana_sisters_and_eulogy(self) -> None:
        # 1. advcl with لـ / لأن (ta'lil)
        w_talil = [
            {"id": 1, "text": "جاء", "lemma": "جاء", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "لأن", "lemma": "لأن", "upos": "SCONJ", "head": 3, "deprel": "mark"},
            {"id": 3, "text": "يستفيد", "lemma": "استفاد", "upos": "VERB", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_talil, enabled=("hal",)), [])

        # 2. كان / أصبح (kana & sisters)
        w_asbaha = [
            {"id": 1, "text": "ذهب", "lemma": "ذهب", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "وأصبح", "lemma": "أصبح", "upos": "VERB", "head": 1, "deprel": "advcl"},
            {"id": 3, "text": "فرحا", "lemma": "فرح", "upos": "ADJ", "head": 2, "deprel": "xcomp"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_asbaha, enabled=("hal",)), [])

        # 3. تعالى / عز وجل
        w_taala = [
            {"id": 1, "text": "قال", "lemma": "قال", "upos": "VERB", "head": 0, "deprel": "root"},
            {"id": 2, "text": "الله", "lemma": "الله", "upos": "PROPN", "head": 1, "deprel": "nsubj"},
            {"id": 3, "text": "تعالى", "lemma": "تعالى", "upos": "VERB", "head": 1, "deprel": "advcl"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_taala, enabled=("hal",)), [])

    def test_taqdim_excludes_transitions_and_requires_main_verb_for_obl(self) -> None:
        # Transition phrases (وبهذا / ولهذا / وعلى هذا / وبعد / ومن ثم)
        for tr in ("وبهذا", "ولهذا", "وبعد"):
            w_tr = [
                {"id": 1, "text": "في", "lemma": "في", "upos": "ADP", "head": 2, "deprel": "case"},
                {"id": 2, "text": tr, "lemma": tr, "upos": "PRON", "head": 3, "deprel": "obl"},
                {"id": 3, "text": "نعلم", "lemma": "علم", "upos": "VERB", "head": 0, "deprel": "root"},
            ]
            self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_tr, enabled=("taqdim",)), [], msg=tr)

        # MWT-split وعلى هذا
        w_ala_hadha = [
            {"id": 1, "text": "و", "lemma": "و", "upos": "CCONJ", "head": 3, "deprel": "cc"},
            {"id": 2, "text": "على", "lemma": "على", "upos": "ADP", "head": 3, "deprel": "case"},
            {"id": 3, "text": "هذا", "lemma": "هذا", "upos": "DET", "head": 4, "deprel": "obl"},
            {"id": 4, "text": "نبني", "lemma": "بنى", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_ala_hadha, enabled=("taqdim",)), [])

        # obl heading on subordinate advcl VERB (not main VERB) must NOT trigger taqdim
        w_sub_obl = [
            {"id": 1, "text": "في", "lemma": "في", "upos": "ADP", "head": 2, "deprel": "case"},
            {"id": 2, "text": "البيت", "lemma": "بيت", "upos": "NOUN", "head": 3, "deprel": "obl"},
            {"id": 3, "text": "يجلس", "lemma": "جلس", "upos": "VERB", "head": 4, "deprel": "advcl"},
            {"id": 4, "text": "رأيته", "lemma": "رأى", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        self.assertEqual(lab_nahwu_syntax_profiler.detect_constructions(w_sub_obl, enabled=("taqdim",)), [])

        # obl heading directly on main root VERB SHOULD trigger taqdim
        w_main_obl = [
            {"id": 1, "text": "في", "lemma": "في", "upos": "ADP", "head": 2, "deprel": "case"},
            {"id": 2, "text": "الدار", "lemma": "دار", "upos": "NOUN", "head": 4, "deprel": "obl"},
            {"id": 3, "text": "زيد", "lemma": "زيد", "upos": "PROPN", "head": 4, "deprel": "nsubj"},
            {"id": 4, "text": "يقيم", "lemma": "أقام", "upos": "VERB", "head": 0, "deprel": "root"},
        ]
        hits = lab_nahwu_syntax_profiler.detect_constructions(w_main_obl, enabled=("taqdim",))
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["subtype"], "obl_before_verb")

    def test_render_syntax_chart_uses_plot_utils_ar(self) -> None:
        fake_ax = SimpleNamespace(
            barh=lambda *a, **k: None,
            set_yticks=lambda *a, **k: None,
            set_yticklabels=lambda *a, **k: None,
            invert_yaxis=lambda: None,
            set_xlim=lambda *a, **k: None,
            set_xlabel=lambda *a, **k: None,
            set_title=lambda *a, **k: None,
            legend=lambda *a, **k: None,
            text=lambda *a, **k: None,
        )
        fake_fig = SimpleNamespace(tight_layout=lambda: None)
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_k: None
        fake_mpl.rcParams = {}
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = lambda *a, **k: (fake_fig, [fake_ax, fake_ax])
        fake_mpl.pyplot = fake_plt

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            expected = out_dir / "preview_chart.png"
            expected.write_bytes(b"PNG")
            rows = [{"group_key": "الكتاب لسيبويه", "filiyyah_ratio": 0.6, "ismiyyah_ratio": 0.4, "mean_mdd": 2.1, "mean_tree_depth": 3.2}]
            with (
                patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}),
                patch.object(lab_nahwu_syntax_profiler, "configure_arabic_matplotlib", return_value="Amiri"),
                patch.object(lab_nahwu_syntax_profiler, "save_figure_safely", return_value=expected),
                patch.object(lab_nahwu_syntax_profiler, "ar", side_effect=lambda s, **_k: f"AR({s})") as mock_ar,
            ):
                res = lab_nahwu_syntax_profiler._render_syntax_chart(rows, out_dir)
            self.assertEqual(res, expected)
            self.assertTrue(mock_ar.called)


class TestMejaKVllmMinerPrecision(unittest.TestCase):
    def test_stratified_sampling_and_canonical_vol_page_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            records = []
            for bid, title in (("101", "الكتاب"), ("202", "الأصول"), ("303", "الخصائص")):
                for pg in range(1, 11):
                    records.append(
                        {
                            "book_id": bid,
                            "book_title": title,
                            "vol": 2,
                            "page": pg,
                            "text": f"نص نحوي طويل من {title} في الصفحة {pg} يذكر العلة النحوية.",
                        }
                    )
            (root / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            pages = lab_vllm_linguistic_miner.load_corpus_pages(root, max_pages=9)
            self.assertEqual(len(pages), 9)
            books = {p["book_id"] for p in pages}
            self.assertEqual(books, {"101", "202", "303"})
            self.assertTrue(all("::v2p" in p["page_id"] for p in pages))

    def test_sampling_params_include_repetition_and_presence_penalty(self) -> None:
        captured = {}

        class _FakeSamplingParams:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.SamplingParams = _FakeSamplingParams
        with patch.dict(sys.modules, {"vllm": fake_vllm}):
            vllm_batch_worker._build_sampling_params(
                json_schema=None,
                temperature=0.0,
                max_tokens=1024,
                repetition_penalty=1.1,
                presence_penalty=0.4,
            )
        self.assertEqual(captured.get("repetition_penalty"), 1.1)
        self.assertEqual(captured.get("presence_penalty"), 0.4)

    def test_prompt_negative_examples_and_postprocess_ilal_items(self) -> None:
        spec = lab_vllm_linguistic_miner.resolve_task_spec("ilal_nahwiyyah")
        self.assertIn("أمثلة سلبية", spec["system_prompt"])
        self.assertIn("awlawiyyah", spec["system_prompt"])
        for preset in ("ilal_nahwiyyah", "syawahid_syiriyyah", "speech_acts"):
            props = lab_vllm_linguistic_miner.PRESET_SPECS[preset]["json_schema"]["properties"]["items"]["items"]["properties"]
            self.assertIn("confidence", props)

        items = [
            # Too short (<15 chars) -> rejected
            {"rule_topic": "x", "illah_type": "qiyas", "illah_text": "علة قصيرة", "example_quote": "ضرب زيد عمرا", "confidence": 0.9},
            # Identical to example_quote -> rejected
            {"rule_topic": "y", "illah_type": "sama", "illah_text": "هذا تعليل نحوي مطابق للشاهد تماما", "example_quote": "هذا تعليل نحوي مطابق للشاهد تماما", "confidence": 0.9},
            # Valid item
            {"rule_topic": "رفع الفاعل", "illah_type": "qiyas", "illah_text": "رفع الفاعل للتمييز بينه وبين المفعول به", "example_quote": "ضرب زيد عمرا", "confidence": 0.94},
            # Duplicate of valid item (with tashkil) -> deduplicated
            {"rule_topic": "رفع الفاعل", "illah_type": "qiyas", "illah_text": "رَفْعُ الفاعل للتمييز بينه وبين المفعول به", "example_quote": "ضَرَبَ زيد عمرا", "confidence": 0.88},
        ]
        cleaned, counts = lab_vllm_linguistic_miner.postprocess_ilal_items(items)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(counts["rejected_short_illah"], 1)
        self.assertEqual(counts["rejected_identical_quote"], 1)
        self.assertEqual(counts["deduped_items"], 1)


class TestMejaEDiachronicPrecision(unittest.TestCase):
    def test_camel_lemma_pos_and_strict_fallback_reject_bayan_and_mujaz_false_positives(self) -> None:
        # 1. With mock CAMeL Tools MLEDisambiguator + Analyzer
        class _FakeAnalysis:
            def __init__(self, lex: str, pos: str, root: str):
                self.analysis = {"lex": lex, "pos": pos, "root": root}

        class _FakeDisambigWord:
            def __init__(self, lex: str, pos: str, root: str):
                self.analyses = [_FakeAnalysis(lex, pos, root)]

        token_map = {
            "بين": ("بَيْن", "prep", "ب.ي.ن"),
            "بأن": ("بِأَنَّ", "conj_sub", "أ.ن.ن"),
            "البيان": ("بَيَان", "noun", "ب.ي.ن"),
            "الموجز": ("مُوجَز", "adj", "و.ج.ز"),
            "الموجزة": ("مُوجَز", "adj", "و.ج.ز"),
            "والمجاز": ("مَجَاز", "noun", "ج.و.ز"),
            "المجاز": ("مَجَاز", "noun", "ج.و.ز"),
        }

        class _FakeDisambig:
            def disambiguate(self, tokens):
                return [_FakeDisambigWord(*token_map.get(t, (t, "noun", ""))) for t in tokens]

        class _FakeAnalyzer:
            def analyze(self, word):
                if word == "بيان":
                    return [{"lex": "بَيَان", "pos": "noun", "root": "ب.ي.ن"}]
                if word == "مجاز":
                    return [{"lex": "مَجَاز", "pos": "noun", "root": "ج.و.ز"}]
                return []

        passages = [
            {
                "book_id": "b1",
                "book_title": "أسرار البلاغة",
                "citation": "[أسرار البلاغة، ص 10]",
                "century_h": 5,
                "death_ah": 471,
                "text": "بين هذا القول بأن البيان والمجاز يختلفان عن الموجز والموجزة.",
            }
        ]
        occ_camel = lab_diachronic_lexicon.find_term_occurrences(
            passages,
            ["بيان", "مجاز"],
            morph_disambiguator=_FakeDisambig(),
            morph_analyzer=_FakeAnalyzer(),
        )
        self.assertEqual([o["matched_token"] for o in occ_camel["بيان"]], ["البيان"])
        self.assertEqual([o["matched_token"] for o in occ_camel["مجاز"]], ["والمجاز"])

        # 2. Without CAMeL Tools (strict fallback)
        with patch.object(lab_diachronic_lexicon, "_load_inprocess_camel_tools", return_value=(None, None)):
            occ_fb = lab_diachronic_lexicon.find_term_occurrences(passages, ["بيان", "مجاز"])
        self.assertEqual([o["matched_token"] for o in occ_fb["بيان"]], ["البيان"])
        self.assertEqual([o["matched_token"] for o in occ_fb["مجاز"]], ["والمجاز"])

    def test_skip_frontmatter_and_exclude_n_lt_5_and_chrono_warning(self) -> None:
        passages = [
            {
                "book_id": "b1",
                "book_title": "الكتاب القديم",
                "chapter": "مقدمة المحقق",
                "citation": "[الكتاب القديم، ص أ]",
                "century_h": 4,
                "death_ah": 350,
                "text": "مقدمة المحقق: هذا تحقيق معاصر لكتاب البيان.",
            },
            {
                "book_id": "b1",
                "book_title": "الكتاب القديم",
                "chapter": "باب البيان",
                "citation": "[الكتاب القديم، ص 1]",
                "century_h": 4,
                "death_ah": 350,
                "text": "قال المؤلف: البيان هو الإفصاح عن المعنى.",
            },
        ]
        with patch.object(lab_diachronic_lexicon, "_load_inprocess_camel_tools", return_value=(None, None)):
            occ = lab_diachronic_lexicon.find_term_occurrences(passages, ["بيان"], skip_frontmatter=True)
        self.assertEqual(len(occ["بيان"]), 1)
        self.assertIn("ص 1", occ["بيان"][0]["citation"])

        # Group n < 5 excluded from max_jsd / max_cosine_drift; missing chrono triggers warning
        occs = [
            {"term": "بيان", "matched_token": "البيان", "group_key": "كتاب_صغير", "book_id": "g1", "book_title": "كتاب_صغير", "citation": "[ص 1]", "century_h": None, "death_ah": None, "context_window": "البيان", "seq_index": 0},
            {"term": "بيان", "matched_token": "البيان", "group_key": "كتاب_صغير", "book_id": "g1", "book_title": "كتاب_صغير", "citation": "[ص 2]", "century_h": None, "death_ah": None, "context_window": "البيان", "seq_index": 1},
        ] + [
            {"term": "بيان", "matched_token": "البيان", "group_key": "كتاب_كبير", "book_id": "g2", "book_title": "كتاب_كبير", "citation": f"[ص {i}]", "century_h": 5, "death_ah": 450, "context_window": "البيان", "seq_index": i + 2}
            for i in range(5)
        ]
        embs = np.vstack([np.array([[1.0, 0.0]] * 2), np.array([[0.0, 1.0]] * 5)]).astype(np.float32)
        labels = np.array([0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
        coords = np.zeros((7, 2), dtype=np.float32)
        _, summary = lab_diachronic_lexicon.compute_term_drift_and_awwal_istimal("بيان", occs, embs, labels, coords, group_by="book")
        self.assertFalse(summary["chronological_order_verified"])
        self.assertIn("PERINGATAN KERAS", summary["chronological_warning"])
        self.assertEqual(summary["excluded_low_sample_pairs"], 1)
        self.assertEqual(summary["valid_pairs"], 0)
        self.assertEqual(summary["pairwise_drift"][0]["comparison_type"], "unordered_comparison")
        self.assertTrue(summary["pairwise_drift"][0]["unordered_comparison"])
        self.assertIsNone(summary["max_jsd"])
        self.assertIsNone(summary["mean_jsd"])
        self.assertIsNone(summary["max_cosine_drift"])

    def test_diachronic_chart_uses_discrete_legend_and_gray_noise(self) -> None:
        scatter_calls = []
        legend_calls = []

        class _FakeAx:
            def scatter(self, *a, **k):
                scatter_calls.append(k)

            def barh(self, *a, **k):
                return []

            def set_title(self, *a, **k):
                pass

            def set_xlabel(self, *a, **k):
                pass

            def set_ylabel(self, *a, **k):
                pass

            def set_xlim(self, *a, **k):
                pass

            def legend(self, *a, **k):
                legend_calls.append(k)

            def text(self, *a, **k):
                pass

        colorbar_calls = []
        fake_fig = SimpleNamespace(
            colorbar=lambda *a, **k: colorbar_calls.append(1),
            tight_layout=lambda: None,
        )
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_k: None
        fake_mpl.rcParams = {}
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = lambda *a, **k: (fake_fig, [_FakeAx(), _FakeAx()])
        fake_plt.get_cmap = lambda _name: (lambda idx: (0.1 * idx, 0.2, 0.8, 1.0))
        fake_mpl.pyplot = fake_plt

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            expected = out_dir / "preview_chart.png"
            expected.write_bytes(b"PNG")
            cluster_rows = [
                {"term": "بيان", "sense_id": -1, "umap_x": 0.1, "umap_y": 0.2},
                {"term": "بيان", "sense_id": 0, "umap_x": 0.5, "umap_y": 0.6},
            ]
            term_metrics = [{"term": "بيان", "total_occurrences": 2, "max_jsd": 0.25}]
            with (
                patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt}),
                patch.object(lab_diachronic_lexicon, "configure_arabic_matplotlib", return_value="Amiri"),
                patch.object(lab_diachronic_lexicon, "save_figure_safely", return_value=expected),
                patch.object(lab_diachronic_lexicon, "ar", side_effect=lambda s, **_k: f"AR({s})") as mock_ar,
            ):
                res = lab_diachronic_lexicon._render_diachronic_chart(cluster_rows, term_metrics, out_dir)
            self.assertEqual(res, expected)
            self.assertEqual(colorbar_calls, [])
            self.assertEqual(len(legend_calls), 1)
            self.assertTrue(any(c.get("color") == "#9ca3af" for c in scatter_calls))
            self.assertTrue(mock_ar.called)


class TestMejaFBalaghahPrecision(unittest.TestCase):
    def test_stratified_sampling_covers_all_books(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = []
            for bid, title in (("b1", "البيان"), ("b2", "المقامات"), ("b3", "يتيمة الدهر")):
                for pg in range(1, 8):
                    rows.append({"book_id": bid, "book_title": title, "page": pg, "text": f"نص بلاغي من {title} صفحة {pg}."})
            (root / "corpus.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                encoding="utf-8",
            )
            pages = lab_balaghah_rhetoric.load_balaghah_pages(root, max_pages=6)
            self.assertEqual(len(pages), 6)
            self.assertEqual({p["book_id"] for p in pages}, {"b1", "b2", "b3"})

    def test_jinas_rejects_same_root_and_stopwords(self) -> None:
        # Same-root inflections/plurals/enclitics must NOT trigger jinas_naqis (with & without CAMeL)
        text = "قرأ كتاب في كتبه، وقال الشاعر في الشعر، ورأيت رجالا ورجلا، الخ عند ابو زيد وابي بكر."

        def fake_camel(tokens):
            mapping = {
                "كتاب": ("كتاب", "كتب"),
                "كتبه": ("كتاب", "كتب"),
                "الشاعر": ("شاعر", "شعر"),
                "الشعر": ("شعر", "شعر"),
                "رجالا": ("رجل", "رجل"),
                "رجلا": ("رجل", "رجل"),
            }
            return [{"lemma": mapping.get(t, (t, ""))[0], "root": mapping.get(t, (t, ""))[1]} for t in tokens]

        res_camel = lab_balaghah_rhetoric.detect_jinas(text, morph_analyzer=fake_camel)
        self.assertEqual(res_camel["jinas_total"], 0)

        with patch.object(lab_balaghah_rhetoric, "_load_jinas_camel_analyzer", return_value=None):
            res_fb = lab_balaghah_rhetoric.detect_jinas(text)
        self.assertEqual(res_fb["jinas_total"], 0)

    def test_saj_distinguishes_ta_marbutah_from_ha_and_rejects_isnad_and_identical_endings(self) -> None:
        # ة vs ه must NOT match
        res_ta_ha = lab_balaghah_rhetoric.detect_saj("دخل إلى المدرسة، وأخذ كتابه.")
        self.assertEqual(res_ta_ha["rhymed_clauses"], 0)

        # Identical ending له / له must NOT match
        res_rep = lab_balaghah_rhetoric.detect_saj("الحمد له، والشكر له.")
        self.assertEqual(res_rep["rhymed_clauses"], 0)

        # Isnad / name chain (بن ...) must NOT form Saj'
        res_isnad = lab_balaghah_rhetoric.detect_saj(
            "حدثنا محمد بن أحمد بن سعيد، عن عبد الله بن محمد بن رشيد."
        )
        self.assertEqual(res_isnad["rhymed_clauses"], 0)

    def test_majaz_prompt_reclassify_tasybih_and_dedup_guard(self) -> None:
        self.assertIn("القزويني", lab_balaghah_rhetoric.MAJAZ_SYSTEM_PROMPT)
        self.assertIn("أمثلة سلبية", lab_balaghah_rhetoric.MAJAZ_SYSTEM_PROMPT)

        page_text = "كان نور اليقين يضيء القلوب وكشف لك قناع المعنى."
        items = [
            # Mistakenly labeled istiarah when both mushabbah (اليقين) and mushabbah_bih (النور) are present -> reclassified to tasybih
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "نور اليقين",
                "tenor_mushabbah": "اليقين",
                "vehicle_mushabbah_bih": "النور",
                "explanation": "تشبيه اليقين بالنور",
                "confidence": 0.9,
            },
            # Same phrase labeled as both istiarah and kinayah -> deduplicated to higher confidence
            {
                "majaz_type": "istiarah",
                "subtype": "استعارة مكنية",
                "phrase": "كشف لك قناع المعنى",
                "tenor_mushabbah": "المعنى",
                "vehicle_mushabbah_bih": "وجه مقنّع",
                "explanation": "استعارة مكنية شبه فيها المعنى بذي قناع",
                "confidence": 0.94,
            },
            {
                "majaz_type": "kinayah",
                "subtype": "كناية عن صفة",
                "phrase": "كشف لك قناع المعنى",
                "tenor_mushabbah": "",
                "vehicle_mushabbah_bih": "الوضوح",
                "explanation": "كناية عن صفة الوضوح والجلاء",
                "confidence": 0.72,
            },
        ]
        cleaned, counts = lab_balaghah_rhetoric.postprocess_majaz_items(items, page_text=page_text)
        self.assertEqual(counts["reclassified_to_tasybih_count"], 1)
        self.assertEqual(counts["deduped_phrase_count"], 1)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(cleaned[0]["majaz_type"], "tasybih")
        self.assertEqual(cleaned[1]["majaz_type"], "istiarah")

    def test_single_group_renders_bar_chart_not_heatmap(self) -> None:
        bar_calls = []
        imshow_calls = []

        class _FakeBar:
            def get_x(self):
                return 0.0

            def get_width(self):
                return 0.8

        class _FakeAx:
            def bar(self, *a, **k):
                bar_calls.append(a)
                return [_FakeBar() for _ in range(4)]

            def barh(self, *a, **k):
                return []

            def imshow(self, *a, **k):
                imshow_calls.append(1)

            def set_xticks(self, *a, **k):
                pass

            def set_xticklabels(self, *a, **k):
                pass

            def set_yticks(self, *a, **k):
                pass

            def set_yticklabels(self, *a, **k):
                pass

            def invert_yaxis(self):
                pass

            def set_xlim(self, *a, **k):
                pass

            def set_ylim(self, *a, **k):
                pass

            def set_xlabel(self, *a, **k):
                pass

            def set_ylabel(self, *a, **k):
                pass

            def set_title(self, *a, **k):
                pass

            def legend(self, *a, **k):
                pass

            def text(self, *a, **k):
                pass

        fake_fig = SimpleNamespace(colorbar=lambda *a, **k: None, tight_layout=lambda: None)
        fake_mpl = types.ModuleType("matplotlib")
        fake_mpl.use = lambda *_a, **_k: None
        fake_mpl.rcParams = {}
        fake_plt = types.ModuleType("matplotlib.pyplot")
        fake_plt.subplots = lambda *a, **k: (fake_fig, (_FakeAx(), _FakeAx()))
        fake_mpl.pyplot = fake_plt

        fake_fm = types.ModuleType("matplotlib.font_manager")
        fake_fm.FontProperties = lambda *a, **k: None
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            expected = out_dir / "preview_chart.png"
            expected.write_bytes(b"PNG")
            single_row = [
                {
                    "group_key": "كتاب البيان",
                    "saj_density": 0.4,
                    "jinas_per_100w": 1.2,
                    "tibaq_per_100w": 0.8,
                    "majaz_per_100w": 1.5,
                    "matbu_score": 0.7,
                    "masnu_score": 0.3,
                }
            ]
            with (
                patch.dict(sys.modules, {"matplotlib": fake_mpl, "matplotlib.pyplot": fake_plt, "matplotlib.font_manager": fake_fm}),
                patch.object(lab_balaghah_rhetoric, "configure_arabic_matplotlib", return_value="Amiri"),
                patch.object(lab_balaghah_rhetoric, "save_figure_safely", return_value=expected),
                patch.object(lab_balaghah_rhetoric, "ar", side_effect=lambda s, **_k: f"AR({s})"),
            ):
                res = lab_balaghah_rhetoric.render_balaghah_preview_chart(single_row, out_dir)
            self.assertEqual(res, expected)
            self.assertEqual(len(bar_calls), 1)
            self.assertEqual(imshow_calls, [])


if __name__ == "__main__":
    unittest.main()
