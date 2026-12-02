"""Wave 2 Recipe (Zone 3 — Meja C): Arabic 'Arudh Scansion (16-Bahr Engine + Optional ByT5) & Authorship Stylometry."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from reporting import render_report_pdf, write_summary_markdown
from uv_env import ensure_recipe_venv

RECIPE_META = {
    "name": "lab_arudh_stylometry",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "cpu",
}

MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")

# 16 classical Khalil-bin-Ahmad hemistich canonical binary patterns (1=harakah, 0=sukun)
CLASSICAL_BUHUR: List[Tuple[str, str]] = [
    ("الطويل", "110101101010110101101010"),
    ("المديد", "1011010101101011010"),
    ("البسيط", "10101101011010101101110"),
    ("الوافر", "1101110110111011010"),
    ("الكامل", "111011011101101110110"),
    ("الهزج", "11010101101010"),
    ("الرجز", "101011010101101010110"),
    ("الرمل", "101101010110101011010"),
    ("السريع", "1010110101011010110"),
    ("المنسرح", "101011010101011010110"),
    ("الخفيف", "101101010110101011010"),
    ("المضارع", "11010101011010"),
    ("المقتضب", "10101011010110"),
    ("المجتث", "10110101011010"),
    ("المتقارب", "11010110101101011010"),
    ("المتدارك", "10110101101011010110"),
]

# Curated Classical Arabic Huruf Ma'ani & function words for stylometry (Tahqiq al-Nisbah)
DEFAULT_HURUF_MAANI: List[str] = [
    "في", "من", "على", "إلى", "عن", "أن", "إن", "ما", "لا", "قد",
    "ثم", "بل", "لكن", "إذ", "إذا", "حيث", "لم", "لن", "ليس", "كان",
    "هو", "هي", "هم", "هذا", "هذه", "ذلك", "تلك", "التي", "الذي", "الذين",
    "مع", "عند", "بين", "قبل", "بعد", "فوق", "تحت", "دون", "غير", "سوى",
    "أو", "أم", "حتى", "كي", "لكي", "لأن", "كما", "مثل", "كل", "بعض",
    "أي", "كيف", "متى", "أين", "هل", "ألا", "أما", "إما", "لولا", "لو",
    "إنما", "فإن", "وإن", "ولا", "وما", "وقد", "فقد", "ولم", "فلم", "ولكن",
    "منها", "منه", "فيه", "فيها", "عليه", "عليها", "إليه", "إليها", "بها", "به",
]

SHAMSIYYAH = set("تثدذرزسشصضطظلن")
HARAKAT = set("\u064E\u064F\u0650")  # fatha, damma, kasra
TANWIN = {"\u064B": "\u064Eنْ", "\u064C": "\u064Fنْ", "\u064D": "\u0650نْ"}
SHADDAH = "\u0651"
SUKUN = "\u0652"
MAD_LETTERS = set("اويى")


def resolve_arudh_model_ref(ref: str) -> Tuple[str, str]:
    """Disambiguate Drive model references (drive:<name>, models/<name>) from HF repo IDs."""
    raw = ref.strip()
    if raw.startswith("drive:"):
        name = raw[len("drive:") :].strip()
        if not name or name in (".", "..") or ".." in name or not MODEL_NAME_RE.match(name):
            raise ValueError(f"Nama model Drive tidak valid: '{name}'")
        return ("drive", name)
    if raw.startswith("models/"):
        name = raw[len("models/") :].strip()
        if not name or name in (".", "..") or ".." in name or not MODEL_NAME_RE.match(name):
            raise ValueError(f"Nama model Drive tidak valid: '{name}'")
        return ("drive", name)
    if not raw or ".." in raw:
        raise ValueError(f"Referensi arudh_model tidak valid: '{raw}'")
    return ("hf", raw)


def _kitabah_arudhiyyah(text: str) -> str:
    """Apply core classical Arabic 'arudhi orthographic rules."""
    s = re.sub(r"[\u0640،؛؟.,!:\-\(\)\[\]\"']", "", text).strip()
    s = re.sub(r"\s+", " ", s)
    # Expand alif maddah (آ -> أَا)
    s = s.replace("آ", "أَا")
    # Expand tanwin to harakah + nun sakinah
    for tw, repl in TANWIN.items():
        s = s.replace(tw, repl)
    # Handle al-shamsiyyah & al-qamariyyah
    words = s.split(" ")
    out_words: List[str] = []
    for idx, w in enumerate(words):
        if w.startswith("ال") and len(w) > 2:
            nxt = w[2]
            if nxt in SHAMSIYYAH:
                prefix = "أَ" if idx == 0 else ""
                w = prefix + nxt + SUKUN + nxt + w[3:]
            else:
                prefix = "أَ" if idx == 0 else ""
                w = prefix + "لْ" + w[2:]
        # Expand shaddah (C + shaddah -> C + sukun + C)
        expanded: List[str] = []
        for ch in w:
            if ch == SHADDAH and expanded:
                prev = expanded[-1]
                expanded.append(SUKUN)
                expanded.append(prev)
            else:
                expanded.append(ch)
        out_words.append("".join(expanded))
    return " ".join(out_words)


def _arudhi_to_binary(kitabah: str) -> str:
    """Convert kitabah 'arudhiyyah into binary 1 (harakah) / 0 (sukun) prosodic string."""
    bits: List[str] = []
    chars = [c for c in kitabah if c != " "]
    i = 0
    while i < len(chars):
        ch = chars[i]
        if ch in HARAKAT or ch == SUKUN or ch == SHADDAH:
            i += 1
            continue
        nxt = chars[i + 1] if i + 1 < len(chars) else ""
        if nxt == SUKUN:
            bits.append("0")
            i += 2
        elif nxt in HARAKAT:
            bits.append("1")
            i += 2
        elif ch in MAD_LETTERS and bits and bits[-1] == "1":
            bits.append("0")
            i += 1
        else:
            # Undiacritized consonant fallback: assume vowelized unless final
            bits.append("0" if i == len(chars) - 1 else "1")
            i += 1
    return "".join(bits)


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _match_bahr(pattern: str) -> Tuple[str, float]:
    if not pattern:
        return ("غير محدد", 0.0)
    best_name = CLASSICAL_BUHUR[0][0]
    best_score = 0.0
    for name, canon in CLASSICAL_BUHUR:
        dist = _levenshtein(pattern, canon)
        denom = max(len(pattern), len(canon), 1)
        score = max(0.0, 1.0 - (dist / denom))
        if score > best_score:
            best_score = score
            best_name = name
    return (best_name, round(best_score, 4))


def parse_byt5_arudh_output(raw: str) -> Dict[str, Any]:
    """Parse ByT5 output in any of 3 schemas: binary 1/0, 'bahr: X | pattern: Y', or Arabic kitabah."""
    txt = (raw or "").strip()
    m = re.search(r"bahr\s*:\s*([^|]+)\|\s*pattern\s*:\s*([01\s]+)", txt, re.IGNORECASE)
    if m:
        bahr = m.group(1).strip()
        pat = re.sub(r"\s+", "", m.group(2))
        _, conf = _match_bahr(pat)
        return {"bahr": bahr, "pattern": pat, "confidence": conf}

    stripped_bits = re.sub(r"\s+", "", txt)
    if stripped_bits and set(stripped_bits).issubset({"0", "1"}):
        bahr, conf = _match_bahr(stripped_bits)
        return {"bahr": bahr, "pattern": stripped_bits, "confidence": conf}

    kitabah = _kitabah_arudhiyyah(txt)
    pat = _arudhi_to_binary(kitabah)
    bahr, conf = _match_bahr(pat)
    return {"bahr": bahr, "pattern": pat, "confidence": conf, "kitabah_arudhiyyah": kitabah}


def _extract_rawi(text: str) -> str:
    clean = re.sub(r"[\u064B-\u065F\u0670\s\W0-9]", "", text)
    if not clean:
        return ""
    # Strip trailing weak ishba' letter if preceded by consonant
    if len(clean) >= 2 and clean[-1] in ("ا", "و", "ي", "ى", "ه"):
        return clean[-2]
    return clean[-1]


def scan_arabic_verse(line: str) -> Dict[str, Any]:
    """Scan a single Arabic poetic line (split into sadr + ajuz hemistichs)."""
    parts = [p.strip() for p in re.split(r"\*\*\*|\||\t|\s{3,}", line.strip()) if p.strip()]
    sadr = parts[0] if parts else line.strip()
    ajuz = parts[1] if len(parts) > 1 else ""

    k_sadr = _kitabah_arudhiyyah(sadr)
    p_sadr = _arudhi_to_binary(k_sadr)
    bahr, conf = _match_bahr(p_sadr)

    k_ajuz = _kitabah_arudhiyyah(ajuz) if ajuz else ""
    p_ajuz = _arudhi_to_binary(k_ajuz) if ajuz else ""
    kitabah = f"{k_sadr} *** {k_ajuz}" if k_ajuz else k_sadr
    full_pat = f"{p_sadr} {p_ajuz}".strip()

    return {
        "original": line.strip(),
        "sadr": sadr,
        "ajuz": ajuz,
        "kitabah_arudhiyyah": kitabah,
        "pattern": full_pat,
        "bahr": bahr,
        "rawi": _extract_rawi(ajuz or sadr),
        "confidence": conf,
    }


def _tokenize_arabic(text: str) -> List[str]:
    clean = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)
    return re.findall(r"[\u0621-\u064A]+", clean)


def compute_burrows_delta(
    docs: Dict[str, str],
    function_words: Optional[List[str]] = None,
    n_mfw: int = 100,
) -> Dict[str, Any]:
    """Compute Burrows' Delta (z-score Manhattan distance) across Arabic documents."""
    if len(docs) < 2:
        raise ValueError("Stylometry memerlukan minimal 2 dokumen untuk dibandingkan.")

    doc_names = list(docs.keys())
    tokenized = {name: _tokenize_arabic(txt) for name, txt in docs.items()}
    corpus_counts: Counter[str] = Counter()
    for toks in tokenized.values():
        corpus_counts.update(toks)

    fw_list = list(function_words or DEFAULT_HURUF_MAANI)
    mfw = [w for w, _ in corpus_counts.most_common(max(10, n_mfw))]
    features = list(dict.fromkeys(fw_list + mfw))
    features = [f for f in features if corpus_counts[f] > 0]
    if not features:
        features = list(corpus_counts.keys())[:20]

    # Relative frequencies per document
    rel_freqs: Dict[str, Dict[str, float]] = {}
    for name, toks in tokenized.items():
        total = max(1, len(toks))
        c = Counter(toks)
        rel_freqs[name] = {f: c[f] / total for f in features}

    # Feature means & stds across corpus
    means: Dict[str, float] = {}
    stds: Dict[str, float] = {}
    for f in features:
        vals = [rel_freqs[n][f] for n in doc_names]
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / max(1, len(vals))
        means[f] = mu
        stds[f] = math.sqrt(var) if var > 1e-12 else 1.0

    zscores = {
        n: {f: (rel_freqs[n][f] - means[f]) / stds[f] for f in features}
        for n in doc_names
    }

    dist_matrix: Dict[str, Dict[str, float]] = {n: {} for n in doc_names}
    for a in doc_names:
        for b in doc_names:
            delta = sum(abs(zscores[a][f] - zscores[b][f]) for f in features) / max(1, len(features))
            dist_matrix[a][b] = round(delta, 4)

    return {
        "documents": doc_names,
        "feature_count": len(features),
        "distance_matrix": dist_matrix,
        "top_function_words": [
            (w, corpus_counts[w]) for w in fw_list if corpus_counts[w] > 0
        ][:15],
    }


_BYT5_WORKER = r'''
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"])
model = AutoModelForSeq2SeqLM.from_pretrained(cfg["model_path"]).to(device)
prefix = cfg.get("prefix", "arudh: ")

preds = []
for hemi in cfg["hemistichs"]:
    inp = tokenizer(f"{prefix}{hemi}", return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        out_ids = model.generate(**inp, max_new_tokens=96)
    preds.append(tokenizer.decode(out_ids[0], skip_special_tokens=True))

Path(cfg["preds_out"]).write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
'''


_PLOT_WORKER = r'''
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["runner_dir"])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import reporting

analysis = json.loads(Path(cfg["analysis_path"]).read_text(encoding="utf-8"))
output_dir = Path(cfg["output_dir"])
has_arudh = bool(analysis.get("arudh"))
has_stylo = bool(analysis.get("stylometry"))

ncols = 2 if (has_arudh and has_stylo) else 1
fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 4.6))
if ncols == 1:
    axes = [axes]

ax_idx = 0
if has_arudh:
    ax = axes[ax_idx]
    ax_idx += 1
    counts = analysis["arudh"].get("bahr_counts") or {}
    if counts:
        labels = [reporting.shape_arabic_text(k) for k in counts.keys()]
        vals = list(counts.values())
        ax.barh(labels, vals, color="#2563eb")
        ax.set_title(reporting.shape_arabic_text("توزيع البحور العروضية (Meter Distribution)"))
        ax.set_xlabel("Verses")

if has_stylo:
    ax = axes[ax_idx]
    dm = analysis["stylometry"]["distance_matrix"]
    names = analysis["stylometry"]["documents"]
    mat = np.array([[dm[a][b] for b in names] for a in names], dtype=float)
    im = ax.imshow(mat, cmap="viridis_r")
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    short_names = [reporting.shape_arabic_text(n[:16]) for n in names]
    ax.set_xticklabels(short_names, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(short_names, fontsize=8)
    ax.set_title("Burrows' Delta Distance Matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

fig.tight_layout()
reporting.save_preview_chart(fig, output_dir, filename="preview_chart.png")
'''


def _strip_md_metadata(text: str) -> str:
    """Strip YAML frontmatter and Shamela citation headings before stylometric analysis."""
    cleaned = re.sub(r"^---\s*\n.*?\n---\s*\n?", "", text, count=1, flags=re.DOTALL)
    cleaned = re.sub(r"^##\s*\[ج[^\n]+\]\s*$", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def _load_documents(input_dir: Path) -> Dict[str, str]:
    docs: Dict[str, str] = {}
    all_files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in (".txt", ".md", ".jsonl")
        and p.name != "SUMMARY_FOR_GEMINI.md"
    )
    text_md_files = [p for p in all_files if p.suffix.lower() in (".txt", ".md")]
    jsonl_files = [p for p in all_files if p.suffix.lower() == ".jsonl"]

    for p in text_md_files:
        rel = p.relative_to(input_dir)
        label = f"{rel.parent.name}__{p.stem}" if len(rel.parts) > 1 else p.stem
        raw = p.read_text(encoding="utf-8", errors="ignore")
        docs[label] = _strip_md_metadata(raw) if p.suffix.lower() == ".md" else raw

    # Skip combined corpus.jsonl if per-book .md/.txt files are already loaded (prevents double-counting)
    if not text_md_files:
        for p in jsonl_files:
            grouped: Dict[str, List[str]] = {}
            for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception:
                    continue
                txt = str(rec.get("text") or "").strip()
                if not txt:
                    continue
                bid = str(rec.get("book_id") or p.stem)
                grouped.setdefault(f"book_{bid}" if bid != p.stem else p.stem, []).append(txt)
            for label, parts in grouped.items():
                docs[label] = "\n".join(parts)

    return docs


def run(ctx: Any) -> None:
    task = str(ctx.params.get("task") or "both").lower()
    if task not in ("arudh", "stylometry", "both"):
        raise ValueError(f"Task tidak valid: '{task}'. Gunakan 'arudh', 'stylometry', atau 'both'.")

    arudh_model = str(ctx.params.get("arudh_model") or "").strip()
    prompt_prefix = str(ctx.params.get("arudh_prompt_prefix") or "arudh: ")
    poem_lines_param = list(ctx.params.get("poem_lines") or [])
    function_words = list(ctx.params.get("function_words") or DEFAULT_HURUF_MAANI)
    n_mfw = int(ctx.params.get("n_mfw") or 100)
    target_doc = str(ctx.params.get("target_doc") or "").strip()

    if ctx.tokens.get("hf_token"):
        os.environ["HF_TOKEN"] = str(ctx.tokens["hf_token"])

    docs = _load_documents(ctx.input_dir)
    analysis: Dict[str, Any] = {"task": task}
    highlights: List[str] = []

    if task in ("arudh", "both"):
        lines = [str(l).strip() for l in poem_lines_param if str(l).strip()]
        if not lines:
            for txt in docs.values():
                for ln in txt.splitlines():
                    if len(ln.strip()) >= 6:
                        lines.append(ln.strip())
        if not lines:
            raise FileNotFoundError("Tidak ada bait syair ditemukan pada poem_lines maupun drive_input.")

        ctx.report_progress(25, f"Menjalankan taqti' 'arudhi untuk {len(lines)} bait...")
        scanned = [scan_arabic_verse(ln) for ln in lines[:500]]
        backend_used = "deterministic_khalil_16bahr"

        if arudh_model:
            ref_kind, ref_target = resolve_arudh_model_ref(arudh_model)
            model_path = ref_target
            with tempfile.TemporaryDirectory() as td:
                tdir = Path(td)
                if ref_kind == "drive" and ctx.drive_io:
                    ctx.report_progress(35, f"Mengunduh checkpoint ByT5 dari Drive:/Colab-Hub/models/{ref_target}/...")
                    local_model_dir = tdir / "drive_model"
                    ctx.drive_io.resolve_and_download_input(f"models/{ref_target}", local_model_dir)
                    model_path = str(local_model_dir)

                constraints = Path("/tmp/colab_hub/recipes/constraints/lab_arudh_stylometry.txt")
                py_bin = ensure_recipe_venv(
                    "lab_arudh_stylometry",
                    packages=["transformers", "sentencepiece"],
                    constraints_path=constraints if constraints.exists() else None,
                    system_site_packages=True,
                )
                worker_py = tdir / "byt5_worker.py"
                cfg_json = tdir / "byt5_cfg.json"
                preds_out = tdir / "preds.json"
                worker_py.write_text(_BYT5_WORKER, encoding="utf-8")
                cfg_json.write_text(
                    json.dumps(
                        {
                            "model_path": model_path,
                            "prefix": prompt_prefix,
                            "hemistichs": [h for v in scanned for h in (v["sadr"], v["ajuz"] or v["sadr"])],
                            "preds_out": str(preds_out),
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
                subprocess.run([str(py_bin), str(worker_py), str(cfg_json)], check=True)
                preds = json.loads(preds_out.read_text(encoding="utf-8"))
                for idx, v in enumerate(scanned):
                    p_sadr = parse_byt5_arudh_output(preds[idx * 2])
                    p_ajuz = parse_byt5_arudh_output(preds[idx * 2 + 1]) if v["ajuz"] else None
                    v["bahr"] = p_sadr["bahr"]
                    v["pattern"] = f"{p_sadr['pattern']} {p_ajuz['pattern']}".strip() if p_ajuz else p_sadr["pattern"]
                    v["confidence"] = p_sadr["confidence"]
                    v["byt5_raw"] = {"sadr": preds[idx * 2], "ajuz": preds[idx * 2 + 1] if v["ajuz"] else ""}
                backend_used = f"byt5:{arudh_model}"

        bahr_counts = Counter(v["bahr"] for v in scanned)
        dominant_bahr, dom_count = bahr_counts.most_common(1)[0]
        analysis["arudh"] = {
            "backend": backend_used,
            "verse_count": len(scanned),
            "dominant_bahr": dominant_bahr,
            "bahr_counts": dict(bahr_counts),
            "verses": scanned,
        }
        highlights.append(
            f"'Arudh ({backend_used}): {len(scanned)} verses scanned; dominant meter = `{dominant_bahr}` ({dom_count}/{len(scanned)})."
        )

    if task in ("stylometry", "both"):
        if len(docs) >= 2:
            ctx.report_progress(60, f"Menghitung Burrows' Delta & huruf ma'ani pada {len(docs)} dokumen...")
            stylo = compute_burrows_delta(docs, function_words=function_words, n_mfw=n_mfw)
            if target_doc and target_doc in stylo["distance_matrix"]:
                ranking = sorted(
                    (
                        {"document": other, "delta": score}
                        for other, score in stylo["distance_matrix"][target_doc].items()
                        if other != target_doc
                    ),
                    key=lambda x: x["delta"],
                )
                stylo["target_ranking"] = ranking
                if ranking:
                    highlights.append(
                        f"Tahqiq al-nisbah for `{target_doc}`: closest match = `{ranking[0]['document']}` (Delta = {ranking[0]['delta']})."
                    )
            else:
                highlights.append(
                    f"Stylometry computed across {len(docs)} documents using {stylo['feature_count']} features."
                )
            analysis["stylometry"] = stylo
        elif task == "stylometry":
            raise ValueError("Task 'stylometry' memerlukan minimal 2 file teks pada drive_input.")

    analysis_path = ctx.output_dir / "analysis.json"
    analysis_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render preview_chart.png with connected Arabic RTL labels (via uv venv when running on Colab with DriveIO)
    chart_path: Optional[Path] = None
    plot_py_bin = os.sys.executable
    if ctx.drive_io is not None:
        try:
            constraints = Path("/tmp/colab_hub/recipes/constraints/lab_arudh_stylometry.txt")
            plot_py_bin = str(
                ensure_recipe_venv(
                    "lab_arudh_stylometry",
                    packages=["matplotlib", "numpy", "scikit-learn", "arabic-reshaper", "python-bidi"],
                    constraints_path=constraints if constraints.exists() else None,
                    system_site_packages=True,
                )
            )
        except Exception:
            plot_py_bin = os.sys.executable

    try:
        with tempfile.TemporaryDirectory() as td:
            p_py = Path(td) / "plot.py"
            p_cfg = Path(td) / "plot_cfg.json"
            p_py.write_text(_PLOT_WORKER, encoding="utf-8")
            p_cfg.write_text(
                json.dumps(
                    {
                        "runner_dir": str(Path(__file__).resolve().parents[1] / "runner"),
                        "analysis_path": str(analysis_path),
                        "output_dir": str(ctx.output_dir),
                    }
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [plot_py_bin, str(p_py), str(p_cfg)],
                check=False,
                stderr=subprocess.DEVNULL if plot_py_bin == os.sys.executable else None,
            )
            if (ctx.output_dir / "preview_chart.png").exists():
                chart_path = ctx.output_dir / "preview_chart.png"
    except Exception:
        pass

    sections = [("Key Findings", "\n".join(highlights))]
    if "arudh" in analysis:
        sample_v = [
            f"- {v['bahr']} ({v['confidence']}): {v['original'][:90]} -> {v['pattern']}"
            for v in analysis["arudh"]["verses"][:12]
        ]
        sections.append(("'Arudh Scansion Sample", "\n".join(sample_v)))
    if "stylometry" in analysis and analysis["stylometry"].get("target_ranking"):
        rank_lines = [
            f"- {r['document']}: Delta = {r['delta']}"
            for r in analysis["stylometry"]["target_ranking"][:10]
        ]
        sections.append(("Authorship Ranking (Burrows' Delta)", "\n".join(rank_lines)))

    render_report_pdf(
        ctx.output_dir,
        title="Meja C — Arabic 'Arudh & Stylometry Report",
        sections=sections,
        image_paths=[chart_path] if chart_path else [],
        rtl=True,
    )

    write_summary_markdown(
        ctx.output_dir,
        title="Meja C — 'Arudh Prosody & Authorship Stylometry",
        metadata={
            "task": task,
            "arudh_model": arudh_model or "deterministic_khalil_16bahr",
            "documents_loaded": len(docs),
            "target_doc": target_doc or "(none)",
        },
        highlights=highlights or ["Analisis Meja C selesai."],
    )
    ctx.report_progress(92, "Meja C selesai.")
