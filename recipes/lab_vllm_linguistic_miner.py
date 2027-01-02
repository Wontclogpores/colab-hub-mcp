"""Zone 3 Recipe (Turats — Meja K): Batch vLLM Structured Linguistic Miner ('Ilal, Syawahid, Speech Acts, Custom Schema).

Executes structured JSON decoding in an isolated `/tmp/venv_vllm` subprocess via
`runner/uv_env.py` + `runner/workers/vllm_batch_worker.py` with automatic VRAM-aware
model selection (L4 24GB -> 14B AWQ, A100 40/80GB -> 32B AWQ) and 50-page incremental
Drive checkpointing.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from arabic_text import strip_tashkil
from corpus_loader import load_corpus_records
try:
    from corpus_utils import stratified_sample_pages, strip_turats_editorial_apparatus
except ImportError:
    from runner.corpus_utils import stratified_sample_pages, strip_turats_editorial_apparatus
from reporting import render_report_pdf, write_summary_markdown
from uv_env import (
    ensure_vllm_venv,
    resolve_constraints_path,
    resolve_worker_script_path,
)

# Import pure-Python helpers from vllm_batch_worker (no vllm/torch import at module level)
_WORKERS_DIR = Path(__file__).resolve().parents[1] / "runner" / "workers"
if str(_WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKERS_DIR))
_COLAB_WORKERS_DIR = Path("/tmp/colab_hub/runner/workers")
if _COLAB_WORKERS_DIR.exists() and str(_COLAB_WORKERS_DIR) not in sys.path:
    sys.path.insert(0, str(_COLAB_WORKERS_DIR))

from vllm_batch_worker import (  # noqa: E402
    CHECKPOINT_EVERY_PAGES,
    DEFAULT_A100_MODEL_ID,
    DEFAULT_L4_MODEL_ID,
    detect_gpu_vram_gb,
    has_language_leak_in_parsed,
    select_vllm_model_profile,
)

RECIPE_META = {
    "name": "lab_vllm_linguistic_miner",
    "zone": "turats",
    "wave": 2,
    "default_gpu_profile": "l4",
}

VALID_TASK_PRESETS: Tuple[str, ...] = (
    "ilal_nahwiyyah",
    "syawahid_syiriyyah",
    "speech_acts",
    "custom_schema",
)
DEFAULT_TASK_PRESET = "ilal_nahwiyyah"
DEFAULT_MAX_PAGES = 500
CORPUS_EXTS = (".jsonl", ".parquet", ".txt", ".md", ".markdown", ".ara1")
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)

CANONICAL_16_BAHR: Tuple[str, ...] = (
    "الطويل",
    "المديد",
    "البسيط",
    "الوافر",
    "الكامل",
    "الهزج",
    "الرجز",
    "الرمل",
    "السريع",
    "المنسرح",
    "الخفيف",
    "المضارع",
    "المقتضب",
    "المجتث",
    "المتقارب",
    "المتدارك",
)
_BAHR_LOOKUP: Dict[str, str] = {}
for _b in CANONICAL_16_BAHR:
    _BAHR_LOOKUP[_b] = _b
    if _b.startswith("ال"):
        _BAHR_LOOKUP[_b[2:]] = _b

_FICTIONAL_RAWIS: Tuple[str, ...] = (
    "الحارث بن همام",
    "حارث بن همام",
    "عيسى بن هشام",
    "ابو زيد السروجي",
    "أبو زيد السروجي",
    "ابو الفتح الاسكندري",
    "أبو الفتح الإسكندري",
)

# ---------------------------------------------------------------------------
# Strict JSON Schemas & System Prompts per Preset
# ---------------------------------------------------------------------------

PRESET_SPECS: Dict[str, Dict[str, Any]] = {
    "ilal_nahwiyyah": {
        "title": "Ekstraktor 'Ilal Nahwiyyah (العلل النحوية)",
        "system_prompt": (
            "أنت محقق متخصص في النحو العربي وأصوله (العلل النحوية).\n"
            "استخرج من النص فقط التعليلات النحوية الصريحة (التي تفسر سبب حكم إعرابي أو صرفي أو تركيبي)، وصنّفها بدقة:\n"
            "- qiyas: الحمل على النظير أو القياس على أصل مطرد.\n"
            "- sama: الاحتجاج بالسماع أو الشواهد المروية عن العرب.\n"
            "- takhfif: التعليل بالاستثقال أو طلب الخفة وتجنب توالي الأمثال.\n"
            "- haml_ala_mana: الحمل على المعنى أو التضمين دون اللفظ.\n"
            "- istihsan: العدول عن القياس لوجه بلاغي أو عرفي مستحسن.\n"
            "- awlawiyyah: حصراً عند الترجيح الصريح بين وجهين إعرابيين أو حكمين بلفظ يدل على الأولوية (مثل: أولى، أحق، أرجح، أقوى)؛ يُمنع منعاً باتاً استخدام awlawiyyah بوصفه تصنيفاً افتراضياً عاماً، واستعمل other إذا لم ينطبق أي نوع آخر.\n"
            "- other: تعليل نحوي صريح لا يندرج تحت الأنواع الستة السابقة.\n\n"
            "محظورات صارمة (أمثلة سلبية يجب تجاهلها وإعادة {\"has_ilal\": false, \"items\": []} إذا خلا النص من علل حقيقية):\n"
            "1. لا تستخرج شروح الغريب والغُلوس المعجمية المجردة (مثل: «الهِزَبْر: الأسد» أو تفسير معنى لفظة دون علة نحوية).\n"
            "2. لا تستخرج أبيات الشعر الخام أو شروح الدواوين الأدبية أو تراجم الأعلام والسير التي لا تتضمن تعليلاً نحوياً صريحاً.\n"
            "3. لا تستخرج مجرد تقرير القاعدة أو الحكم (مثل: «الفاعل مرفوع») إذا لم يذكر النص سبب ذلك الحكم، ولا تستخرج جملاً مبتورة تنتهي بنقطتين أو أداة تعليل ناقصة مثل «؛ لأنه».\n"
            "4. اكتب حقل rule_topic باللغة العربية الفصحى حصراً (مثل «منع الصرف»، «حذف النون») ويُمنع كتابة أسماء إنجليزية فيه مثل qiyas أو istihsan أو other.\n"
            "5. املأ حقل confidence بقيمة رقمية دقيقة بين 0.0 و 1.0، ولا تستخرج أي عنصر يقل يقينه عن 0.70.\n\n"
            "أمثلة إيجابية (JSON):\n"
            "- نص: «ومُنع أحمدُ من الصرف للعلمية ووزن الفعل، ولأنه أشبه الفعل المضارع في أوله» -> "
            "{\"has_ilal\": true, \"items\": [{\"rule_topic\": \"منع الصرف للعلمية ووزن الفعل\", \"illah_type\": \"qiyas\", \"illah_text\": \"مُنع أحمد من الصرف للعلمية ووزن الفعل؛ لأنه أشبه الفعل المضارع في أوله\", \"cited_grammarian\": \"\", \"example_quote\": \"أحمدُ\", \"confidence\": 0.95}]}\n"
            "- نص: «وحُذفت النون من لم يكُ تخفيفاً لكثرة الاستعمال واستثقال اجتماع المثلين» -> "
            "{\"has_ilal\": true, \"items\": [{\"rule_topic\": \"حذف نون يكن المجزومة\", \"illah_type\": \"takhfif\", \"illah_text\": \"حُذفت النون من لم يكُ تخفيفاً لكثرة الاستعمال واستثقال اجتماع المثلين\", \"cited_grammarian\": \"\", \"example_quote\": \"لم يكُ\", \"confidence\": 0.94}]}\n\n"
            "أمثلة سلبية (واجب إرجاع قائمة فارغة):\n"
            "- شرح ديوان شعر (شرح ديوان المتنبي): «يقول الشاعر مادحاً سيف الدولة: على قدر أهل العزم تأتي العزائم، يريد أن الهمم تعلو بقدر أصحابها.» -> {\"has_ilal\": false, \"items\": []}\n"
            "- ترجمة علم (وفيات الأعيان): «أبو الفتح عثمان بن جني الموصلي، ولد بالموصل قبل سنة ثلاثين وثلاثمائة، وتوفي ببغداد سنة اثنتين وتسعين وثلاثمائة.» -> {\"has_ilal\": false, \"items\": []}\n\n"
            "أعد النتيجة بصيغة JSON مطابقة تماماً للمخطط المطلوب دون أي نص إضافي أو تكرار."
        ),
        "user_prompt_template": (
            "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
            "النص:\n{text}\n\n"
            "استخرج العلل النحوية الصريحة الواردة في هذا المقطع بصيغة JSON (أو أعد قائمة فارغة إذا لم توجد علة نحوية)."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "has_ilal": {"type": "boolean"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "rule_topic": {"type": "string"},
                            "illah_type": {
                                "type": "string",
                                "enum": [
                                    "qiyas",
                                    "sama",
                                    "takhfif",
                                    "haml_ala_mana",
                                    "istihsan",
                                    "awlawiyyah",
                                    "other",
                                ],
                            },
                            "illah_text": {"type": "string"},
                            "cited_grammarian": {"type": "string"},
                            "example_quote": {"type": "string"},
                            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                        "required": ["rule_topic", "illah_type", "illah_text", "example_quote", "confidence"],
                    },
                },
            },
            "required": ["has_ilal", "items"],
        },
        "category_field": "illah_type",
    },
    "syawahid_syiriyyah": {
        "title": "Ekstraktor Syawahid Syi'riyyah (الشواهد الشعرية)",
        "system_prompt": (
            "أنت محقق متخصص في الشواهد الشعرية في كتب النحو واللغة والأدب العربي. "
            "استخرج كل بيت شعر أو شطر شعر في النص مع تحديد الصدر (shatr_awal) والعجز (shatr_thani) بدقة "
            "دون تقطيع الصدر إلى جزأين أو إسقاط العجز. "
            "فرّق بين الراوي القصصي الخيالي (مثل الحارث بن همام أو عيسى بن هشام) وبين الشاعر الحقيقي: "
            "لا تضع الراوي في poet_name بل اكتب اسم الشاعر الحقيقي بصيغة الرفع (مثل 'أبو عبادة' لا 'أبي عبادة') أو 'مجهول'. "
            "قيّد bahr_hint بأحد البحور الستة عشر الفصحى فقط أو null إذا لم يتبين البحر يقيناً. "
            "اجعل witness_phrase و grammatical_point قيمتهما null إذا كان النص أدبياً (مثل المقامات) ولم يُستشهد فيه بالبيت لقاعدة نحوية أو لغوية صريحة. "
            "أعد النتيجة بصيغة JSON مطابقة تماماً للمخطط المطلوب دون أي نص إضافي."
        ),
        "user_prompt_template": (
            "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
            "النص:\n{text}\n\n"
            "استخرج الأبيات والشواهد الشعرية الواردة في هذا المقطع بصيغة JSON."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "has_syawahid": {"type": "boolean"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "shatr_awal": {"type": "string"},
                            "shatr_thani": {"type": ["string", "null"]},
                            "poet_name": {"type": "string"},
                            "bahr_hint": {
                                "type": ["string", "null"],
                                "enum": [*CANONICAL_16_BAHR, None],
                            },
                            "witness_phrase": {"type": ["string", "null"]},
                            "grammatical_point": {"type": ["string", "null"]},
                            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                        "required": ["shatr_awal", "poet_name"],
                    },
                },
            },
            "required": ["has_syawahid", "items"],
        },
        "category_field": "poet_name",
    },
    "speech_acts": {
        "title": "Anotator Tindak Tutur Klasik (الخبر والإنشاء)",
        "system_prompt": (
            "أنت باحث متخصص في علم المعاني والتداولية العربية (الخبر والإنشاء الطلبي وغير الطلبي). "
            "حدد الأفعال الكلامية البارزة في النص وصنفها إلى: خبر (ابتدائي/طلبي/إنكاري)، "
            "أو إنشاء طلبي (أمر، نهي، استفهام، تمنٍّ، نداء)، أو إنشاء غير طلبي (مدح، ذم، تعجب، قسم، رجاء)، "
            "مع بيان الغرض البلاغي التداولي. أعد النتيجة بصيغة JSON مطابقة للمخطط فقط."
        ),
        "user_prompt_template": (
            "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
            "النص:\n{text}\n\n"
            "استخرج الأفعال الكلامية (الخبر والإنشاء) في هذا المقطع بصيغة JSON."
        ),
        "json_schema": {
            "type": "object",
            "properties": {
                "has_speech_acts": {"type": "boolean"},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "utterance": {"type": "string"},
                            "macro_type": {
                                "type": "string",
                                "enum": ["khabar", "insha_talabi", "insha_ghayr_talabi"],
                            },
                            "subtype": {"type": "string"},
                            "pragmatic_force": {"type": "string"},
                            "speaker_role": {"type": "string"},
                            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                        },
                        "required": ["utterance", "macro_type", "subtype", "pragmatic_force"],
                    },
                },
            },
            "required": ["has_speech_acts", "items"],
        },
        "category_field": "macro_type",
    },
}


def validate_custom_json_schema(schema: Any) -> Dict[str, Any]:
    """Validate that a user-provided custom JSON schema is a well-formed object schema."""
    if not isinstance(schema, dict):
        raise ValueError("custom_json_schema harus berupa JSON object (dict).")
    if schema.get("type") != "object":
        raise ValueError("custom_json_schema harus memiliki '\"type\": \"object\"' pada level akar.")
    props = schema.get("properties")
    if not isinstance(props, dict) or len(props) == 0:
        raise ValueError("custom_json_schema harus memiliki 'properties' non-kosong.")
    try:
        import jsonschema  # type: ignore[import-not-found]

        jsonschema.Draft7Validator.check_schema(schema)
    except ImportError:
        pass
    except Exception as exc:
        raise ValueError(f"custom_json_schema tidak valid menurut JSON Schema: {exc}") from exc
    return schema


def resolve_task_spec(
    task_preset: str,
    custom_json_schema: Optional[Dict[str, Any]] = None,
    custom_instruction: Optional[str] = None,
) -> Dict[str, Any]:
    """Resolve preset prompt + strict JSON schema (or validate custom_schema)."""
    preset = (task_preset or DEFAULT_TASK_PRESET).strip().lower()
    if preset not in VALID_TASK_PRESETS:
        raise ValueError(
            f"task_preset '{preset}' tidak valid. Pilihan: {', '.join(VALID_TASK_PRESETS)}."
        )

    extra_instr = (custom_instruction or "").strip()
    if preset == "custom_schema":
        schema = validate_custom_json_schema(custom_json_schema)
        sys_prompt = extra_instr or (
            "أنت باحث متخصص في التراث العربي. استخرج البيانات المطلوبة بدقة من النص "
            "وأعد كائن JSON يطابق المخطط المطلوب حرفياً دون أي شرح خارجي."
        )
        return {
            "preset": preset,
            "title": "Custom Structured Extraction Schema",
            "system_prompt": sys_prompt,
            "user_prompt_template": (
                "الكتاب: {book_title} | المؤلف: {author} | الموضع: {citation}\n"
                "النص:\n{text}\n\n"
                "أعد النتيجة بصيغة JSON المطابقة للمخطط."
            ),
            "json_schema": schema,
            "category_field": "",
        }

    base = PRESET_SPECS[preset]
    sys_prompt = str(base["system_prompt"])
    if extra_instr:
        sys_prompt = f"{sys_prompt}\nتعليمات إضافية: {extra_instr}"
    return {
        "preset": preset,
        "title": base["title"],
        "system_prompt": sys_prompt,
        "user_prompt_template": base["user_prompt_template"],
        "json_schema": base["json_schema"],
        "category_field": base["category_field"],
    }


# ---------------------------------------------------------------------------
# Corpus Ingestion (JSONL / Parquet / Markdown / Plain Text)
# ---------------------------------------------------------------------------

def _parse_yaml_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    m = _FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: Dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta, raw[m.end() :]


def _format_citation(rec: Dict[str, Any], book_title: str, fallback_id: str) -> str:
    if rec.get("citation"):
        return str(rec["citation"])
    vol = rec.get("vol") or rec.get("volume") or rec.get("juz") or rec.get("part")
    page = rec.get("page") or rec.get("page_num")
    if vol is not None and page is not None:
        return f"[{book_title}، ج {vol} / ص {page}]" if book_title else f"[ج {vol} / ص {page}]"
    if page is not None:
        return f"[{book_title}، ص {page}]" if book_title else f"[ص {page}]"
    return f"[{book_title}، {fallback_id}]" if book_title else f"[{fallback_id}]"


def _extract_century(rec: Dict[str, Any], filename: str) -> Optional[int]:
    for key in ("century_h", "author_century_h", "century"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    for key in ("death_ah", "date_ah", "year_h", "author_death_ah"):
        val = rec.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return (int(val) - 1) // 100 + 1
    m = re.match(r"^(\d{4})[A-Za-z_]", Path(filename).name)
    if m:
        year_ah = int(m.group(1))
        if 1 <= year_ah <= 1500:
            return (year_ah - 1) // 100 + 1
    return None


def _split_long_page_text(text: str, max_chars: int = 2400) -> List[str]:
    """Split overly long Arabic pages (>2400 chars) on paragraph/sentence boundaries."""
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    remaining = text
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        cut = -1
        floor = int(max_chars * 0.65)
        for sep in ("\n\n", "\n", "۔", ".", "؟", "!", "؛", "،", " "):
            pos = window.rfind(sep)
            if pos >= floor:
                cut = pos + len(sep)
                break
        if cut <= 0:
            cut = max_chars
        part = remaining[:cut].strip()
        if part:
            chunks.append(part)
        remaining = remaining[cut:].strip()
    if remaining:
        chunks.append(remaining)
    return chunks or [text[:max_chars]]


_NAHWU_GRAMMAR_SIGNAL_RE = re.compile(
    r"(?:الفاعل|المفعول|المبتد[أا]|الخبر|المضاف|الإعراب|الاعراب|النصب|الرفع|الجر|الجزم|البناء|"
    r"التنوين|الصرف|التصريف|الهمزة|الإعلال|الاعلال|الإدغام|الادغام|الإبدال|الابدال|الحذف|"
    r"التقدير|القياس|السماع|النحوي|النحاة|سيبويه|الأخفش|الاخفش|المبرد|الفراء|ابن\s+جني|"
    r"مرفوع|منصوب|مجرور|مجزوم|مبني|معرب|مضارع|ماض|مصدر|حرف\s+جر|جملة|شرط|استفهام|نفي|"
    r"تأنيث|تذكير|تثنية|جمع|التكسير|النعت|الحال|التمييز|البدل|العطف|التوكيد)"
)
_ILAL_CAUSALITY_MARKER_RE = re.compile(
    r"(?:ل[أا]ن|ف[إا]ن|علة|علت[هها]|سبب[هها]?|استثقال|تخفيف|تخفيفا|للخفة|للتخفيف|للتمييز|للفرق|"
    r"للدلالة|لبيان|لمناسبة|للاتساع|لمشاكلة|لئلا|لكي|ل[أا]جل|من\s+[أا]جل|بسبب|"
    r"قياسا?|بالقياس|حملا|حمل\s+علي|خوف\s+اللبس|لبس|كراهة|كراهية|طلبا|فرارا|دفعا|منعا|تجنبا|حذرا|"
    r"[أا]صل[هها]?|تشبيها|[إا]لحاقا|توالي\s+ال[أا]مثال|اجتماع\s+الساكنين|اجتماع\s+المثلين|"
    r"ثقل|خفة|[أا]ولي|[أا]رجح|[أا]حق|لذلك|ولذلك|فلذلك|لكون[هها]?|لكثرة\s+الاستعمال|\b[إا]ذ\b)"
)
_DANGLING_FRAGMENT_END_RE = re.compile(
    r"(?:[:\uFF1A]\s*$|[؛;]\s*ل[أا]ن[هها]?\s*$|\b(?:ل[أا]ن[هها]?|قوله|قال|انشدنا|أنشدنا|في\s+ذلك|إذ|اذ|حيث|وذلك)\s*[:\uFF1A؛،]?\s*$)"
)
_NON_ARABIC_LATIN_TOPIC_RE = re.compile(r"^[A-Za-z0-9_\-\s/]+$")
_HAS_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A]")


def has_grammatical_talil_signal(text: str) -> bool:
    """Return True if a page carries both Arabic grammatical terminology and causal/ta'lil markers."""
    norm = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", str(text or ""))
    norm = re.sub(r"[إأآٱ]", "ا", norm).replace("ى", "ي")
    if len(norm) < 40:
        return False
    return bool(_NAHWU_GRAMMAR_SIGNAL_RE.search(norm) and _ILAL_CAUSALITY_MARKER_RE.search(norm))


def load_corpus_pages(
    input_dir: Path,
    max_pages: int = DEFAULT_MAX_PAGES,
    *,
    task_preset: Optional[str] = None,
    skip_non_grammatical_pages: bool = True,
    stats_out: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Load pages via shared corpus_loader with apparatus stripping, optional ilal genre pre-filter, and stratified sampling."""
    limit = max(1, int(max_pages))
    records = load_corpus_records(input_dir, max_pages=None, min_chars=10)
    cleaned_records: List[Dict[str, Any]] = []
    apparatus_chars_removed = 0
    apparatus_blocks_removed = 0
    for rec in records:
        clean_txt, r_chars, r_blocks = strip_turats_editorial_apparatus(str(rec.get("text") or ""))
        apparatus_chars_removed += r_chars
        apparatus_blocks_removed += r_blocks
        if len(clean_txt.strip()) < 10:
            continue
        out_r = dict(rec)
        out_r["text"] = clean_txt
        cleaned_records.append(out_r)

    skipped_non_grammatical = 0
    if task_preset == "ilal_nahwiyyah" and skip_non_grammatical_pages and cleaned_records:
        gram_records = [r for r in cleaned_records if has_grammatical_talil_signal(str(r.get("text") or ""))]
        if gram_records:
            skipped_non_grammatical = len(cleaned_records) - len(gram_records)
            cleaned_records = gram_records

    if stats_out is not None:
        stats_out["apparatus_chars_removed"] = apparatus_chars_removed
        stats_out["apparatus_blocks_removed"] = apparatus_blocks_removed
        stats_out["skipped_non_grammatical_pages"] = skipped_non_grammatical

    records = stratified_sample_pages(cleaned_records, limit, group_key="book_id")
    pages: List[Dict[str, Any]] = []
    per_book_seq: Counter[str] = Counter()
    seen_base_pids: Counter[str] = Counter()

    for rec in records:
        book_id = str(rec.get("book_id") or "unknown").strip() or "unknown"
        per_book_seq[book_id] += 1
        vol_raw = rec.get("volume") if rec.get("volume") is not None else rec.get("juz")
        vol_num = int(vol_raw) if isinstance(vol_raw, (int, float)) and int(vol_raw) > 0 else 1
        page_raw = rec.get("page")
        page_num = int(page_raw) if isinstance(page_raw, (int, float)) and int(page_raw) > 0 else per_book_seq[book_id]

        raw_base_pid = f"{book_id}::v{vol_num}p{page_num}"
        seen_base_pids[raw_base_pid] += 1
        base_pid = (
            raw_base_pid
            if seen_base_pids[raw_base_pid] == 1
            else f"{raw_base_pid}#{seen_base_pids[raw_base_pid]}"
        )

        sub_texts = _split_long_page_text(str(rec.get("text") or ""), max_chars=2400)
        if len(sub_texts) == 1:
            out_rec = dict(rec)
            out_rec["page_id"] = base_pid
            pages.append(out_rec)
        else:
            for sub_idx, sub_txt in enumerate(sub_texts):
                suffix = chr(ord("a") + sub_idx) if sub_idx < 26 else f"p{sub_idx + 1}"
                sub_rec = dict(rec)
                sub_rec["page_id"] = f"{base_pid}#{suffix}"
                sub_rec["text"] = sub_txt
                pages.append(sub_rec)

    if len(pages) > limit:
        pages = stratified_sample_pages(pages, limit, group_key="book_id")
    return pages[:limit]


def _resolve_drive_checkpoint_folder_id(drive_io: Any) -> Optional[str]:
    """Resolve an internal Drive folder for temporary checkpoints (never root outputs/)."""
    folder_ids = getattr(drive_io, "drive_folder_ids", None) or {}
    if folder_ids.get("checkpoints"):
        return str(folder_ids["checkpoints"])
    job_out_id = folder_ids.get("job_output")
    if job_out_id and hasattr(drive_io, "ensure_subfolder"):
        try:
            sub_id = str(drive_io.ensure_subfolder(job_out_id, "_checkpoints"))
            folder_ids["checkpoints"] = sub_id
            return sub_id
        except Exception:
            pass
    return None


def _cleanup_drive_checkpoint(ctx: Any, ckpt_name: str) -> None:
    """Remove temporary Drive checkpoint JSONL once final outputs have been generated."""
    drive_io = getattr(ctx, "drive_io", None)
    if drive_io is None or not hasattr(drive_io, "list_files") or not hasattr(drive_io, "delete_file"):
        return
    folder_ids = getattr(drive_io, "drive_folder_ids", None) or {}
    checked: set[str] = set()
    for key in ("checkpoints", "job_output", "outputs"):
        parent_id = folder_ids.get(key)
        if not parent_id or parent_id in checked:
            continue
        checked.add(parent_id)
        try:
            for item in drive_io.list_files(parent_id, name_equals=ckpt_name, page_size=10):
                if item.get("id"):
                    drive_io.delete_file(str(item["id"]))
        except Exception:
            continue


def _hydrate_checkpoint_from_drive(
    ctx: Any,
    output_jsonl: Path,
    ckpt_name: str,
) -> bool:
    """Download existing checkpoint JSONL from Drive checkpoints folder when resuming."""
    if output_jsonl.exists() and output_jsonl.stat().st_size > 0:
        return True
    drive_io = getattr(ctx, "drive_io", None)
    if drive_io is None or not hasattr(drive_io, "list_files") or not hasattr(drive_io, "download_file"):
        return False
    folder_ids = getattr(drive_io, "drive_folder_ids", None) or {}
    candidate_ids: List[str] = []
    ckpt_fid = _resolve_drive_checkpoint_folder_id(drive_io)
    if ckpt_fid:
        candidate_ids.append(ckpt_fid)
    for key in ("checkpoints", "job_output", "outputs"):
        pid = folder_ids.get(key)
        if pid and pid not in candidate_ids:
            candidate_ids.append(str(pid))
    for parent_id in candidate_ids:
        try:
            matches = drive_io.list_files(parent_id, name_equals=ckpt_name, page_size=5)
            if matches:
                file_id = str(matches[0]["id"])
                drive_io.download_file(file_id, output_jsonl)
                return output_jsonl.exists() and output_jsonl.stat().st_size > 0
        except Exception:
            continue
    return False


# ---------------------------------------------------------------------------
# Subprocess Execution + 50-Page Incremental Drive Checkpoint
# ---------------------------------------------------------------------------

def _persist_incremental_checkpoint(
    ctx: Any,
    output_jsonl: Path,
    event: Dict[str, Any],
) -> None:
    """Persist 50-page worker progress via ctx.save_checkpoint and internal Drive folder."""
    ckpt_payload = {
        "recipe": RECIPE_META["name"],
        "completed_pages": int(event.get("completed_pages") or 0),
        "total_pages": int(event.get("total_pages") or 0),
        "valid_json_count": int(event.get("valid_json_count") or 0),
        "invalid_json_count": int(event.get("invalid_json_count") or 0),
        "model_id": str(event.get("model_id") or ""),
        "tier": str(event.get("tier") or ""),
        "output_jsonl": output_jsonl.name,
    }
    if hasattr(ctx, "save_checkpoint"):
        try:
            ctx.save_checkpoint(ckpt_payload)
        except Exception:
            pass

    drive_io = getattr(ctx, "drive_io", None)
    if drive_io is not None and output_jsonl.exists() and hasattr(drive_io, "upload_file_resumable"):
        parent_id = _resolve_drive_checkpoint_folder_id(drive_io)
        if parent_id:
            try:
                ckpt_name = f"{getattr(ctx, 'job_id', 'job')}_extractions_ckpt.jsonl"
                uploaded = drive_io.upload_file_resumable(
                    output_jsonl,
                    parent_id=parent_id,
                    name=ckpt_name,
                    mime_type="application/x-ndjson",
                )
                new_id = str((uploaded or {}).get("id") or "")
                if new_id and hasattr(drive_io, "list_files") and hasattr(drive_io, "delete_file"):
                    for old in drive_io.list_files(parent_id, name_equals=ckpt_name, page_size=10):
                        if str(old.get("id") or "") != new_id:
                            drive_io.delete_file(str(old["id"]))
            except Exception:
                pass


def run_vllm_worker_subprocess(
    ctx: Any,
    worker_cfg: Dict[str, Any],
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Ensure /tmp/venv_vllm via uv_env and execute runner/workers/vllm_batch_worker.py."""
    constraints_path = resolve_constraints_path("vllm.txt")
    venv_python = ensure_vllm_venv(
        constraints_path=constraints_path,
        drive_io=getattr(ctx, "drive_io", None) if getattr(ctx, "cache_hf_to_drive", True) else None,
    )
    worker_script = resolve_worker_script_path("vllm_batch_worker.py")

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_vllm_cfg.json",
        encoding="utf-8",
        delete=False,
    ) as tf:
        json.dump(worker_cfg, tf, ensure_ascii=False, indent=2)
        cfg_path = Path(tf.name)

    env = dict(os.environ)
    hf_token = str((getattr(ctx, "tokens", None) or {}).get("hf_token") or "")
    if hf_token:
        env["HF_TOKEN"] = hf_token
    if worker_cfg.get("hf_home"):
        env["HF_HOME"] = str(worker_cfg["hf_home"])

    last_summary: Dict[str, Any] = {}
    stderr_lines: List[str] = []
    proc: Optional[subprocess.Popen[str]] = None
    try:
        proc = subprocess.Popen(
            [str(venv_python), str(worker_script), str(cfg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            start_new_session=(os.name == "posix"),
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line.startswith("@@COLAB_HUB_EVENT "):
                try:
                    ev = json.loads(line[len("@@COLAB_HUB_EVENT ") :])
                except Exception:
                    continue
                if on_event:
                    on_event(ev)
                if ev.get("type") == "done":
                    last_summary = ev
            else:
                if line:
                    stderr_lines.append(line)
                    if len(stderr_lines) > 80:
                        stderr_lines.pop(0)
        rc = proc.wait()
        if rc != 0:
            tail = "\n".join(stderr_lines[-20:])
            raise RuntimeError(f"vllm_batch_worker gagal (exit {rc}): {tail}")
    finally:
        if proc is not None and os.name == "posix" and hasattr(os, "killpg"):
            try:
                pgid = os.getpgid(proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                try:
                    proc.wait(timeout=5)
                except Exception:
                    os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception:
                pass
        elif proc is not None and hasattr(proc, "poll") and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        try:
            cfg_path.unlink(missing_ok=True)
        except Exception:
            pass

    return last_summary


# ---------------------------------------------------------------------------
# Aggregation, Parquet Export & Reporting
# ---------------------------------------------------------------------------

def normalize_bahr_hint(raw_bahr: Any) -> Optional[str]:
    """Constrain bahr_hint to one of the 16 canonical Arabic meters or None."""
    if raw_bahr is None:
        return None
    cleaned = strip_tashkil(str(raw_bahr)).strip()
    if not cleaned:
        return None
    cleaned = re.sub(r"^(?:البحر|بحر|مجزوء|مشطور|منهوك)\s+", "", cleaned).strip()
    cleaned = re.sub(r"^(?:ال)?(?:طويل|مديد|بسيط|وافر|كامل|هزج|رجز|رمل|سريع|منسرح|خفيف|مضارع|مقتضب|مجتث|متقارب|متدارك)$", lambda m: m.group(0), cleaned)
    return _BAHR_LOOKUP.get(cleaned)


def normalize_poet_name(raw_name: Any) -> str:
    """Normalize poet_name to marfu' form and reject fictional Maqamat narrators."""
    text = str(raw_name or "").strip()
    if not text:
        return "مجهول"
    plain = re.sub(r"\s+", " ", strip_tashkil(text)).strip()
    if not plain or plain in ("غير معروف", "غير محدد", "لا يوجد", "none", "null"):
        return "مجهول"
    for rawi in _FICTIONAL_RAWIS:
        if strip_tashkil(rawi) in plain:
            return "مجهول"
    # Normalize oblique kunyah at beginning of name to marfu' (أبي/أبا -> أبو, ذي/ذا -> ذو)
    plain = re.sub(r"^(?:أبي|أبا|ابي|ابا)\s+", "أبو ", plain)
    plain = re.sub(r"^(?:ذي|ذا)\s+", "ذو ", plain)
    return plain


def validate_hemistich_balance(
    shatr_awal: Optional[str],
    shatr_thani: Optional[str],
) -> Tuple[bool, Optional[str]]:
    """Check whether shatr_awal and shatr_thani have plausible balanced hemistich lengths."""
    s1 = strip_tashkil(str(shatr_awal or "")).strip()
    s2 = strip_tashkil(str(shatr_thani or "")).strip()
    if not s1:
        return False, "shatr_awal_empty"
    if not s2:
        return True, None
    len1 = len(re.sub(r"\s+", "", s1))
    len2 = len(re.sub(r"\s+", "", s2))
    if len1 == 0 or len2 == 0:
        return False, "hemistich_empty"
    ratio = min(len1, len2) / max(len1, len2)
    if ratio < 0.45:
        return False, f"hemistich_length_imbalance(ratio={ratio:.2f})"
    return True, None


def sanitize_syawahid_item(item: Dict[str, Any]) -> Dict[str, Any]:
    """Post-process extracted syawahid_syiriyyah item to prevent hallucinations."""
    out = dict(item)
    out["bahr_hint"] = normalize_bahr_hint(out.get("bahr_hint"))
    out["poet_name"] = normalize_poet_name(out.get("poet_name"))

    for opt_field in ("shatr_thani", "witness_phrase", "grammatical_point"):
        val = out.get(opt_field)
        if isinstance(val, str):
            stripped = val.strip()
            if not stripped or strip_tashkil(stripped).lower() in ("لا يوجد", "غير محدد", "غير موجود", "none", "null", "n/a", "-"):
                out[opt_field] = None
            else:
                out[opt_field] = stripped

    balanced, warn = validate_hemistich_balance(out.get("shatr_awal"), out.get("shatr_thani"))
    out["hemistich_balanced"] = balanced
    if warn:
        out["hemistich_warning"] = warn
    return out


def _norm_ilal_compare_text(text: Any) -> str:
    s = strip_tashkil(str(text or "")).strip()
    s = s.strip("«»\"'()[].,؛:،")
    return re.sub(r"\s+", " ", s).strip()


DEFAULT_MIN_ILAL_CONFIDENCE = 0.70


def postprocess_ilal_items(
    items: Sequence[Dict[str, Any]],
    *,
    min_confidence: float = DEFAULT_MIN_ILAL_CONFIDENCE,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Deterministically deduplicate and quality-filter extracted 'Ilal Nahwiyyah items per page."""
    cleaned: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, str]] = set()
    counts = {
        "rejected_short_illah": 0,
        "rejected_identical_quote": 0,
        "rejected_missing_causality": 0,
        "rejected_low_confidence": 0,
        "rejected_dangling_fragment": 0,
        "rejected_invalid_topic": 0,
        "rejected_language_leak": 0,
        "deduped_items": 0,
    }

    for raw in items:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        if has_language_leak_in_parsed({"items": [item]}):
            counts["rejected_language_leak"] += 1
            continue

        raw_illah = str(item.get("illah_text") or "").strip()
        raw_quote = str(item.get("example_quote") or "").strip()
        raw_topic = str(item.get("rule_topic") or "").strip()
        norm_illah = _norm_ilal_compare_text(raw_illah)
        norm_quote = _norm_ilal_compare_text(raw_quote)

        if len(norm_illah) < 15:
            counts["rejected_short_illah"] += 1
            continue

        if norm_quote and norm_illah == norm_quote:
            counts["rejected_identical_quote"] += 1
            continue

        # Enforce Arabic rule_topic (reject bare English enum strings like 'qiyas', 'istihsan', 'other')
        if not raw_topic or _NON_ARABIC_LATIN_TOPIC_RE.match(raw_topic) or not _HAS_ARABIC_LETTER_RE.search(raw_topic):
            counts["rejected_invalid_topic"] += 1
            continue

        # Reject dangling/truncated fragments ending in ':' or unfinished causal conjunction ('؛ لأنه')
        if _DANGLING_FRAGMENT_END_RE.search(raw_illah) or _DANGLING_FRAGMENT_END_RE.search(raw_quote):
            counts["rejected_dangling_fragment"] += 1
            continue

        # Enforce explicit Arabic grammatical causality / ta'lil marker
        has_causality = bool(_ILAL_CAUSALITY_MARKER_RE.search(norm_illah))
        if not has_causality:
            counts["rejected_missing_causality"] += 1
            continue

        # Identical or near-identical quote-vs-illah check:
        # allow valid causal illah that contains a short quoted example AND adds >= 12 chars of causal explanation,
        # while rejecting exact copies or redundant substring overlaps (>= 85% token overlap without added causality).
        if norm_quote:
            if norm_illah == norm_quote:
                counts["rejected_identical_quote"] += 1
                continue
            illah_toks = set(norm_illah.split())
            quote_toks = set(norm_quote.split())
            overlap_ratio = len(illah_toks & quote_toks) / float(max(1, min(len(illah_toks), len(quote_toks))))
            is_sub = (norm_illah in norm_quote) or (norm_quote in norm_illah)
            if is_sub and overlap_ratio >= 0.85:
                extra_outside_quote = norm_illah.replace(norm_quote, " ").strip() if norm_quote in norm_illah else ""
                has_external_causality = (
                    len(extra_outside_quote) >= 12
                    and bool(_ILAL_CAUSALITY_MARKER_RE.search(extra_outside_quote))
                )
                if not has_external_causality:
                    counts["rejected_identical_quote"] += 1
                    continue

        raw_conf = item.get("confidence")
        try:
            conf_val = float(raw_conf) if raw_conf is not None and not isinstance(raw_conf, bool) else 0.5
        except (TypeError, ValueError):
            conf_val = 0.5
        conf_val = round(max(0.0, min(1.0, conf_val)), 4)
        if conf_val < float(min_confidence):
            counts["rejected_low_confidence"] += 1
            continue
        item["confidence"] = conf_val

        dedup_key = (norm_illah, norm_quote)
        if dedup_key in seen_keys:
            counts["deduped_items"] += 1
            continue
        seen_keys.add(dedup_key)

        cleaned.append(item)

    return cleaned, counts


def _truncate_word_boundary(text: str, max_chars: int = 160) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rfind(" ")
    if cut < int(max_chars * 0.5):
        cut = max_chars
    return clean[:cut].rstrip(" ،؛:,.") + "…"


def format_extraction_summary_line(row: Dict[str, Any], preset: str) -> str:
    """Format a structured, human-readable Markdown bullet instead of raw truncated JSON."""
    cit = row.get("citation") or row.get("page_id") or ""
    if preset == "syawahid_syiriyyah":
        s1 = str(row.get("shatr_awal") or "").strip()
        s2 = str(row.get("shatr_thani") or "").strip()
        verse = f"{s1}  //  {s2}" if s2 else s1
        poet = str(row.get("poet_name") or "مجهول").strip()
        bahr = str(row.get("bahr_hint") or "غير محدد").strip()
        parts = [f"- {cit} | {verse}", f"الشاعر: {poet}", f"البحر: {bahr}"]
        witness = row.get("witness_phrase")
        if witness:
            parts.append(f"الشاهد: {_truncate_word_boundary(str(witness), 60)}")
        return " | ".join(parts)
    if preset == "ilal_nahwiyyah":
        cat = str(row.get("illah_type") or row.get("category") or "other")
        topic = _truncate_word_boundary(str(row.get("rule_topic") or ""), 60)
        illah = _truncate_word_boundary(str(row.get("illah_text") or ""), 120)
        return f"- {cit} [{cat}] **{topic}**: {illah}"
    if preset == "speech_acts":
        macro = str(row.get("macro_type") or row.get("category") or "")
        sub = str(row.get("subtype") or "")
        utt = _truncate_word_boundary(str(row.get("utterance") or ""), 90)
        force = _truncate_word_boundary(str(row.get("pragmatic_force") or ""), 70)
        label = f"{macro}/{sub}" if sub else macro
        return f"- {cit} [{label}] {utt} ({force})"

    cat = str(row.get("category") or preset)
    try:
        payload = json.loads(str(row.get("payload_json") or "{}"))
        if isinstance(payload, dict):
            kv = [
                f"{k}={_truncate_word_boundary(str(v), 50)}"
                for k, v in list(payload.items())[:4]
                if v not in (None, "")
            ]
            if kv:
                return f"- {cit} [{cat}]: " + "; ".join(kv)
    except Exception:
        pass
    return f"- {cit} [{cat}]: {_truncate_word_boundary(str(row.get('payload_json') or ''), 140)}"


def aggregate_extractions(
    output_jsonl: Path,
    task_spec: Dict[str, Any],
    profile: Dict[str, Any],
    *,
    worker_summary: Optional[Dict[str, Any]] = None,
    corpus_filter_stats: Optional[Dict[str, int]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Read extractions.jsonl, flatten extracted items for Parquet, and compute miner_stats."""
    rows: List[Dict[str, Any]] = []
    total_pages = 0
    valid_pages = 0
    invalid_pages = 0
    pages_with_hits = 0
    raw_items_count = 0
    category_counts: Counter[str] = Counter()
    book_counts: Counter[str] = Counter()
    postprocess_stats: Counter[str] = Counter()
    category_field = str(task_spec.get("category_field") or "")

    if output_jsonl.exists():
        with output_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except Exception:
                    continue
                total_pages += 1
                book_title = str(rec.get("book_title") or "")
                parsed = rec.get("parsed")
                err = rec.get("schema_error")
                if err is None and isinstance(parsed, dict):
                    valid_pages += 1
                else:
                    invalid_pages += 1
                    continue

                items = parsed.get("items") if isinstance(parsed, dict) and isinstance(parsed.get("items"), list) else None
                if items is not None:
                    raw_items_count += len(items)
                    if task_spec.get("preset") == "ilal_nahwiyyah":
                        items, pp_counts = postprocess_ilal_items(items)
                        for k, v in pp_counts.items():
                            postprocess_stats[k] += v
                    if len(items) > 0:
                        pages_with_hits += 1
                    for idx, item in enumerate(items, start=1):
                        if not isinstance(item, dict):
                            continue
                        if task_spec.get("preset") == "syawahid_syiriyyah":
                            item = sanitize_syawahid_item(item)
                        cat_val = str(item.get(category_field) or "") if category_field else ""
                        if cat_val:
                            category_counts[cat_val] += 1
                        book_counts[book_title or "unknown"] += 1
                        flat: Dict[str, Any] = {
                            "page_id": str(rec.get("page_id") or ""),
                            "item_index": idx,
                            "book_title": book_title,
                            "author": str(rec.get("author") or ""),
                            "century_h": rec.get("century_h"),
                            "chapter": str(rec.get("chapter") or ""),
                            "citation": str(rec.get("citation") or ""),
                            "category": cat_val,
                            "payload_json": json.dumps(item, ensure_ascii=False),
                        }
                        for k, v in item.items():
                            if k not in flat and (v is None or isinstance(v, (str, int, float, bool))):
                                flat[k] = v
                        rows.append(flat)
                elif isinstance(parsed, dict):
                    # custom_schema without top-level 'items' list -> one row per page
                    raw_items_count += 1
                    pages_with_hits += 1
                    book_counts[book_title or "unknown"] += 1
                    rows.append(
                        {
                            "page_id": str(rec.get("page_id") or ""),
                            "item_index": 1,
                            "book_title": book_title,
                            "author": str(rec.get("author") or ""),
                            "century_h": rec.get("century_h"),
                            "chapter": str(rec.get("chapter") or ""),
                            "citation": str(rec.get("citation") or ""),
                            "category": "custom",
                            "payload_json": json.dumps(parsed, ensure_ascii=False),
                        }
                    )

    ws = worker_summary or {}
    stats: Dict[str, Any] = {
        "task_preset": task_spec["preset"],
        "task_title": task_spec["title"],
        "model_id": profile.get("model_id", ""),
        "gpu_tier": profile.get("tier", ""),
        "vram_gb": profile.get("vram_gb", 0.0),
        "total_pages_processed": total_pages,
        "valid_json_pages": valid_pages,
        "invalid_json_pages": invalid_pages,
        "json_validity_rate": round(valid_pages / max(1, total_pages), 4),
        "pages_with_extractions": pages_with_hits,
        "raw_items_count": raw_items_count,
        "kept_items_count": len(rows),
        "total_items_extracted": len(rows),
        "elapsed_sec": ws.get("elapsed_sec"),
        "pages_per_min": ws.get("pages_per_min"),
        "total_tokens": ws.get("total_tokens"),
        "tok_per_sec": ws.get("tok_per_sec"),
        "corpus_filter_stats": dict(corpus_filter_stats or {}),
        "category_distribution": dict(category_counts.most_common(20)),
        "items_by_book": dict(book_counts.most_common(20)),
        "postprocess_stats": dict(postprocess_stats),
    }
    return rows, stats


def write_extractions_parquet(rows: List[Dict[str, Any]], out_path: Path) -> bool:
    """Write flattened extraction records to Parquet (polars -> pyarrow -> PAR1 placeholder)."""
    safe_rows = rows or [
        {
            "page_id": "",
            "item_index": 0,
            "book_title": "",
            "author": "",
            "century_h": 0,
            "chapter": "",
            "citation": "",
            "category": "",
            "payload_json": "{}",
        }
    ]
    all_keys: List[str] = []
    seen: set[str] = set()
    for r in safe_rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

    norm_rows: List[Dict[str, Any]] = []
    for r in safe_rows:
        item: Dict[str, Any] = {}
        for k in all_keys:
            val = r.get(k)
            if isinstance(val, (dict, list)):
                val = json.dumps(val, ensure_ascii=False)
            item[k] = val
        norm_rows.append(item)

    try:
        import polars as pl  # type: ignore[import-not-found]

        pl.DataFrame(norm_rows).write_parquet(out_path)
        return True
    except Exception:
        pass

    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        cols = {k: [r.get(k) for r in norm_rows] for k in all_keys}
        pq.write_table(pa.Table.from_pydict(cols), out_path)
        return True
    except Exception:
        out_path.write_bytes(b"PAR1\x00\x00\x00\x00PAR1")
        return False


def run(ctx: Any) -> None:
    task_preset = str(ctx.params.get("task_preset") or DEFAULT_TASK_PRESET).strip().lower()
    requested_model_id = ctx.params.get("model_id")
    custom_json_schema = ctx.params.get("custom_json_schema")
    custom_instruction = ctx.params.get("custom_instruction")
    max_pages = int(ctx.params.get("max_pages") or DEFAULT_MAX_PAGES)

    task_spec = resolve_task_spec(
        task_preset=task_preset,
        custom_json_schema=custom_json_schema,
        custom_instruction=custom_instruction,
    )

    ctx.report_progress(5, f"Memuat korpus untuk Meja K ({task_spec['title']})...")
    corpus_filter_stats: Dict[str, int] = {}
    skip_non_grammatical = bool(ctx.params.get("skip_non_grammatical_pages", True))
    pages = load_corpus_pages(
        ctx.input_dir,
        max_pages=max_pages,
        task_preset=task_preset,
        skip_non_grammatical_pages=skip_non_grammatical,
        stats_out=corpus_filter_stats,
    )
    if not pages:
        raise ValueError(
            "Tidak ditemukan halaman/teks Arab yang valid di input_dir "
            f"(ekstensi didukung: {', '.join(CORPUS_EXTS)})."
        )

    vram_gb = detect_gpu_vram_gb()
    profile = select_vllm_model_profile(
        vram_gb=vram_gb,
        requested_model_id=str(requested_model_id).strip() if requested_model_id else None,
    )
    ctx.report_progress(
        12,
        f"Profil vLLM: {profile['model_id']} (tier={profile['tier']}, VRAM={profile['vram_gb']} GiB, {len(pages)} halaman).",
    )

    output_jsonl = ctx.output_dir / "extractions.jsonl"
    _hydrate_checkpoint_from_drive(
        ctx,
        output_jsonl,
        f"{getattr(ctx, 'job_id', 'job')}_extractions_ckpt.jsonl",
    )
    pages_path = ctx.output_dir / "_miner_pages_input.json"
    pages_path.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")

    worker_cfg: Dict[str, Any] = {
        "pages_path": str(pages_path),
        "output_jsonl": str(output_jsonl),
        "checkpoint_state_path": str(ctx.output_dir / "vllm_checkpoint.json"),
        "model_id": profile["model_id"],
        "json_schema": task_spec["json_schema"],
        "system_prompt": task_spec["system_prompt"],
        "user_prompt_template": task_spec["user_prompt_template"],
        "checkpoint_every": CHECKPOINT_EVERY_PAGES,
        "temperature": 0.0,
        "max_tokens": 1024,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.4,
        "enable_thinking": False,
        "reject_language_leak": True,
        "hf_home": str(ctx.cache_dir / "hf_vllm"),
    }

    def _on_worker_event(ev: Dict[str, Any]) -> None:
        etype = ev.get("type")
        if etype == "loading_model":
            ctx.report_progress(20, f"Memuat model vLLM {ev.get('model_id')} di /tmp/venv_vllm...")
        elif etype == "checkpoint":
            done_n = int(ev.get("completed_pages") or 0)
            tot_n = max(1, int(ev.get("total_pages") or len(pages)))
            pct = 25 + int((done_n / tot_n) * 60)
            ctx.report_progress(
                min(85, pct),
                f"Checkpoint vLLM: {done_n}/{tot_n} halaman selesai (valid JSON: {ev.get('valid_json_count', 0)}).",
            )
            _persist_incremental_checkpoint(ctx, output_jsonl, ev)

    worker_summary = run_vllm_worker_subprocess(ctx, worker_cfg, on_event=_on_worker_event)
    try:
        pages_path.unlink(missing_ok=True)
    except Exception:
        pass

    if isinstance(worker_summary.get("profile"), dict):
        profile = worker_summary["profile"]

    ctx.report_progress(88, "Mengagregasi hasil ekstraksi ke Parquet, JSON, PDF, dan ringkasan...")
    rows, stats = aggregate_extractions(
        output_jsonl,
        task_spec=task_spec,
        profile=profile,
        worker_summary=worker_summary,
        corpus_filter_stats=corpus_filter_stats,
    )

    write_extractions_parquet(rows, ctx.output_dir / "extractions.parquet")
    filtered_jsonl = ctx.output_dir / "extractions_filtered.jsonl"
    filtered_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    (ctx.output_dir / "miner_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sample_lines: List[str] = [
        format_extraction_summary_line(r, task_spec["preset"])
        for r in rows[:12]
    ]

    cat_lines = [
        f"- {k}: {v}" for k, v in list(stats["category_distribution"].items())[:12]
    ] or ["- (Belum ada kategori terekstrak)"]

    sections = [
        (
            "Ringkasan Eksekusi vLLM",
            "\n".join(
                [
                    f"Preset Tugas: {stats['task_preset']} — {stats['task_title']}",
                    f"Model vLLM: {stats['model_id']} (tier={stats['gpu_tier']}, VRAM={stats['vram_gb']} GiB)",
                    f"Total Halaman Diproses: {stats['total_pages_processed']} (Valid JSON: {stats['valid_json_pages']} / {stats['json_validity_rate']*100:.1f}%)",
                    f"Total Entri Terekstrak: {stats['kept_items_count']} tersaring dari {stats['raw_items_count']} mentah ({stats['pages_with_extractions']} halaman)",
                ]
            ),
        ),
        ("Distribusi Kategori Teratas", "\n".join(cat_lines)),
        ("Sampel Ekstraksi Terstruktur", "\n".join(sample_lines or ["- Tidak ada ekstraksi."])),
    ]

    render_report_pdf(
        output_dir=ctx.output_dir,
        title=f"Meja K — {task_spec['title']}",
        sections=sections,
        rtl=True,
        cache_dir=ctx.cache_dir,
    )

    write_summary_markdown(
        output_dir=ctx.output_dir,
        title=f"Meja K — {task_spec['title']}",
        metadata={
            "task_preset": stats["task_preset"],
            "model_id": stats["model_id"],
            "gpu_tier": stats["gpu_tier"],
            "vram_gb": stats["vram_gb"],
            "total_pages_processed": stats["total_pages_processed"],
            "valid_json_pages": stats["valid_json_pages"],
            "json_validity_rate": stats["json_validity_rate"],
            "total_items_extracted": stats["total_items_extracted"],
        },
        highlights=cat_lines + (sample_lines[:8] or ["- Tidak ada entri."]),
        notes=[
            "extractions.jsonl — hasil JSON terstruktur per halaman",
            "extractions.parquet — tabel ekstraksi terstruktur",
            "miner_stats.json — statistik agregat dan validitas skema",
            "report.pdf — laporan ringkas",
        ],
    )
    _cleanup_drive_checkpoint(ctx, f"{getattr(ctx, 'job_id', 'job')}_extractions_ckpt.jsonl")
    ctx.report_progress(100, f"Meja K selesai: {stats['total_items_extracted']} entri diekstrak.")
