"""Wave 2 Recipe (Zone 2): Multi-GB CSV/Parquet/Excel analytics via DuckDB, Polars & Matplotlib."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from reporting import write_summary_markdown
from uv_env import ensure_recipe_venv, run_worker_subprocess

RECIPE_META = {
    "name": "data_crunch",
    "zone": "docs",
    "wave": 2,
    "default_gpu_profile": "cpu_highram",
}

TABULAR_EXTS = (".csv", ".tsv", ".parquet", ".jsonl", ".json", ".xlsx")


def sanitize_table_name(raw_name: str) -> str:
    """Convert arbitrary (including Arabic/UTF-8) filenames into valid SQL identifiers."""
    stem = Path(raw_name).stem if "." in raw_name else raw_name
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", stem).strip("_").lower()
    if not cleaned:
        digest = hashlib.sha1(raw_name.encode("utf-8", errors="ignore")).hexdigest()[:8]
        return f"tbl_{digest}"
    if cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return cleaned[:48]


def discover_tabular_files(input_dir: Path) -> List[Path]:
    return sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in TABULAR_EXTS
    )


def assign_table_names(files: List[Path]) -> List[str]:
    """Assign collision-free SQL table names while reserving 'data' for the primary alias."""
    used: set[str] = set()
    names: List[str] = []
    for idx, f in enumerate(files):
        base = sanitize_table_name(f.name)
        if idx > 0 and base == "data":
            base = "data_file"
        candidate = base
        suffix = 1
        while candidate in used or (idx > 0 and candidate == "data"):
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        if idx == 0:
            used.add("data")
        names.append(candidate)
    return names


_WORKER_SCRIPT = r'''
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["runner_dir"])

import duckdb
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import reporting

output_dir = Path(cfg["output_dir"])
output_dir.mkdir(parents=True, exist_ok=True)

con = duckdb.connect(database=":memory:")
tables_registered = []

for idx, entry in enumerate(cfg["tables"]):
    tname = entry["name"]
    fpath = Path(entry["path"])
    ext = fpath.suffix.lower()
    quoted = str(fpath).replace("'", "''")
    if ext in (".csv", ".tsv"):
        con.execute(f'CREATE VIEW "{tname}" AS SELECT * FROM read_csv_auto(\'{quoted}\')')
    elif ext == ".parquet":
        con.execute(f'CREATE VIEW "{tname}" AS SELECT * FROM read_parquet(\'{quoted}\')')
    elif ext in (".json", ".jsonl"):
        con.execute(f'CREATE VIEW "{tname}" AS SELECT * FROM read_json_auto(\'{quoted}\')')
    elif ext == ".xlsx":
        df_xl = pl.read_excel(fpath, engine="openpyxl")
        con.register(tname, df_xl.to_arrow())
    tables_registered.append(tname)
    if idx == 0 and tname != "data":
        con.execute(f'CREATE VIEW "data" AS SELECT * FROM "{tname}"')
        tables_registered.insert(0, "data")

sql_query = (cfg.get("sql_query") or "").strip()
target_sql = sql_query if sql_query else "SELECT * FROM data"
rel = con.sql(target_sql)

parquet_out = output_dir / "output.parquet"
rel.write_parquet(str(parquet_out), compression="zstd")

df = pl.read_parquet(parquet_out)
row_count, col_count = df.shape

if cfg.get("export_csv") and row_count <= 500_000:
    df.write_csv(output_dir / "output.csv")

null_rates = {
    col: round((df[col].null_count() / max(1, row_count)) * 100.0, 2)
    for col in df.columns
}
numeric_cols = [c for c, dt in zip(df.columns, df.dtypes) if dt.is_numeric()]
cat_cols = [c for c, dt in zip(df.columns, df.dtypes) if dt == pl.String or dt == pl.Categorical]

numeric_stats = {}
for c in numeric_cols[:8]:
    s = df[c].drop_nulls()
    if len(s) > 0:
        numeric_stats[c] = {
            "min": float(s.min()),
            "median": float(s.median()),
            "mean": round(float(s.mean()), 4),
            "max": float(s.max()),
        }

top_categories = {}
for c in cat_cols[:4]:
    vc = df[c].drop_nulls().value_counts(name="_freq").sort("_freq", descending=True).head(8)
    top_categories[c] = [(str(r[0]), int(r[1])) for r in vc.iter_rows()]

chart_path = None
if cfg.get("charts", True) and row_count > 0:
    chart_x = cfg.get("chart_x")
    chart_y = cfg.get("chart_y")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax1, ax2 = axes[0], axes[1]

    if chart_x and chart_y and chart_x in df.columns and chart_y in df.columns:
        cols_sel = [chart_x] if chart_x == chart_y else [chart_x, chart_y]
        sample = df.select(cols_sel).drop_nulls().head(1000)
        xs = [reporting.format_arabic_label(str(v)) for v in sample[chart_x].to_list()]
        ys = sample[chart_y].to_list()
        if len(xs) <= 25:
            ax1.bar(xs, ys, color="#2563eb")
            ax1.tick_params(axis="x", rotation=35)
        else:
            ax1.plot(ys, color="#2563eb")
        ax1.set_title(reporting.format_arabic_label(f"{chart_y} by {chart_x}"))
    elif numeric_cols:
        col0 = numeric_cols[0]
        vals = df[col0].drop_nulls().head(50_000).to_list()
        ax1.hist(vals, bins=min(30, max(5, len(set(vals)))), color="#2563eb", alpha=0.85)
        ax1.set_title(reporting.format_arabic_label(f"Distribution: {col0}"))
    else:
        ax1.text(0.5, 0.5, "No numeric columns", ha="center", va="center")
        ax1.axis("off")

    if cat_cols and top_categories.get(cat_cols[0]):
        c0 = cat_cols[0]
        labels = [reporting.format_arabic_label(k[:28]) for k, _ in top_categories[c0]][::-1]
        counts = [v for _, v in top_categories[c0]][::-1]
        ax2.barh(labels, counts, color="#0d9488")
        ax2.set_title(reporting.format_arabic_label(f"Top Values: {c0}"))
    elif len(numeric_cols) >= 2:
        c0, c1 = numeric_cols[0], numeric_cols[1]
        sub = df.select([c0, c1]).drop_nulls().head(3000)
        ax2.scatter(sub[c0].to_list(), sub[c1].to_list(), s=12, alpha=0.6, color="#0d9488")
        ax2.set_title(reporting.format_arabic_label(f"{c0} vs {c1}"))
    else:
        ax2.bar([reporting.format_arabic_label(c[:18]) for c in df.columns[:10]], [null_rates[c] for c in df.columns[:10]], color="#f59e0b")
        ax2.set_title("Null Rate (%)")
        ax2.tick_params(axis="x", rotation=35)

    fig.tight_layout()
    chart_path = reporting.save_preview_chart(fig, output_dir, filename="preview_chart.png")

highlights = [
    f"Result shape: {row_count:,} rows x {col_count} columns.",
    f"Registered DuckDB views: {', '.join(tables_registered)}.",
]
if numeric_stats:
    first_num = next(iter(numeric_stats))
    st = numeric_stats[first_num]
    highlights.append(
        f"Primary numeric `{first_num}`: min={st['min']}, median={st['median']}, mean={st['mean']}, max={st['max']}."
    )
if top_categories:
    first_cat = next(iter(top_categories))
    top_item = top_categories[first_cat][0]
    highlights.append(f"Top `{first_cat}` value: `{top_item[0]}` ({top_item[1]:,} rows).")
if cfg.get("export_csv") and row_count > 500_000:
    highlights.append("Skipped output.csv because row count exceeded 500,000-row safety cap (use output.parquet).")

sections = [
    ("Query & Dimensions", f"SQL: {target_sql}\nRows: {row_count:,}\nColumns: {col_count}\nViews: {', '.join(tables_registered)}"),
    ("Schema & Null Rates", "\n".join(f"- {c}: null {null_rates[c]}%" for c in df.columns[:30])),
]
if numeric_stats:
    sections.append(
        (
            "Numeric Summary",
            "\n".join(
                f"- {c}: min={v['min']}, median={v['median']}, mean={v['mean']}, max={v['max']}"
                for c, v in numeric_stats.items()
            ),
        )
    )

reporting.render_report_pdf(
    output_dir,
    title="Colab-Hub Data Crunch Report",
    sections=sections,
    image_paths=[chart_path] if chart_path else [],
    rtl=False,
)

profile = {
    "row_count": row_count,
    "column_count": col_count,
    "columns": df.columns,
    "tables_registered": tables_registered,
    "null_rates_pct": null_rates,
    "numeric_stats": numeric_stats,
    "top_categories": top_categories,
    "highlights": highlights,
}
(output_dir / "profile.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
'''


def run(ctx: Any) -> None:
    files = discover_tabular_files(ctx.input_dir)
    if not files:
        raise FileNotFoundError(
            "Tidak ada file tabular (.csv/.tsv/.parquet/.jsonl/.json/.xlsx) ditemukan pada drive_input."
        )

    sql_query = str(ctx.params.get("sql_query") or "").strip()
    charts = bool(ctx.params.get("charts", True))
    chart_x = ctx.params.get("chart_x")
    chart_y = ctx.params.get("chart_y")
    export_csv = bool(ctx.params.get("export_csv", False))

    ctx.report_progress(15, f"Menyiapkan environment uv DuckDB/Polars untuk {len(files)} dataset...")
    constraints = Path("/tmp/colab_hub/recipes/constraints/data_crunch.txt")
    py_bin = ensure_recipe_venv(
        "data_crunch",
        packages=[
            "duckdb",
            "polars",
            "pyarrow",
            "matplotlib",
            "openpyxl",
            "arabic-reshaper",
            "python-bidi",
        ],
        constraints_path=constraints if constraints.exists() else None,
        system_site_packages=True,
    )

    table_names = assign_table_names(files)
    tables: List[Dict[str, str]] = [
        {"name": tname, "path": str(f)} for tname, f in zip(table_names, files)
    ]

    worker_cfg = {
        "runner_dir": str(Path(__file__).resolve().parents[1] / "runner"),
        "output_dir": str(ctx.output_dir),
        "tables": tables,
        "sql_query": sql_query,
        "charts": charts,
        "chart_x": chart_x,
        "chart_y": chart_y,
        "export_csv": export_csv,
    }

    ctx.report_progress(45, "Menjalankan analisis DuckDB/Polars dan visualisasi...")
    with tempfile.TemporaryDirectory() as td:
        worker_py = Path(td) / "worker.py"
        cfg_json = Path(td) / "worker_cfg.json"
        worker_py.write_text(_WORKER_SCRIPT, encoding="utf-8")
        cfg_json.write_text(json.dumps(worker_cfg, ensure_ascii=False), encoding="utf-8")
        run_worker_subprocess(
            [str(py_bin), str(worker_py), str(cfg_json)],
            label="data_crunch worker",
            stderr_tail_lines=40,
        )

    profile_path = ctx.output_dir / "profile.json"
    profile: Dict[str, Any] = {}
    if profile_path.exists():
        profile = json.loads(profile_path.read_text(encoding="utf-8"))

    write_summary_markdown(
        ctx.output_dir,
        title="Data Crunch Analytics Summary",
        metadata={
            "input_files": len(files),
            "tables_registered": ", ".join(profile.get("tables_registered") or [t["name"] for t in tables]),
            "sql_query": sql_query or "(auto-profile: SELECT * FROM data)",
            "row_count": profile.get("row_count", "unknown"),
            "column_count": profile.get("column_count", "unknown"),
            "charts": charts,
            "export_csv": export_csv,
        },
        highlights=list(profile.get("highlights") or ["Analisis selesai."]),
    )
    ctx.report_progress(92, "Data Crunch selesai.")
