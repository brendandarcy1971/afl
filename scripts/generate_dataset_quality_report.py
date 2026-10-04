#!/usr/bin/env python3
"""Generate a dataset quality summary for raw and processed AFL data."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import Settings

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "v1"
REPORTS_DIR = PROJECT_ROOT / "reports"
SETTINGS = Settings()


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path, low_memory=False)


def _read_parquet_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_parquet(path)


def _resolve_report_dir(output_dir: str | Path | None = None) -> Path:
    directory = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "reports" / "dataset_quality"
    if not directory.is_absolute():
        directory = PROJECT_ROOT / directory
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _write_report_artifact(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def load_raw_players_df() -> pd.DataFrame:
    players_dir = RAW_DATA_DIR / "players"
    files = sorted(players_dir.glob("*.csv")) if players_dir.exists() else []
    frames = [_read_csv_if_exists(path) for path in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_raw_matches_df() -> pd.DataFrame:
    matches_dir = RAW_DATA_DIR / "matches"
    files = sorted(matches_dir.glob("*.csv")) if matches_dir.exists() else []
    frames = [_read_csv_if_exists(path) for path in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def df_summary(df: pd.DataFrame | None, name: str) -> dict[str, Any]:
    if df is None:
        return {
            "dataset": name,
            "exists": False,
            "rows": 0,
            "columns": 0,
            "null_columns": 0,
            "completeness": 0.0,
        }

    rows = len(df)
    columns = list(df.columns)
    null_by_col = df.isna().sum()
    null_columns = int((null_by_col > 0).sum())
    total_cells = rows * len(columns) if rows and columns else 0
    non_null_cells = int(df.notna().sum().sum())
    completeness = (non_null_cells / total_cells * 100.0) if total_cells else 0.0

    return {
        "dataset": name,
        "exists": True,
        "rows": rows,
        "columns": len(columns),
        "null_columns": null_columns,
        "completeness": round(completeness, 2),
    }


def summarize_raw_player_files() -> dict[str, Any]:
    players_dir = RAW_DATA_DIR / "players"
    files = sorted(players_dir.glob("*.csv")) if players_dir.exists() else []
    if not files:
        return {"dataset": "raw_player_csvs", "exists": False, "rows": 0, "columns": 0, "null_columns": 0, "completeness": 0.0, "files": 0}

    aggregated_rows = 0
    aggregated_columns: set[str] = set()
    aggregated_total_cells = 0
    aggregated_non_null_cells = 0
    aggregated_null_columns = 0

    for file_path in files:
        df = _read_csv_if_exists(file_path)
        if df is None:
            continue
        aggregated_rows += len(df)
        aggregated_columns.update(df.columns)
        aggregated_total_cells += len(df) * len(df.columns)
        aggregated_non_null_cells += int(df.notna().sum().sum())
        aggregated_null_columns += int((df.isna().sum() > 0).sum())

    completeness = (aggregated_non_null_cells / aggregated_total_cells * 100.0) if aggregated_total_cells else 0.0
    return {
        "dataset": "raw_player_csvs",
        "exists": True,
        "rows": aggregated_rows,
        "columns": len(aggregated_columns),
        "null_columns": aggregated_null_columns,
        "completeness": round(completeness, 2),
        "files": len(files),
    }


def summarize_raw_match_files() -> dict[str, Any]:
    matches_dir = RAW_DATA_DIR / "matches"
    files = sorted(matches_dir.glob("*.csv")) if matches_dir.exists() else []
    if not files:
        return {"dataset": "raw_match_csvs", "exists": False, "rows": 0, "columns": 0, "null_columns": 0, "completeness": 0.0, "files": 0}

    aggregated_rows = 0
    aggregated_columns: set[str] = set()
    aggregated_total_cells = 0
    aggregated_non_null_cells = 0
    aggregated_null_columns = 0

    for file_path in files:
        df = _read_csv_if_exists(file_path)
        if df is None:
            continue
        aggregated_rows += len(df)
        aggregated_columns.update(df.columns)
        aggregated_total_cells += len(df) * len(df.columns)
        aggregated_non_null_cells += int(df.notna().sum().sum())
        aggregated_null_columns += int((df.isna().sum() > 0).sum())

    completeness = (aggregated_non_null_cells / aggregated_total_cells * 100.0) if aggregated_total_cells else 0.0
    return {
        "dataset": "raw_match_csvs",
        "exists": True,
        "rows": aggregated_rows,
        "columns": len(aggregated_columns),
        "null_columns": aggregated_null_columns,
        "completeness": round(completeness, 2),
        "files": len(files),
    }


def _count_zero(series: pd.Series) -> int:
    non_null = series.dropna()
    if non_null.empty:
        return 0
    if pd.api.types.is_numeric_dtype(non_null):
        return int((non_null == 0).sum())
    as_str = non_null.astype(str).str.strip()
    return int(as_str.isin(["0", "0.0", "0.00"]).sum())


def _count_non_compliant(series: pd.Series) -> int:
    non_null = series.dropna()
    if non_null.empty:
        return 0

    # Already typed numeric/datetime columns have been parsed and are compliant by type.
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
        return 0

    values = non_null.astype(str).str.strip()
    if values.empty:
        return 0

    numeric_test = pd.to_numeric(values.str.replace('%', '', regex=False), errors="coerce")
    numeric_like_ratio = float(numeric_test.notna().mean()) if len(values) else 0.0

    # If a column is mostly numeric-like, treat non-numeric cells as non-compliant.
    if numeric_like_ratio >= 0.60:
        return int((~numeric_test.notna()).sum())

    return 0


def build_column_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        non_null_count = int(series.notna().sum())
        zero_count = _count_zero(series)
        non_compliant_count = _count_non_compliant(series)
        summary_rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null": non_null_count,
                "non_compliant": non_compliant_count,
                "null": null_count,
                "zero": zero_count,
                "rows": int(len(series)),
            }
        )
    return summary_rows


def chunk_rows(rows: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    return [rows[i:i + chunk_size] for i in range(0, len(rows), chunk_size)]


def format_count_with_percentage(value: int, total_rows: int) -> str:
    if total_rows <= 0:
        return f"{value} (0.0% of rows)"
    pct = (value / total_rows) * 100.0
    return f"{value} ({pct:.1f}% of rows)"


def render_summary_table(lines: list[str], rows: list[dict[str, Any]], total_rows: int, column_count: int) -> None:
    lines.append(f"Rows x Columns: {total_rows} x {column_count} (for {total_rows} rows)")
    lines.append("| Column | Dtype | Non-null | Non-compliant | Null | Zero |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['column']} | {row['dtype']} | {format_count_with_percentage(row['non_null'], total_rows)} | "
            f"{format_count_with_percentage(row['non_compliant'], total_rows)} | "
            f"{format_count_with_percentage(row['null'], total_rows)} | "
            f"{format_count_with_percentage(row['zero'], total_rows)} |"
        )


def render_anomaly_comment(lines: list[str], rows: list[dict[str, Any]]) -> None:
    lines.append(build_anomaly_comment(rows))


def build_anomaly_comment(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return "Anomalies: no columns in this table chunk."

    high_null = []
    non_compliant = []
    all_zero = []
    all_null = []
    for row in rows:
        total_rows = row["rows"]
        null_rate = (row["null"] / total_rows) if total_rows else 0.0
        if null_rate > 0.20:
            high_null.append(row["column"])
        if row["non_compliant"] > 0:
            non_compliant.append(f"{row['column']} ({row['non_compliant']})")
        if row["non_null"] > 0 and row["zero"] == row["non_null"]:
            all_zero.append(row["column"])
        if row["null"] == total_rows:
            all_null.append(row["column"])

    issues = []
    if high_null:
        issues.append(f"high null (>20%): {', '.join(high_null)}")
    if non_compliant:
        issues.append(f"non-compliant values: {', '.join(non_compliant)}")
    if all_zero:
        issues.append(f"all-zero non-null columns: {', '.join(all_zero)}")
    if all_null:
        issues.append(f"all-null columns: {', '.join(all_null)}")

    if issues:
        return f"Anomalies: {'; '.join(issues)}."
    return "Anomalies: no major gaps detected in this table chunk."


def build_cached_column_table(df: pd.DataFrame | None, dataset_name: str) -> dict[str, Any]:
    if df is None or df.empty:
        return {
            "dataset": dataset_name,
            "rows": 0,
            "columns": 0,
            "chunks": [],
        }

    column_rows = build_column_summary(df)
    table_chunk_size = 12 if dataset_name in {"mdf_processed", "xdf"} else max(12, len(column_rows))
    chunks = chunk_rows(column_rows, table_chunk_size)
    return {
        "dataset": dataset_name,
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "chunks": [
            {
                "index": idx,
                "rows": chunk,
                "anomalies": build_anomaly_comment(chunk),
            }
            for idx, chunk in enumerate(chunks, start=1)
        ],
    }


def build_cached_column_tables(datasets: dict[str, pd.DataFrame | None]) -> dict[str, dict[str, Any]]:
    return {
        name: build_cached_column_table(df, name)
        for name, df in datasets.items()
    }


def summarize_processed_files() -> dict[str, Any]:
    processed_paths = {
        "pldf_processed": PROCESSED_DIR / "pldf_processed.parquet",
        "mdf_processed": PROCESSED_DIR / "mdf_processed.parquet",
        "ydf": PROCESSED_DIR / "ydf.parquet",
        "ldf_processed": PROCESSED_DIR / "ldf_processed.parquet",
        "xdf": PROCESSED_DIR / "xdf.parquet",
    }

    summary = {}
    for key, path in processed_paths.items():
        df = _read_parquet_if_exists(path)
        summary[key] = df_summary(df, key)
    return summary


def get_model_window_match_filter(df: pd.DataFrame) -> pd.Series:
    """Return canonical model-window mask for match-level data."""
    mask = pd.Series([True] * len(df), index=df.index)
    if "mid" in df.columns:
        mask &= df["mid"].fillna(-1) > 300
    if "year" in df.columns:
        mask &= df["year"].fillna(-1) >= SETTINGS.MIN_YEAR_FILTER
    return mask


def get_model_window_player_filter(df: pd.DataFrame) -> pd.Series:
    """Return model-window mask for player-level data."""
    mask = pd.Series([True] * len(df), index=df.index)
    if "year" in df.columns:
        mask &= df["year"].fillna(-1) >= SETTINGS.MIN_YEAR_FILTER
    return mask


def build_data_diagnostics(datasets: dict[str, pd.DataFrame | None]) -> list[str]:
    notes: list[str] = []
    xdf = datasets.get("xdf")
    ldf = datasets.get("ldf_processed")

    if xdf is not None and not xdf.empty:
        core_player_cols = [
            c for c in [
                "net_fantasy6", "net_disposal6", "net_mg6", "net_si6", "net_to6",
                "net_ed6", "net_cp6", "net_cl6", "net_i50_6", "net_r50_6"
            ] if c in xdf.columns
        ]
        if core_player_cols:
            all_null_rows = int(xdf[core_player_cols].isna().all(axis=1).sum())
            if all_null_rows > 0:
                notes.append(
                    f"xdf has {all_null_rows}/{len(xdf)} rows with all core player-derived net features null "
                    f"({', '.join(core_player_cols)})."
                )

    if ldf is not None and not ldf.empty and "year" in ldf.columns:
        years = sorted(int(y) for y in ldf["year"].dropna().unique())
        if years:
            notes.append(f"ldf_processed coverage years: {years[0]} to {years[-1]} (unique years={len(years)}).")
            if len(years) == 1:
                notes.append(
                    "Lineup data currently exists for one season only; historical xdf rows can miss player-derived "
                    "team aggregates when lineup records are absent."
                )

    return notes


def check_missing_dates_and_rounds(df: pd.DataFrame, label: str) -> list[str]:
    issues: list[str] = []
    if df.empty:
        issues.append(f"{label}: dataset is empty")
        return issues

    if "date" in df.columns:
        null_dates = int(df["date"].isna().sum())
        if null_dates:
            issues.append(f"{label}: {null_dates} missing date values")

    if "round_num" in df.columns:
        null_rounds = int(df["round_num"].isna().sum())
        if null_rounds:
            issues.append(f"{label}: {null_rounds} missing round numbers")

    if "year" in df.columns:
        invalid_years = int(df["year"].map(lambda x: not pd.notna(x)).sum())
        if invalid_years:
            issues.append(f"{label}: {invalid_years} missing year values")

    return issues


def check_missing_player_games(pldf: pd.DataFrame | None, mdf: pd.DataFrame | None) -> list[str]:
    issues: list[str] = []
    if pldf is None or mdf is None:
        return issues

    required = ["player_name", "year", "round", "team"]
    missing = [c for c in required if c not in pldf.columns]
    if missing:
        issues.append(f"player data missing required columns: {missing}")
        return issues

    # pldf intentionally does not persist MID in current pipeline design.
    # Use the strongest available identity key without requiring mid.
    if "player_id" in pldf.columns:
        player_key = "player_id"
    else:
        player_key = "player_name"

    duplicate_key = [player_key, "year", "round", "team", "opponent"]
    available_duplicate_key = [c for c in duplicate_key if c in pldf.columns]
    dupes = pldf.duplicated(subset=available_duplicate_key, keep=False).sum()
    if dupes:
        key_label = "+".join(available_duplicate_key)
        issues.append(f"player data has {dupes} duplicate rows on key {key_label}")

    team_coverage = (
        pldf.groupby(["year", "team"])["player_name"].nunique()
        .reset_index(name="players")
    )
    if team_coverage.empty:
        issues.append("player data has no team coverage records")

    return issues


def check_missing_matches(mdf: pd.DataFrame | None) -> list[str]:
    issues: list[str] = []
    if mdf is None:
        return issues

    required = ["mid", "year", "date", "team_1_team_name", "team_2_team_name"]
    missing = [c for c in required if c not in mdf.columns]
    if missing:
        issues.append(f"match data missing required columns: {missing}")
        return issues

    null_mid = int(mdf["mid"].isna().sum())
    if null_mid:
        issues.append(f"match data has {null_mid} null MID values")

    null_dates = int(mdf["date"].isna().sum())
    if null_dates:
        issues.append(f"match data has {null_dates} null dates")

    dup_mid = int(mdf["mid"].duplicated().sum())
    if dup_mid:
        issues.append(f"match data has {dup_mid} duplicated MID values")

    if "round_num" in mdf.columns:
        null_rounds = int(mdf["round_num"].isna().sum())
        if null_rounds:
            issues.append(f"match data has {null_rounds} null round values")

    return issues


def check_feature_health(xdf: pd.DataFrame | None) -> list[str]:
    issues: list[str] = []
    if xdf is None:
        return issues

    if xdf.empty:
        issues.append("feature matrix is empty")
        return issues

    total_cols = xdf.columns.size
    all_null = int(xdf.isna().all(axis=0).sum())
    if all_null:
        issues.append(f"feature matrix has {all_null} all-null columns")

    constant_cols = int(xdf.nunique(dropna=True).le(1).sum())
    if constant_cols:
        issues.append(f"feature matrix has {constant_cols} constant columns")

    return issues


def _report_timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _report_filename_stamp() -> str:
    # Slash cannot be used in filenames on POSIX paths; use dash while preserving
    # the requested (mm/yy)-style month-year stamp semantics.
    return datetime.now().strftime("(%m-%y)")


def generate_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Dataset Quality Report")
    lines.append("")
    lines.append(f"Generated: {_report_timestamp()}")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"- Raw player rows: {summary['raw_player_summary']['rows']} ({100.0:.1f}% of rows)")
    lines.append(f"- Raw match rows: {summary['raw_match_summary']['rows']} ({100.0:.1f}% of rows)")
    lines.append(f"- Processed player rows: {summary['processed']['pldf_processed']['rows']} ({100.0:.1f}% of rows)")
    lines.append(f"- Processed match rows: {summary['processed']['mdf_processed']['rows']} ({100.0:.1f}% of rows)")
    lines.append(f"- Processed feature rows: {summary['processed']['xdf']['rows']} ({100.0:.1f}% of rows)")
    lines.append("")
    lines.append("## Raw Dataset Summary")
    lines.append("")
    for label in ["raw_player_summary", "raw_match_summary"]:
        item = summary[label]
        lines.append(f"### {label}")
        lines.append(f"- exists: {item['exists']}")
        lines.append(f"- rows: {item['rows']}")
        lines.append(f"- columns: {item['columns']}")
        lines.append(f"- completeness: {item['completeness']}%")
        lines.append("")

    lines.append("## Processed Dataset Summary")
    lines.append("")
    for key in ["pldf_processed", "mdf_processed", "ydf", "ldf_processed", "xdf"]:
        item = summary["processed"][key]
        lines.append(f"### {key}")
        lines.append(f"- exists: {item['exists']}")
        lines.append(f"- rows: {item['rows']}")
        lines.append(f"- columns: {item['columns']}")
        lines.append(f"- completeness: {item['completeness']}%")
        lines.append("")

    lines.append("## Column-wise Dataset Tables")
    lines.append("")
    lines.append("Each table shows per-column counts for non-null, non-compliant, null, and zero values.")
    lines.append("")

    dataset_order = [
        "raw_player_csvs",
        "raw_match_csvs",
        "pldf_processed",
        "pldf_model_window",
        "mdf_processed",
        "mdf_model_window",
        "ydf",
        "ydf_model_window",
        "ldf_processed",
        "xdf",
        "xdf_model_window",
    ]
    cached_column_tables: dict[str, dict[str, Any]] = summary.get("column_tables", {})
    for dataset_name in dataset_order:
        lines.append(f"### {dataset_name}")

        cached = cached_column_tables.get(dataset_name)
        if cached is not None:
            if cached.get("rows", 0) <= 0 or not cached.get("chunks"):
                lines.append("Dataset is empty or unavailable.")
                lines.append("")
                continue

            for chunk in cached.get("chunks", []):
                if len(cached["chunks"]) > 1:
                    lines.append(f"#### Table {chunk.get('index', 1)}")
                render_summary_table(
                    lines,
                    chunk.get("rows", []),
                    total_rows=int(cached.get("rows", 0)),
                    column_count=int(cached.get("columns", 0)),
                )
                lines.append("")
                lines.append(str(chunk.get("anomalies", "Anomalies: no major gaps detected in this table chunk.")))
                lines.append("")
            continue

        df = summary.get("datasets", {}).get(dataset_name)
        if df is None or df.empty:
            lines.append("Dataset is empty or unavailable.")
            lines.append("")
            continue

        column_rows = build_column_summary(df)
        chunk_size = 12 if dataset_name in {"mdf_processed", "xdf"} else max(12, len(column_rows))
        chunks = chunk_rows(column_rows, chunk_size)

        for idx, chunk in enumerate(chunks, start=1):
            if len(chunks) > 1:
                lines.append(f"#### Table {idx}")
            render_summary_table(lines, chunk, total_rows=len(df), column_count=len(df.columns))
            lines.append("")
            render_anomaly_comment(lines, chunk)
            lines.append("")

    lines.append("## Integrity Checks")
    lines.append("")
    for issue in summary["issues"]:
        lines.append(f"- {issue}")
    if not summary["issues"]:
        lines.append("- No integrity issues detected.")

    lines.append("")
    lines.append("## Data Diagnostics")
    lines.append("")
    if summary.get("diagnostics"):
        for note in summary["diagnostics"]:
            lines.append(f"- {note}")
    else:
        lines.append("- No additional diagnostics notes.")

    lines.append("")
    return "\n".join(lines) + "\n"


def _stage_raw_summary(output_dir: str | Path | None = None) -> dict[str, Any]:
    raw_players_df = load_raw_players_df()
    raw_matches_df = load_raw_matches_df()
    summary = {
        "project_root": str(PROJECT_ROOT),
        "raw_player_summary": summarize_raw_player_files(),
        "raw_match_summary": summarize_raw_match_files(),
        "column_tables": build_cached_column_tables({
            "raw_player_csvs": raw_players_df,
            "raw_match_csvs": raw_matches_df,
        }),
    }
    cache_dir = _resolve_report_dir(output_dir)
    _write_report_artifact(cache_dir / "raw_summary.json", summary)
    return summary


def _stage_processed_summary(output_dir: str | Path | None = None) -> dict[str, Any]:
    pldf = _read_parquet_if_exists(PROCESSED_DIR / "pldf_processed.parquet")
    mdf = _read_parquet_if_exists(PROCESSED_DIR / "mdf_processed.parquet")
    ydf = _read_parquet_if_exists(PROCESSED_DIR / "ydf.parquet")
    ldf = _read_parquet_if_exists(PROCESSED_DIR / "ldf_processed.parquet")
    xdf = _read_parquet_if_exists(PROCESSED_DIR / "xdf.parquet")

    pldf_model_window = pldf[get_model_window_player_filter(pldf)].copy() if pldf is not None else None
    mdf_model_window = mdf[get_model_window_match_filter(mdf)].copy() if mdf is not None else None
    ydf_model_window = ydf[get_model_window_match_filter(ydf)].copy() if ydf is not None else None

    issues: list[str] = []
    issues.extend(check_missing_dates_and_rounds(mdf, "match"))
    issues.extend(check_missing_dates_and_rounds(pldf, "player"))
    issues.extend(check_missing_matches(mdf))
    issues.extend(check_missing_player_games(pldf, mdf))

    summary = {
        "project_root": str(PROJECT_ROOT),
        "processed": summarize_processed_files(),
        "issues": issues,
        "diagnostics": build_data_diagnostics({
            "pldf_processed": pldf,
            "mdf_processed": mdf,
            "ydf": ydf,
            "ldf_processed": ldf,
            "xdf": xdf,
        }),
        "column_tables": build_cached_column_tables({
            "pldf_processed": pldf,
            "pldf_model_window": pldf_model_window,
            "mdf_processed": mdf,
            "mdf_model_window": mdf_model_window,
            "ydf": ydf,
            "ydf_model_window": ydf_model_window,
            "ldf_processed": ldf,
        }),
    }
    cache_dir = _resolve_report_dir(output_dir)
    _write_report_artifact(cache_dir / "processed_summary.json", summary)
    return summary


def _stage_feature_summary(output_dir: str | Path | None = None, chunk_size: int = 50000) -> dict[str, Any]:
    xdf = _read_parquet_if_exists(PROCESSED_DIR / "xdf.parquet")
    xdf_model_window = xdf[get_model_window_match_filter(xdf)].copy() if xdf is not None else None
    issues = check_feature_health(xdf) if xdf is not None else []
    summary = {
        "project_root": str(PROJECT_ROOT),
        "dataset": "xdf",
        "exists": xdf is not None,
        "rows": len(xdf) if xdf is not None else 0,
        "columns": len(xdf.columns) if xdf is not None else 0,
        "issues": issues,
        "chunk_size": chunk_size,
        "column_tables": build_cached_column_tables({
            "xdf": xdf,
            "xdf_model_window": xdf_model_window,
        }),
    }
    cache_dir = _resolve_report_dir(output_dir)
    _write_report_artifact(cache_dir / "features_summary.json", summary)
    return summary


def _compile_report_from_cache(output_path: str | Path | None = None, output_dir: str | Path | None = None) -> dict[str, Any]:
    cache_dir = _resolve_report_dir(output_dir)
    raw_path = cache_dir / "raw_summary.json"
    processed_path = cache_dir / "processed_summary.json"
    features_path = cache_dir / "features_summary.json"

    missing_paths = [
        p.name for p in [raw_path, processed_path, features_path] if not p.exists()
    ]
    if missing_paths:
        missing = ", ".join(missing_paths)
        raise RuntimeError(
            f"Missing staged cache artifact(s): {missing}. "
            "Run 'make dataset-report' (or raw/processed/features stages) before compile."
        )

    raw_payload = json.loads(raw_path.read_text(encoding="utf-8"))
    processed_payload = json.loads(processed_path.read_text(encoding="utf-8"))
    feature_payload = json.loads(features_path.read_text(encoding="utf-8"))

    column_tables: dict[str, dict[str, Any]] = {}
    column_tables.update(raw_payload.get("column_tables", {}))
    column_tables.update(processed_payload.get("column_tables", {}))
    column_tables.update(feature_payload.get("column_tables", {}))

    issues = []
    issues.extend(processed_payload.get("issues", []))
    issues.extend(feature_payload.get("issues", []))
    # Preserve order but remove duplicates.
    deduped_issues = list(dict.fromkeys(issues))

    diagnostics = []
    diagnostics.extend(processed_payload.get("diagnostics", []))
    diagnostics.extend(feature_payload.get("diagnostics", []))
    deduped_diagnostics = list(dict.fromkeys(diagnostics))

    summary = {
        "project_root": str(PROJECT_ROOT),
        "raw_player_summary": raw_payload.get("raw_player_summary", {}),
        "raw_match_summary": raw_payload.get("raw_match_summary", {}),
        "processed": processed_payload.get("processed", {}),
        "datasets": {},
        "column_tables": column_tables,
        "diagnostics": deduped_diagnostics,
        "issues": deduped_issues,
    }

    output = Path(output_path) if output_path else Path("reports/dataset_quality_report.md")
    output = output if output.is_absolute() else PROJECT_ROOT / output
    output = output.with_name(f"{output.stem}_{_report_filename_stamp()}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(generate_markdown_report(summary), encoding="utf-8")
    return summary


def generate_dataset_quality_report(
    output_path: str | Path | None = None,
    *,
    stage: str | None = None,
    output_dir: str | Path | None = None,
    chunk_size: int = 50000,
) -> dict[str, Any]:
    stage_name = (stage or "full").strip().lower()
    if stage_name == "raw":
        print("[dataset-report] running raw data summary stage")
        return _stage_raw_summary(output_dir)
    if stage_name == "processed":
        print("[dataset-report] running processed parquet summary stage")
        return _stage_processed_summary(output_dir)
    if stage_name == "features":
        print(f"[dataset-report] running feature checks with chunk_size={chunk_size}")
        return _stage_feature_summary(output_dir=output_dir, chunk_size=chunk_size)
    if stage_name == "compile":
        print("[dataset-report] compiling markdown report from cached stage summaries")
        return _compile_report_from_cache(output_path=output_path, output_dir=output_dir)

    if stage_name not in {"full", "all"}:
        raise ValueError(f"Unknown dataset report stage: {stage!r}")

    project_root = PROJECT_ROOT
    raw_players_df = load_raw_players_df()
    raw_matches_df = load_raw_matches_df()
    pldf = _read_parquet_if_exists(PROCESSED_DIR / "pldf_processed.parquet")
    mdf = _read_parquet_if_exists(PROCESSED_DIR / "mdf_processed.parquet")
    xdf = _read_parquet_if_exists(PROCESSED_DIR / "xdf.parquet")
    ydf = _read_parquet_if_exists(PROCESSED_DIR / "ydf.parquet")
    ldf = _read_parquet_if_exists(PROCESSED_DIR / "ldf_processed.parquet")

    pldf_model_window = pldf[get_model_window_player_filter(pldf)].copy() if pldf is not None else None
    xdf_model_window = xdf[get_model_window_match_filter(xdf)].copy() if xdf is not None else None
    mdf_model_window = mdf[get_model_window_match_filter(mdf)].copy() if mdf is not None else None
    ydf_model_window = ydf[get_model_window_match_filter(ydf)].copy() if ydf is not None else None

    raw_player_summary = summarize_raw_player_files()
    raw_match_summary = summarize_raw_match_files()
    processed = summarize_processed_files()

    issues: list[str] = []
    issues.extend(check_missing_dates_and_rounds(mdf, "match"))
    issues.extend(check_missing_dates_and_rounds(pldf, "player"))
    issues.extend(check_missing_matches(mdf))
    issues.extend(check_missing_player_games(pldf, mdf))
    issues.extend(check_feature_health(xdf))

    summary = {
        "project_root": str(project_root),
        "raw_player_summary": raw_player_summary,
        "raw_match_summary": raw_match_summary,
        "processed": processed,
        "datasets": {
            "raw_player_csvs": raw_players_df,
            "raw_match_csvs": raw_matches_df,
            "pldf_processed": pldf,
            "pldf_model_window": pldf_model_window,
            "mdf_processed": mdf,
            "mdf_model_window": mdf_model_window,
            "ydf": ydf,
            "ydf_model_window": ydf_model_window,
            "ldf_processed": ldf,
            "xdf": xdf,
            "xdf_model_window": xdf_model_window,
        },
        "diagnostics": build_data_diagnostics({
            "pldf_processed": pldf,
            "mdf_processed": mdf,
            "ydf": ydf,
            "ldf_processed": ldf,
            "xdf": xdf,
        }),
        "issues": issues,
    }

    output = Path(output_path) if output_path else Path("reports/dataset_quality_report.md")
    output = output if output.is_absolute() else PROJECT_ROOT / output
    output = output.with_name(f"{output.stem}_{_report_filename_stamp()}{output.suffix}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(generate_markdown_report(summary), encoding="utf-8")

    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate dataset quality summary for AFL project data.")
    parser.add_argument(
        "--output",
        default="reports/dataset_quality_report.md",
        help="Output markdown path relative to project root.",
    )
    parser.add_argument(
        "--stage",
        choices=["raw", "processed", "features", "compile"],
        help="Run only a specific staged dataset quality step.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/dataset_quality",
        help="Directory to store intermediate cache artifacts for stage-based execution.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50000,
        help="Chunk size for feature scans in staged execution.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.stage:
        print(f"[dataset-report] starting stage: {args.stage}")
        report = generate_dataset_quality_report(
            output_path=args.output,
            stage=args.stage,
            output_dir=args.output_dir,
            chunk_size=args.chunk_size,
        )
        print(json.dumps({
            "stage": args.stage,
            "raw_player_rows": report.get("raw_player_summary", {}).get("rows", 0),
            "raw_match_rows": report.get("raw_match_summary", {}).get("rows", 0),
            "processed_player_rows": report.get("processed", {}).get("pldf_processed", {}).get("rows", 0),
            "processed_match_rows": report.get("processed", {}).get("mdf_processed", {}).get("rows", 0),
            "issues": len(report.get("issues", [])),
        }, indent=2))
        return 0

    report = generate_dataset_quality_report(args.output)
    print(json.dumps({
        "raw_player_rows": report["raw_player_summary"]["rows"],
        "raw_match_rows": report["raw_match_summary"]["rows"],
        "processed_player_rows": report["processed"]["pldf_processed"]["rows"],
        "processed_match_rows": report["processed"]["mdf_processed"]["rows"],
        "model_window_xdf_rows": len(report["datasets"]["xdf_model_window"]) if report["datasets"]["xdf_model_window"] is not None else 0,
        "issues": len(report["issues"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
