"""
Merge fw_raw advanced stats into pldf_processed.parquet.

Patches the 8 FW-exclusive columns for 2015–2026 rows:
  effective_disposals, disposal_efficiency, score_involvements, metres_gained,
  turnovers, intercepts, tackles_inside_50, supercoach_score

AFL Tables values for all other columns are preserved unchanged.

Usage:
    python3 scripts/merge_fw_raw.py           # dry-run (reports coverage, no write)
    python3 scripts/merge_fw_raw.py --write   # patch pldf_processed.parquet in-place
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

FW_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "fw_raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "v1"

FW_EXCLUSIVE = [
    "effective_disposals", "disposal_efficiency", "score_involvements",
    "metres_gained", "turnovers", "intercepts", "tackles_inside_50", "supercoach_score",
]

# FW afl_fantasy maps to nothing in pldf (pldf uses calculated fantasy_score); skip it.
# fw supercoach → supercoach_score in pldf schema

TEAM_NORM = {
    "greater western sydney": "gws",
    "gws giants": "gws",
    "brisbane lions": "brisbane",
    "brisbane bears": "brisbane",
    "gold coast suns": "gold coast",
    "west coast eagles": "west coast",
    "adelaide crows": "adelaide",
    "sydney swans": "sydney",
    "western bulldogs": "bulldogs",
    "footscray": "bulldogs",
    "north melbourne kangaroos": "north melbourne",
    "fitzroy": "brisbane",  # historical merge
}


def norm_team(t: str) -> str:
    if not isinstance(t, str):
        return ""
    t = t.lower().strip()
    return TEAM_NORM.get(t, t)


def norm_player(name: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    if not isinstance(name, str):
        return ""
    return " ".join(name.lower().strip().split())


def player_last_name(name: str) -> str:
    """Extract last word(s) of name for fuzzy fallback matching.
    e.g. 'jordan de goey' → 'de goey', 'zach merrett' → 'merrett'
    """
    parts = norm_player(name).split()
    if len(parts) >= 3:
        # Handle 'de', 'van', 'o'' prefixes — keep last 2 tokens
        if parts[-2] in ("de", "van", "o'", "mc", "le", "st"):
            return " ".join(parts[-2:])
    return parts[-1] if parts else ""


def build_fw_mid_to_mid(meta: pd.DataFrame, mdf: pd.DataFrame) -> dict:
    """
    Build fw_mid → our mid mapping by joining on (norm_home, norm_away, date).
    mdf has team_1 (home) and team_2 (away); meta has home_team and away_team
    (where home_team is the winner — FW lists winner first regardless of venue).
    So we try both orderings.
    """
    meta = meta.copy()
    meta["match_date"] = pd.to_datetime(meta["match_date"], errors="coerce").dt.date
    meta["hn"] = meta["home_team"].apply(norm_team)
    meta["an"] = meta["away_team"].apply(norm_team)

    mdf = mdf.copy()
    mdf["date_only"] = pd.to_datetime(mdf["date"]).dt.date
    mdf["t1n"] = mdf["team_1_team_name"].apply(norm_team)
    mdf["t2n"] = mdf["team_2_team_name"].apply(norm_team)

    # Build lookup: (t1n, t2n, date) → mid
    mdf_lookup = {}
    for _, r in mdf.iterrows():
        key = (r["t1n"], r["t2n"], r["date_only"])
        if pd.notna(r["mid"]):
            mdf_lookup[key] = int(r["mid"])

    fw_to_mid = {}
    unmatched = 0
    for _, r in meta.iterrows():
        d = r["match_date"]
        if pd.isna(d):
            continue
        # Try both orderings (FW lists winner first, not necessarily home team)
        for key in [(r["hn"], r["an"], d), (r["an"], r["hn"], d)]:
            if key in mdf_lookup:
                fw_to_mid[int(r["fw_mid"])] = mdf_lookup[key]
                break
        else:
            unmatched += 1

    matched = len(fw_to_mid)
    total = len(meta[meta["match_date"].notna()])
    print(f"  fw_mid → mid mapping: {matched}/{total} matched ({unmatched} unmatched)")
    return fw_to_mid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true",
                        help="Write patched pldf_processed.parquet (default: dry-run)")
    args = parser.parse_args()

    print("Loading fw_raw data...")
    meta = pd.read_csv(FW_RAW_DIR / "meta.csv", low_memory=False)
    fw_players = pd.read_csv(FW_RAW_DIR / "players.csv", low_memory=False)
    print(f"  meta.csv:    {len(meta):,} rows")
    print(f"  players.csv: {len(fw_players):,} rows")

    print("Loading processed parquets...")
    mdf = pd.read_parquet(PROCESSED_DIR / "mdf_processed.parquet")
    pldf = pd.read_parquet(PROCESSED_DIR / "pldf_processed.parquet")
    print(f"  mdf: {len(mdf):,} rows")
    print(f"  pldf: {len(pldf):,} rows")

    # ── Step 1: build fw_mid → mid mapping ────────────────────────────────────
    print("\nBuilding fw_mid → mid mapping...")
    fw_to_mid = build_fw_mid_to_mid(meta, mdf)

    # ── Step 2: add mid to fw_players, filter to 2015+ ────────────────────────
    print("\nPreparing fw_players...")
    fw_players["mid"] = fw_players["fw_mid"].map(fw_to_mid)
    meta_year = meta[["fw_mid", "year"]].copy()
    meta_year["year"] = pd.to_numeric(meta_year["year"], errors="coerce")
    fw_players = fw_players.merge(meta_year, on="fw_mid", how="left")
    fw_players = fw_players[fw_players["mid"].notna() & (fw_players["year"] >= 2015)].copy()
    fw_players["mid"] = fw_players["mid"].astype(int)
    print(f"  fw_players after filtering (2015+, matched): {len(fw_players):,} rows")
    print(f"  Year range: {int(fw_players['year'].min())}–{int(fw_players['year'].max())}")

    # ── Step 3: build mid lookup in pldf via (rid, team, opponent) ────────────
    # pldf has no mid column — add it via mdf join
    # mdf has (mid, team_1_team_name, team_2_team_name, rid)
    # pldf has (rid, team, opponent) — team played, opponent = other team
    print("\nAdding mid to pldf...")
    mdf_slim = mdf[["mid", "rid", "team_1_team_name", "team_2_team_name"]].copy()

    # Build (rid, team_norm, opponent_norm) → mid
    rid_team_mid = {}
    for _, r in mdf_slim.iterrows():
        if pd.isna(r["rid"]) or pd.isna(r["mid"]):
            continue
        t1n = norm_team(r["team_1_team_name"])
        t2n = norm_team(r["team_2_team_name"])
        rid = int(r["rid"])
        mid = int(r["mid"])
        rid_team_mid[(rid, t1n, t2n)] = mid
        rid_team_mid[(rid, t2n, t1n)] = mid

    def lookup_mid(row):
        rid = int(row["rid"]) if pd.notna(row["rid"]) else None
        tn = norm_team(row["team"])
        on = norm_team(row["opponent"])
        if rid is None:
            return None
        return rid_team_mid.get((rid, tn, on))

    pldf["mid"] = pldf.apply(lookup_mid, axis=1)
    unresolved = pldf["mid"].isna().sum()
    print(f"  pldf mid resolved: {len(pldf) - unresolved:,}/{len(pldf):,} ({unresolved} unresolved)")

    # ── Step 4: normalise names for join ──────────────────────────────────────
    fw_players["team_n"] = fw_players["team"].apply(norm_team)
    fw_players["player_n"] = fw_players["player"].apply(norm_player)
    fw_players["player_last"] = fw_players["player"].apply(player_last_name)
    pldf["team_n"] = pldf["team"].apply(norm_team)
    pldf["player_n"] = pldf["player_name"].apply(norm_player)
    pldf["player_last"] = pldf["player_name"].apply(player_last_name)

    # ── Step 5: rename FW cols to avoid collision with existing pldf cols ─────
    # fw_raw uses 'supercoach'; pldf uses 'supercoach_score'
    if "supercoach" in fw_players.columns and "supercoach_score" not in fw_players.columns:
        fw_players = fw_players.rename(columns={"supercoach": "supercoach_score"})

    available_fw = [c for c in FW_EXCLUSIVE if c in fw_players.columns]
    missing_fw = [c for c in FW_EXCLUSIVE if c not in fw_players.columns]
    if missing_fw:
        print(f"  Note: {missing_fw} not in fw_players — will be skipped")

    rename_map = {col: f"_fw_{col}" for col in available_fw}

    # ── Step 6: two-pass join ─────────────────────────────────────────────────
    print("\nMerging (pass 1: exact name)...")
    fw_exact = fw_players[["mid", "team_n", "player_n"] + available_fw].copy()
    fw_exact = fw_exact.rename(columns=rename_map)

    merged = pldf.merge(fw_exact, on=["mid", "team_n", "player_n"], how="left")

    # Pass 2: last-name fallback for unmatched rows (only for 2015+ where FW data exists)
    unmatched_mask = merged["_fw_metres_gained"].isna() & merged["mid"].notna() & (merged["year"] >= 2015)
    n_unmatched = unmatched_mask.sum()
    print(f"  Pass 1 matched: {(~merged['_fw_metres_gained'].isna()).sum():,} | unmatched 2015+: {n_unmatched:,}")

    if n_unmatched > 0:
        print("Merging (pass 2: last-name fallback)...")
        # Build lookup: (mid, team_n, player_last) → fw stats row
        # Exclude last names that appear more than once per (mid, team_n) — ambiguous
        fw_last = fw_players[["mid", "team_n", "player_last"] + available_fw].copy()
        last_counts = fw_last.groupby(["mid", "team_n", "player_last"]).size().reset_index(name="_cnt")
        fw_last = fw_last.merge(last_counts, on=["mid", "team_n", "player_last"])
        fw_last = fw_last[fw_last["_cnt"] == 1].drop(columns=["_cnt"])  # only unambiguous

        fw_last_renamed = fw_last.rename(columns=rename_map)

        # For each unmatched pldf row, look up by (mid, team_n, player_last)
        unmatched_idx = merged.index[unmatched_mask]
        unmatched_rows = merged.loc[unmatched_idx, ["mid", "team_n", "player_last"]].copy()
        unmatched_rows["_orig_idx"] = unmatched_rows.index

        fallback = unmatched_rows.merge(
            fw_last_renamed,
            on=["mid", "team_n", "player_last"],
            how="left",
        ).set_index("_orig_idx")

        for col in available_fw:
            fw_col = f"_fw_{col}"
            merged.loc[unmatched_idx, fw_col] = fallback[fw_col]

        n_pass2 = merged.loc[unmatched_mask, "_fw_metres_gained"].notna().sum()
        print(f"  Pass 2 additionally matched: {n_pass2:,}")

    # Report total coverage
    for col in available_fw:
        fw_col = f"_fw_{col}"
        n_filled = merged[fw_col].notna().sum()
        print(f"  {col}: {n_filled:,} rows matched from fw_raw")

    # Fill FW cols: use fw value where available, else keep existing pldf value
    for col in available_fw:
        fw_col = f"_fw_{col}"
        existing = merged[col] if col in merged.columns else pd.Series([None] * len(merged))
        merged[col] = merged[fw_col].combine_first(existing)
        merged.drop(columns=[fw_col], inplace=True)

    # Clean up helper columns
    merged.drop(columns=["mid", "team_n", "player_n", "player_last"], inplace=True)

    # Coverage summary by year
    print("\nCoverage of metres_gained by year (post-merge):")
    if "metres_gained" in merged.columns:
        yr_cov = merged.groupby("year")["metres_gained"].apply(
            lambda x: (x.notna() & (x != 0)).sum()
        )
        yr_total = merged.groupby("year").size()
        for yr in sorted(yr_cov.index):
            if yr >= 2014:
                pct = yr_cov[yr] / yr_total[yr] * 100
                print(f"  {int(yr)}: {int(yr_cov[yr]):,}/{int(yr_total[yr]):,} ({pct:.0f}%)")

    if not args.write:
        print("\nDry-run complete. Re-run with --write to patch pldf_processed.parquet.")
        return

    # ── Step 7: save ──────────────────────────────────────────────────────────
    out_path = PROCESSED_DIR / "pldf_processed.parquet"
    merged.to_parquet(out_path, index=False)
    print(f"\n✅ Saved patched pldf_processed.parquet ({len(merged):,} rows, {len(merged.columns)} cols)")
    print(f"   Path: {out_path}")


if __name__ == "__main__":
    main()
