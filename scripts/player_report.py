"""Player career history report.

Usage:
    python3 scripts/player_report.py "Patrick Cripps"
    python3 scripts/player_report.py "Patrick Cripps" --season 2024
    python3 scripts/player_report.py "Patrick Cripps" --games 20
    python3 scripts/player_report.py "Patrick Cripps" --save
    python3 scripts/player_report.py "Patrick Cripps" --min-year 2015
"""
import sys
import argparse
import difflib
from pathlib import Path
from datetime import date

sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from config import Settings


# ── helpers ──────────────────────────────────────────────────────────────────

def find_player(pldf: pd.DataFrame, name: str) -> str:
    """Return canonical player_name or raise with fuzzy suggestions.

    Matching order:
    1. Exact match (case-insensitive, stripped)
    2. Initial match: "W Ashcroft" matches "Will Ashcroft" — if unique, auto-select
    3. Last-name-only: "Ashcroft" matches all players with that surname
    4. Fuzzy fallback via difflib
    """
    name = name.strip()
    names = pldf['player_name'].unique()
    lower = {n.lower(): n for n in names}

    # 1. Exact
    if name.lower() in lower:
        return lower[name.lower()]

    parts = name.strip().split()

    # 2. Initial + surname: "W Ashcroft" → first initial matches first name
    if len(parts) == 2 and len(parts[0]) == 1:
        initial, surname = parts[0].lower(), parts[1].lower()
        hits = [canon for key, canon in lower.items()
                if key.split()[-1] == surname and key.split()[0].startswith(initial)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            suggestions = ', '.join(hits)
            raise SystemExit(f"Ambiguous: {suggestions}\nPlease be more specific.")

    # 3. Last name only
    if len(parts) == 1:
        surname = parts[0].lower()
        hits = [canon for key, canon in lower.items() if key.split()[-1] == surname]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            suggestions = ', '.join(hits)
            raise SystemExit(f"Multiple players with surname '{name}': {suggestions}")

    # 4. Fuzzy
    matches = difflib.get_close_matches(name.lower(), lower.keys(), n=5, cutoff=0.5)
    if matches:
        suggestions = ', '.join(lower[m] for m in matches)
        raise SystemExit(f"Player '{name}' not found. Did you mean: {suggestions}?")
    raise SystemExit(f"Player '{name}' not found in pldf_processed.")


def load_personal_details(player_name: str, raw_dir: Path) -> dict:
    """Best-effort: find personal_details CSV for this player."""
    parts = player_name.lower().split()
    if len(parts) < 2:
        return {}
    last, first = parts[-1], parts[0]
    pattern = f"{last}_{first}_*_personal_details.csv"
    matches = list(raw_dir.glob(pattern))
    if not matches:
        return {}
    try:
        df = pd.read_csv(matches[0])
        row = df.iloc[0]
        return {
            'dob': row.get('born_date', ''),
            'height': row.get('height', ''),
            'weight': row.get('weight', ''),
            'debut': row.get('debut_date', ''),
        }
    except Exception:
        return {}


def fmt_round(r) -> str:
    """Format round value (int or string like QF/SF/GF)."""
    try:
        return f"R{int(r)}"
    except (ValueError, TypeError):
        return str(r)


def win_pct(results: pd.Series) -> str:
    wins = (results == 'W').sum()
    total = len(results)
    return f"{100*wins//total}%" if total else "—"


# ── report sections ───────────────────────────────────────────────────────────

W = 60  # report width

def rule(char='═') -> str:
    return char * W

def header(title: str) -> str:
    return f"\n{'─' * W}\n  {title}\n{'─' * W}"


def section_career_summary(pdf: pd.DataFrame, personal: dict) -> str:
    n = len(pdf)
    years = sorted(pdf['year'].unique())
    teams = pdf.groupby('year')['team'].last()
    career_teams = ', '.join(dict.fromkeys(teams.values))  # ordered unique

    goals = pdf['goals'].sum()
    disp = pdf['disposals'].sum()
    fantasy = pdf['fantasy_score'].sum()
    brownlow = pdf['brownlow_votes'].sum() if 'brownlow_votes' in pdf.columns else 0

    lines = [header("CAREER SUMMARY")]
    lines.append(f"  Seasons:        {years[0]}–{years[-1]}  ({len(years)} seasons)")
    lines.append(f"  Teams:          {career_teams}")
    lines.append(f"  Games:          {n}")
    lines.append(f"  Disposals:      {int(disp):,}  ({disp/n:.1f}/game)")
    lines.append(f"  Goals:          {int(goals):,}  ({goals/n:.2f}/game)")
    lines.append(f"  Fantasy score:  {int(fantasy):,}  ({fantasy/n:.1f}/game)")
    if brownlow:
        lines.append(f"  Brownlow votes: {int(brownlow)}")
    if personal:
        if personal.get('height'):
            lines.append(f"  Height/Weight:  {personal['height']} cm / {personal['weight']} kg")
        if personal.get('dob'):
            lines.append(f"  Date of birth:  {personal['dob']}")
        if personal.get('debut'):
            lines.append(f"  Debut:          {personal['debut']}")
    return '\n'.join(lines)


def section_season_averages(pdf: pd.DataFrame) -> str:
    lines = [header("SEASON AVERAGES")]
    lines.append(f"  {'Year':<6}{'Team':<22}{'Gms':>4}{'Disp':>6}{'Goals':>6}{'Fantasy':>9}{'W/L':>6}")
    lines.append(f"  {'─'*4:<6}{'─'*18:<22}{'─'*3:>4}{'─'*5:>6}{'─'*5:>6}{'─'*8:>9}{'─'*4:>6}")

    by_year = (
        pdf.sort_values('year', ascending=False)
        .groupby('year', sort=False)
        .agg(
            team=('team', 'last'),
            gms=('disposals', 'count'),
            disp=('disposals', 'mean'),
            goals=('goals', 'mean'),
            fantasy=('fantasy_score', 'mean'),
            results=('result', list),
        )
        .reset_index()
    )

    for _, row in by_year.iterrows():
        wl = win_pct(pd.Series(row['results']))
        lines.append(
            f"  {int(row.year):<6}{row.team:<22}{int(row.gms):>4}"
            f"{row.disp:>6.1f}{row.goals:>6.2f}{row.fantasy:>9.1f}{wl:>6}"
        )
    return '\n'.join(lines)


def section_recent_form(pdf: pd.DataFrame, n_games: int) -> str:
    recent = pdf.sort_values('rid', ascending=False).head(n_games)
    lines = [header(f"RECENT FORM  (last {n_games} games)")]
    lines.append(f"  {'Year':<6}{'Rnd':<6}{'Opponent':<24}{'Res':>4}{'Disp':>5}{'Goals':>6}{'Fantasy':>8}{'f6':>8}")
    lines.append(f"  {'─'*4:<6}{'─'*4:<6}{'─'*20:<24}{'─'*3:>4}{'─'*4:>5}{'─'*5:>6}{'─'*7:>8}{'─'*6:>8}")
    for _, row in recent.iterrows():
        f6 = f"{int(row.fantasy6):,}" if pd.notna(row.get('fantasy6')) else '—'
        lines.append(
            f"  {int(row.year):<6}{fmt_round(row['round']):<6}{str(row.opponent):<24}"
            f"{str(row.result):>4}{int(row.disposals):>5}{int(row.goals):>6}"
            f"{int(row.fantasy_score):>8}{f6:>8}"
        )
    return '\n'.join(lines)


def section_season_log(pdf: pd.DataFrame, season: int) -> str:
    season_df = pdf[pdf['year'] == season].sort_values('rid')
    if season_df.empty:
        return f"\n  No data found for {season}."
    lines = [header(f"SEASON LOG  {season}  ({len(season_df)} games)")]
    lines.append(f"  {'Rnd':<6}{'Opponent':<24}{'Res':>4}{'Disp':>5}{'Goals':>6}{'Fantasy':>8}{'f6':>8}")
    lines.append(f"  {'─'*4:<6}{'─'*20:<24}{'─'*3:>4}{'─'*4:>5}{'─'*5:>6}{'─'*7:>8}{'─'*6:>8}")
    for _, row in season_df.iterrows():
        f6 = f"{int(row.fantasy6):,}" if pd.notna(row.get('fantasy6')) else '—'
        lines.append(
            f"  {fmt_round(row['round']):<6}{str(row.opponent):<24}"
            f"{str(row.result):>4}{int(row.disposals):>5}{int(row.goals):>6}"
            f"{int(row.fantasy_score):>8}{f6:>8}"
        )
    avg = season_df[['disposals', 'goals', 'fantasy_score']].mean()
    lines.append(f"  {'─'*W}")
    lines.append(
        f"  {'AVG':<6}{'':24}{'':>4}{avg.disposals:>5.1f}{avg.goals:>6.2f}{avg.fantasy_score:>8.1f}"
    )
    return '\n'.join(lines)


def section_career_highs(pdf: pd.DataFrame) -> str:
    lines = [header("CAREER HIGHS")]

    def best_game(col, label):
        idx = pdf[col].idxmax()
        row = pdf.loc[idx]
        val = int(row[col]) if col in ('disposals', 'goals') else f"{row[col]:.0f}"
        return (f"  {label:<22}{val}  vs {row.opponent},  "
                f"{fmt_round(row['round'])} {int(row.year)}  ({row.result})")

    lines.append(best_game('fantasy_score', 'Best fantasy score:'))
    lines.append(best_game('disposals',     'Most disposals:'))
    lines.append(best_game('goals',         'Most goals:'))
    if 'tackles' in pdf.columns:
        lines.append(best_game('tackles', 'Most tackles:'))
    return '\n'.join(lines)


# ── main ──────────────────────────────────────────────────────────────────────

def build_report(player_name: str, pdf: pd.DataFrame, personal: dict,
                 season: int = None, n_games: int = 10) -> str:
    lines = [
        rule(),
        f"  {player_name}  —  {pdf['team'].iloc[-1]}",
        rule(),
    ]
    lines.append(section_career_summary(pdf, personal))
    lines.append(section_season_averages(pdf))

    if season:
        lines.append(section_season_log(pdf, season))
    else:
        lines.append(section_recent_form(pdf, n_games))

    lines.append(section_career_highs(pdf))
    lines.append('\n' + rule())
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='AFL player career history report')
    parser.add_argument('player', help='Player name e.g. "Patrick Cripps"')
    parser.add_argument('--season', type=int, default=None,
                        help='Show full season game log for this year')
    parser.add_argument('--games', type=int, default=10,
                        help='Number of recent games to show (default 10)')
    parser.add_argument('--save', action='store_true',
                        help='Save report to reports/player_*.txt')
    parser.add_argument('--min-year', type=int, default=None,
                        help='Only include seasons from this year onwards')
    args = parser.parse_args()

    settings = Settings()
    pldf_path = settings.PROCESSED_VERSION_DIR / 'pldf_processed.parquet'

    if not pldf_path.exists():
        raise SystemExit(f"pldf_processed.parquet not found. Run `make process` first.")

    pldf = pd.read_parquet(pldf_path)
    player_name = find_player(pldf, args.player)

    pdf = pldf[pldf['player_name'] == player_name].copy()
    if args.min_year:
        pdf = pdf[pdf['year'] >= args.min_year]
    if pdf.empty:
        raise SystemExit(f"No data for '{player_name}' with current filters.")

    # Sort by rid for chronological order
    pdf = pdf.sort_values('rid').reset_index(drop=True)

    # Numeric coercion for key cols
    for col in ['disposals', 'goals', 'behinds', 'fantasy_score', 'kicks', 'marks',
                'handballs', 'tackles', 'fantasy6', 'disposal6']:
        if col in pdf.columns:
            pdf[col] = pd.to_numeric(pdf[col], errors='coerce').fillna(0)

    raw_dir = Path(__file__).parent.parent / 'data' / 'raw' / 'players'
    personal = load_personal_details(player_name, raw_dir)

    report = build_report(player_name, pdf, personal,
                          season=args.season, n_games=args.games)
    print(report)

    if args.save:
        reports_dir = Path(__file__).parent.parent / 'reports'
        reports_dir.mkdir(exist_ok=True)
        slug = player_name.lower().replace(' ', '_')
        fname = reports_dir / f"player_{slug}_{date.today()}.txt"
        fname.write_text(report)
        print(f"\nSaved to {fname}")


if __name__ == '__main__':
    main()
