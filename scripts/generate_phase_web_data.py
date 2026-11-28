"""Generate Phase NN predictions for web dashboard.

Outputs JSON with per-match: win probability, predicted margin ± sigma,
phase scores per team, and top-5 player attributions per side.

Usage:
    python3 scripts/generate_phase_web_data.py --round "Round 6"
    python3 scripts/generate_phase_web_data.py --season 2026
"""

import os
import sys
import json
import joblib
import argparse
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Any

sys.path.append(str(Path(__file__).parent.parent))

from config import Settings
from config.columns import PHASE_FEATURES
from scripts.fixture_paths import resolve_fixture_path, resolve_fixture_year, resolve_public_data_path
from src.models.phase_nn import PhaseNN
from src.utils.data_loaders import DataLoader
from src.utils.feature_preparation import FeaturePreparator
from src.data_processing.feature_engineering.team_features import TeamFeatureEngineer


PHASE_LABELS = {
    'contest':  'Contest',
    'territory': 'Territory',
    'chance':   'Chance Creation',
    'finish':   'Finishing',
    'context':  'Context / Form',
}

PHASE_FEATURE_LABELS = {
    'net_disposal6':         'disposal rate',
    'net_ed6':               'disposal efficiency',
    'net_to6':               'ball use (inv.)',
    'net_cp6':               'contested possessions',
    'net_cl6':               'clearances',
    'net_mg6':               'metres gained',
    'net_i50_6':             'inside 50s',
    'net_r50_6':             'rebound 50s',
    'net_si6':               'score involvements',
    'net_team_more_shots':   'scoring shots',
    'net_team_shot_margin':  'shot margin',
    'net_team_margin':       'average margin',
    'net_fantasy6':          'fantasy scoring',
    'net_team_won':          'recent wins',
    'net_inexperience':      'experience',
    'away_team_travel':      'travel',
    'net_advantage_count':   'overall advantage',
}

# Features that are aggregated at team level — same value for every player on the team.
# Gradient from these features is real but cannot be attributed to any individual.
TEAM_LEVEL_FEATURES = {
    'net_team_won',
    'net_team_margin',
    'net_team_more_shots',
    'net_team_shot_margin',
    'net_advantage_count',
    'away_team_travel',
    'net_inexperience',   # squad-wide average, not individual
}


class PhaseWebDataGenerator:

    def __init__(self):
        self.settings = Settings()
        self.quiet = os.environ.get('AFL_QUIET', '').lower() in {'1', 'true', 'yes', 'on'}
        self.v2_dir = self.settings.PHASE_MODEL_DIR
        self.model: Optional[PhaseNN] = None
        self.calibrator = None
        self.scaler = None
        self.imputer = None
        self.feature_cols: List[str] = []
        self.phase_indices: Dict[str, List[int]] = {}
        self.margin_mean: float = 0.0
        self.margin_std: float = 1.0
        self._load_artifacts()

    def _load_artifacts(self):
        checkpoint = torch.load(self.v2_dir / 'phase_model.pt', map_location='cpu', weights_only=False)

        self.feature_cols = checkpoint['feature_cols']
        self.phase_indices = {k: v for k, v in checkpoint['phase_feature_indices'].items()}
        self.margin_mean = checkpoint.get('margin_mean', 0.0)
        self.margin_std = checkpoint.get('margin_std', 1.0)

        self.model = PhaseNN(
            phase_feature_indices=self.phase_indices,
            hidden_dim=checkpoint['hidden_dim'],
            dropout=checkpoint.get('dropout', 0.1),
            n_layers=checkpoint.get('n_layers', 2),
            fusion_dim=checkpoint.get('fusion_dim', 16),
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

        self.imputer = joblib.load(self.v2_dir / 'imputer.pkl')
        self.scaler = joblib.load(self.v2_dir / 'scaler.pkl')

        calib_path = self.v2_dir / f"calibrator_{self.settings.CALIBRATION_METHOD}.pkl"
        self.calibrator = joblib.load(calib_path) if calib_path.exists() else None

        if not self.quiet:
            print(f"Loaded Phase NN: {len(self.feature_cols)} features, "
                  f"{len(self.phase_indices)} phases")

    def _prepare_X(self, features_df: pd.DataFrame) -> np.ndarray:
        """Run feature df through the v2 NN preprocessor (impute + scale, no binning)."""
        # Use the imputer's own feature list so this path is independent of the global
        # FEATURE_CONTINUOUS config (which tracks the logistic regression model's features).
        imputer_cols = list(self.imputer.feature_names_in_)
        df_for_imputer = features_df.reindex(columns=imputer_cols, fill_value=0.0)

        # Keep a DataFrame at the scaler boundary so sklearn sees the fitted feature names.
        # Passing a raw ndarray here triggers the warning: "X does not have valid feature names, 
        # but StandardScaler was fitted with feature names".
        imputed_df = pd.DataFrame(
            self.imputer.transform(df_for_imputer),
            columns=imputer_cols,
            index=features_df.index,
        )
        scaled_df = pd.DataFrame(
            self.scaler.transform(imputed_df),
            columns=imputer_cols,
            index=features_df.index,
        )
        X = scaled_df.reindex(columns=self.feature_cols, fill_value=0.0)
        return X.values.astype(np.float32)

    def _predict_match(self, X_row: np.ndarray):
        """Return (win_prob, margin_pts, sigma_pts, phase_scores_dict)."""
        x1 = X_row.reshape(1, -1)
        wp, m_norm, s_norm = self.model.predict_proba(x1), None, None
        m_arr, s_arr = self.model.predict_margin_sigma(x1)
        margin_pts = float(m_arr[0]) * self.margin_std + self.margin_mean
        sigma_pts  = float(s_arr[0]) * self.margin_std

        uncalib_prob = float(wp[0])
        if self.calibrator is not None:
            if hasattr(self.calibrator, 'predict_proba'):
                win_prob = float(self.calibrator.predict_proba(
                    np.array([[uncalib_prob]])
                )[0, 1])
            else:
                win_prob = float(self.calibrator.predict(np.array([uncalib_prob]))[0])
        else:
            win_prob = uncalib_prob

        phase_scores = self.model.phase_scores_numpy(x1)  # {phase: (1,) array}
        phase_scores = {k: float(v[0]) for k, v in phase_scores.items()}

        return win_prob, margin_pts, sigma_pts, phase_scores

    def _player_attributions(
        self,
        X_row: np.ndarray,
        home_players: List[Dict],
        away_players: List[Dict],
        top_n: int = 5,
    ) -> Dict[str, List[Dict]]:
        """
        Gradient-based player attribution per phase.

        For each phase, compute d(phase_score)/d(X). The features in that phase's
        subnet are a subset of X. We apportion gradient to each player proportionally
        to their individual contribution to the rolled-up team stat.

        Returns: {'home': [...], 'away': [...]}  each sorted by total impact desc.
        """
        x1 = X_row.reshape(1, -1)
        gradients = self.model.player_phase_gradients(x1)  # {phase: (n_features,)}

        def attribute_team(players, sign):
            """sign=+1 for home (features are home-minus-away), -1 for away."""
            player_scores = {}
            for p in players:
                name = p.get('name', 'Unknown')
                player_scores[name] = {
                    'name': name,
                    'phase_impact': {ph: 0.0 for ph in PHASE_FEATURES},
                    'total_impact': 0.0,
                }

            for phase, feat_names in PHASE_FEATURES.items():
                grad = gradients.get(phase, np.zeros(len(self.feature_cols)))
                for fname in feat_names:
                    if fname not in self.feature_cols:
                        continue

                    # Skip team-level features — they cannot be attributed to individuals
                    if fname in TEAM_LEVEL_FEATURES:
                        continue

                    fidx = self.feature_cols.index(fname)
                    g = grad[fidx]
                    x_val = float(X_row[fidx])

                    # Importance = |gradient * feature_value| — sensitivity at this point
                    importance = abs(g * x_val)

                    # Map net feature name to per-player stat column
                    raw_col = fname.replace('net_', '')  # e.g. net_disposal6 → disposal6

                    total_abs = sum(
                        abs(p.get(raw_col, 0.0) or 0.0) for p in players
                    )
                    if total_abs == 0:
                        # All players zero for this stat — distribute equally
                        share = importance / max(len(players), 1)
                        for p in players:
                            player_scores[p['name']]['phase_impact'][phase] += share * sign
                    else:
                        for p in players:
                            pval = abs(p.get(raw_col, 0.0) or 0.0)
                            share = importance * (pval / total_abs)
                            player_scores[p['name']]['phase_impact'][phase] += share * sign

            # Total impact = sum of absolute phase impacts
            for pdata in player_scores.values():
                pdata['total_impact'] = sum(abs(v) for v in pdata['phase_impact'].values())

            sorted_players = sorted(
                player_scores.values(),
                key=lambda x: x['total_impact'],
                reverse=True,
            )[:top_n]

            # Round for JSON
            for p in sorted_players:
                p['total_impact'] = round(p['total_impact'], 4)
                p['phase_impact'] = {
                    ph: round(v, 4) for ph, v in p['phase_impact'].items()
                }
            return sorted_players

        home_attr = attribute_team(home_players, sign=1)
        away_attr = attribute_team(away_players, sign=-1)
        return {'home': home_attr, 'away': away_attr}

    def _load_player_stats_for_match(
        self, home_team: str, away_team: str, target_round: int
    ) -> Dict[str, List[Dict]]:
        """Load most-recent individual player rolling stats for both teams."""
        pldf_path = self.settings.PROCESSED_VERSION_DIR / 'pldf_processed.parquet'
        pldf = pd.read_parquet(pldf_path)

        stat_cols = ['fantasy6', 'disposal6', 'mg6', 'si6', 'to6', 'ed6',
                     'cp6', 'cl6', 'i50_6', 'r50_6']
        available = [c for c in stat_cols if c in pldf.columns]

        result = {}
        for team, key in [(home_team, 'home'), (away_team, 'away')]:
            team_df = pldf[(pldf['team'] == team) & (pldf['rid'] < target_round)].copy()
            if team_df.empty:
                result[key] = []
                continue
            latest_rid = team_df['rid'].max()
            latest = team_df[team_df['rid'] == latest_rid].copy()
            players = []
            for _, row in latest.iterrows():
                p = {'name': row.get('player_name', row.get('full_name', row.get('last_name', 'Unknown')))}
                for col in available:
                    p[col] = float(row[col]) if pd.notna(row.get(col)) else 0.0
                players.append(p)
            result[key] = players

        return result

    def generate_predictions_df(self) -> pd.DataFrame:
        """Generate a predictions DataFrame for all historical matches using Phase NN.

        Returns a DataFrame with columns: mid, y_true, y_pred, y_prob, split
        matching the format of PredictionCache so generate_web_data.py can use it
        for the Statistics page.
        """
        from sklearn.model_selection import train_test_split as _split

        data_loader = DataLoader(settings=self.settings)
        data = data_loader.load_processed_data(include=['xdf', 'ydf'], verbose=False)
        xdf = data['xdf']
        ydf = data['ydf']

        xdf = xdf[xdf['mid'] > 300].copy()
        ydf = ydf[ydf['mid'] > 300].copy()
        merged = xdf.merge(ydf[['mid', 'home_team_won']], on='mid', how='inner')
        xdf = merged.drop('home_team_won', axis=1).reset_index(drop=True)
        ydf = merged[['mid', 'home_team_won']].reset_index(drop=True)

        X = self._prepare_X(xdf)
        y_array = ydf['home_team_won'].fillna(False).astype(int).values

        # Reproduce the same train/test split used during training
        indices = np.arange(len(X))
        _, idx_test = _split(
            indices,
            test_size=self.settings.TEST_SIZE,
            stratify=y_array,
            random_state=self.settings.RANDOM_STATE,
        )

        y_prob = self.model.predict_proba(X)
        if self.calibrator is not None:
            if hasattr(self.calibrator, 'predict_proba'):
                y_prob = self.calibrator.predict_proba(y_prob.reshape(-1, 1))[:, 1]
            else:
                y_prob = self.calibrator.predict(y_prob)

        y_pred = (y_prob >= 0.5).astype(int)

        split = ['train'] * len(xdf)
        for idx in idx_test:
            split[idx] = 'test'

        return pd.DataFrame({
            'mid': xdf['mid'].values,
            'y_true': y_array,
            'y_pred': y_pred,
            'y_prob': y_prob,
            'split': split,
        })

    def predict_round(self, round_name: str) -> Dict[str, Any]:
        """Generate Phase NN predictions for a single round."""
        print(f"\n=== Phase NN Predictions: {round_name} ===\n")

        fixture_path = resolve_fixture_path()
        with open(fixture_path) as f:
            all_matches = json.load(f)

        round_matches = [m for m in all_matches if m['RoundName'] == round_name]
        if not round_matches:
            available = sorted({m['RoundName'] for m in all_matches})
            raise ValueError(f"Round '{round_name}' not found. Available: {', '.join(available)}")

        rid = round_matches[0]['rid']
        matches = [(m['HomeTeam'], m['AwayTeam'], m['Location']) for m in round_matches]

        feature_engineer = TeamFeatureEngineer()
        feature_engineer._prediction_round_name = round_name
        features_df = feature_engineer.engineer_prediction_features(
            target_round=rid,
            suggested_matches=matches,
            save=False,
        )

        if features_df.empty:
            raise RuntimeError("Feature engineering returned empty dataframe")

        X = self._prepare_X(features_df)
        matches_data = []

        for i, match_fixture in enumerate(round_matches):
            X_row = X[i]
            home_team = match_fixture['HomeTeam']
            away_team = match_fixture['AwayTeam']

            win_prob, margin_pts, sigma_pts, phase_scores = self._predict_match(X_row)

            confidence = max(win_prob, 1 - win_prob)
            predicted_winner = home_team if win_prob >= 0.5 else away_team
            confidence_level = 'high' if confidence >= 0.7 else ('medium' if confidence >= 0.6 else 'low')

            # Phase scores: positive = home advantage, negative = away advantage
            phase_display = []
            for ph in PhaseNN.PHASE_NAMES:
                score = phase_scores.get(ph, 0.0)
                phase_display.append({
                    'phase': ph,
                    'label': PHASE_LABELS.get(ph, ph),
                    'score': round(score, 4),
                    'home_advantage': score > 0,
                })

            # Player attributions
            player_stats = self._load_player_stats_for_match(home_team, away_team, rid)
            attributions = self._player_attributions(
                X_row,
                player_stats.get('home', []),
                player_stats.get('away', []),
            )

            matches_data.append({
                'mid': match_fixture['mid'],
                'home_team': home_team,
                'away_team': away_team,
                'venue': match_fixture['Location'],
                'prediction': {
                    'home_win_prob': round(win_prob, 3),
                    'away_win_prob': round(1 - win_prob, 3),
                    'predicted_winner': predicted_winner,
                    'confidence': confidence_level,
                    'margin_pts': round(margin_pts, 1),
                    'sigma_pts': round(abs(sigma_pts), 1),
                    'phase_scores': phase_display,
                    'players': attributions,
                },
                'result': None,
            })

        home_wins = sum(1 for m in matches_data if m['prediction']['predicted_winner'] == m['home_team'])

        return {
            'rid': rid,
            'round_name': round_name,
            'year': resolve_fixture_year(),
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'model': 'phase_nn',
            'matches': matches_data,
            'summary': {
                'total': len(matches_data),
                'home_wins': home_wins,
                'away_wins': len(matches_data) - home_wins,
                'avg_confidence': round(
                    sum(max(m['prediction']['home_win_prob'], m['prediction']['away_win_prob'])
                        for m in matches_data) / len(matches_data) * 100, 1
                ),
            },
        }

    def predict_season(self, year: int | None = None) -> Dict[str, Any]:
        """Generate Phase NN predictions for every round in a season."""
        year = resolve_fixture_year(year)
        print(f"\n=== Phase NN Season {year} Predictions ===\n")

        fixture_path = resolve_fixture_path(year)
        with open(fixture_path) as f:
            all_matches = json.load(f)

        round_names = list(dict.fromkeys(m['RoundName'] for m in all_matches))
        print(f"Found {len(round_names)} rounds")

        rounds = []
        for rname in round_names:
            try:
                rd = self.predict_round(rname)
                rounds.append(rd)
                print(f"  {rname}: {len(rd['matches'])} matches")
            except Exception as e:
                print(f"  {rname}: SKIPPED — {e}")

        return {
            'season': year,
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'model': 'phase_nn',
            'rounds': rounds,
        }


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def merge_existing_phase_season_data(existing_season: Optional[Dict[str, Any]], generated_data: Dict[str, Any], target_year: int) -> tuple[Dict[str, Any], int]:
    """Preserve only same-year frozen rounds from an existing phase-season file.

    If the existing file belongs to a different season, it is treated as stale and
    discarded so 2026 historical results cannot block the fresh 2027 season output.
    """
    if not isinstance(existing_season, dict):
        return generated_data, 0

    existing_year = existing_season.get('season')
    if existing_year is not None and int(existing_year) != int(target_year):
        print(f"  Resetting stale phase season file from season {existing_year} to {target_year}")
        return generated_data, 0

    frozen_by_round = {}
    for round_data in existing_season.get('rounds', []):
        round_name = round_data.get('round_name')
        if not round_name:
            continue
        round_year = round_data.get('year')
        if round_year is not None and int(round_year) != int(target_year):
            continue
        if any(m.get('result') is not None for m in round_data.get('matches', [])):
            frozen_by_round[round_name] = round_data

    preserved = 0
    for i, rd in enumerate(generated_data.get('rounds', [])):
        ex = frozen_by_round.get(rd.get('round_name'))
        if ex:
            generated_data['rounds'][i] = ex
            preserved += 1
    return generated_data, preserved


def main():
    parser = argparse.ArgumentParser(description='Generate Phase NN web data')
    parser.add_argument('--round', default=None, help='Round name, e.g. "Round 6"')
    parser.add_argument('--season', type=int, default=None, help='Season year, e.g. 2026')
    args = parser.parse_args()

    if args.round is None and args.season is None:
        parser.error('Provide --round or --season')

    gen = PhaseWebDataGenerator()
    web_dir = Path(__file__).parent.parent / 'web' / 'public'

    if args.round:
        data = gen.predict_round(args.round)
        out = web_dir / 'phase_next_round.json'
        # Before overwriting, freeze any existing prediction for a different round
        from scripts.update_season_results import _freeze_phase
        phase_season_path = resolve_public_data_path('phase_season', resolve_fixture_year())
        if out.exists():
            try:
                with open(out) as _f:
                    _existing = json.load(_f)
                if _existing.get('round_name') != args.round:
                    _freeze_phase(phase_season_path, out)
            except Exception:
                pass
        with open(out, 'w') as f:
            json.dump(data, f, indent=2, cls=_NumpyEncoder)
        print(f"\nSaved → {out}")
        print(f"  {len(data['matches'])} matches, avg confidence {data['summary']['avg_confidence']}%")

    if args.season:
        data = gen.predict_season(args.season)
        out = resolve_public_data_path('phase_season', args.season)

        # Freeze guard: any round in the existing file that already has results
        # filled in represents tips that were locked in at the time. Preserve
        # both the predictions and the results for those rounds — but only when
        # the existing file is for the same season year. A stale historical file
        # (e.g. 2026) must never overwrite a forward-prediction 2027 season file.
        if out.exists():
            try:
                with open(out) as _f:
                    existing_season = json.load(_f)
                data, preserved = merge_existing_phase_season_data(existing_season, data, args.season)
                if preserved:
                    print(f"  Preserved {preserved} frozen round(s) with results from the same season")
            except Exception as e:
                print(f"  ⚠ Could not preserve existing rounds: {e}")

        with open(out, 'w') as f:
            json.dump(data, f, indent=2, cls=_NumpyEncoder)
        print(f"\nSaved → {out}")
        print(f"  {len(data['rounds'])} rounds")


if __name__ == '__main__':
    main()
