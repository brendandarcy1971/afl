# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Core Pipeline
```bash
make all           # Complete pipeline: process → train
make process       # Process raw data into features (data/processed/v1/)
make train         # Train logistic regression model
make train-fast    # Train only (skip grid search and CV)
make validate      # Validate data processing only
make test          # Run all tests (pytest tests/)
make scrape        # Scrape new match and player data
```

### Predictions & Site
```bash
make scrape-fw                        # Scrape all played FW results (auto-increments until empty page)
make scrape-fw ROUND='Round 1'        # Scrape FootyWire results for a specific round only
make lineups                          # Scrape announced lineups (auto-detects round)
make lineups ROUND='Round 1'          # Scrape lineups for a specific round
make blog                             # Sync local markdown → WordPress; fetch WP → blog.json
make predict                          # make blog + generate next_round.json (auto round)
make predict ROUND='Round 1'          # Predict a specific round
make site                             # Alias for make predict
make results                          # Fill all season results into season_2026.json → deploy
make results RESULTS_ROUND='Round 1'  # Fill results for one round → deploy
make breakdown ROUND='Opening Round' MATCH='Sydney vs Carlton'  # Detailed match breakdown report
make deploy                           # make predict + npm build + rsync to Lightsail
make push                             # rsync existing build to Lightsail (no rebuild)
```

### Weekly Workflows

**After last game of the round:**
```bash
make scrape-fw       # scrape results + player stats + historical lineups → raw CSVs
make process         # rebuild parquets
make train-fast      # retrain model
make predict         # generate next round predictions
make results         # fill results into season_2026.json → deploy
```

**After lineup announcements (Thursday night, can repeat daily as teams announce):**
```bash
make lineups         # scrape announced squads → next_round_lineups.json
make predict         # regenerate predictions with actual lineups
make push            # deploy (no rebuild needed)
```

### Manual Scripts
```bash
python3 scripts/generate_web_data.py --round "Opening Round"   # Produce predictions_data.json + next_round.json
python3 scripts/generate_blog_data.py                          # Sync markdown → WP; fetch WP → blog.json
python3 scripts/generate_match_breakdown.py --round "Opening Round" --match "Sydney vs Carlton" --save
python3 scripts/scrape_lineups.py --round "Round 1"
python3 scripts/scrape_fw_match.py --round "Round 1"   # FW scraper (2026+)
python3 scripts/scrape_fw_match.py --mid 6037          # scrape one game by internal mid
python3 scripts/player_report.py "Patrick Cripps"      # player career history report
```

### Testing
```bash
pytest tests/unit/
pytest tests/integration/
pytest tests/unit/test_something.py  # Single test file
pytest --cov=src tests/
```

### Web Frontend
```bash
cd web && npm start    # Dev server (localhost:3000)
cd web && npm build    # Production build → web/build/
```

## Architecture Overview

AFL match prediction platform processing historical data from 1897–2025 (~682K player records, 15K+ matches).

### Data Flow

```
data/raw/{matches,players,lineups}/  →  Transformers  →  Feature Engineer  →  data/processed/v1/
                                                                                    ↓
                                              Training Pipeline  ←  xdf.parquet / ydf.parquet
                                                    ↓
                                            models/  (model.pkl + preprocessors)
                                                    ↓
                                         scripts/generate_web_data.py
                                                    ↓
                                         web/public/{predictions_data,next_round,blog}.json
```

### Key Directories

- `src/data_processing/transformers/` — Raw CSV → normalized data (match, player, lineup)
- `src/data_processing/feature_engineering/team_features.py` — Core feature logic (rolling averages, differentials, z-scores, travel metrics)
- `src/models/logistic_model.py` — Custom logistic regression (not sklearn); handles L1 reg, mini-batch GD, top-K sampling
- `src/models/` — Also contains experimental Bradley-Terry variants: `feature_derived_bt.py`, `time_variant_bt.py`, `stacked_ensemble.py`, `confidence_weighted_ensemble.py`
- `pipelines/` — Experimental training scripts for the BT/ensemble models above
- `scripts/utils/` — Reusable pipeline utilities (training, prediction, reporting, calibration, CV)
- `web/src/` — React 19 dashboard with tabs: NextRound, Historical, Statistics, Trends, Blog, About
- `blog/posts/` — Markdown posts with YAML frontmatter (source of truth for blog content)
- `reports/` — Match breakdown reports (generated by `make breakdown`)

### Configuration (`config/`)

- `settings.py` — All hyperparameters and paths. **Key values**: batch_size=512, max_iterations=5000, learning_rate=0.01, L1=0.01, confidence_percentile=0.2, rolling_window=20, min_year_filter=1995. All features are currently binned (quantile, 5 bins); `CONTINUOUS_FEATURES` is empty.
- `columns.py` — Feature lists: `FEATURE_CONTINUOUS`, `FEATURE_BINARY`, `FEATURE_ZSCORE`; also expected data schemas.
- `mappings.py` — Venue/team city mappings, travel rules, round type codes (EF/QF/SF/PF/GF).

### ID System

- **RID** (Round ID): sequential integer mapped from `year * 100 + round_num`. Last historical RID is ~3018.
- **MID** (Match ID): sequential integer mapped from `rid_c * 100 + game_num_within_round`. Last historical MID is ~6036. Training filters to MID > 300 for stability.
- **LID** (Lineup ID): unique per team lineup

All ID mappings stored as JSON in `data/processed/v1/`.

### 2026 Fixture

`data/raw/2026_fixture_adjusted.json` — full 2026 season fixture with real `rid` and `mid` values continuing sequentially from historical data (RIDs 3019–3043, MIDs 6037–6243). Use `RoundName` (e.g. `"Opening Round"`, `"Round 1"`) to look up rounds. Generated from `data/raw/2026_fixture.json` via a one-off script.

### 2026 Data Pipeline (FootyWire scraper)

Historical data (pre-2026) comes from `afltables.com` scraped into `data/raw/players/` and `data/raw/matches/`. For 2026 onwards, results are scraped from FootyWire match stats pages and appended to the **same raw CSV schema** so `make process` works unchanged.

- **FW MID formula**: `fw_mid = 11405 + (our_mid - 6037)` (our mid 6037 = FW mid 11405 = first 2026 game)
- Scraper fetches both basic tab (kicks/marks/goals/etc) and `?advv=Y` tab (CP/UP/CM/MI5/TOG%/etc), merges by player last name
- Appends to `data/raw/players/{last}_{first}_*_performance_details.csv` and `data/raw/matches/matches_2026.csv`
- `Opening Round` maps to round=0 via `non_numeric_map` in `config/mappings.py`
- Snapshots of pre-2026 parquets: `data/processed/v1/pldf_processed_2025_snapshot.parquet`, `mdf_processed_2025_snapshot.parquet`

**Post-round workflow:**
```bash
make scrape-fw ROUND='Round 1'   # scrape FW results
make process                      # rebuild parquets (now includes 2026)
make train-fast                   # retrain
make predict ROUND='Round 2'      # predict next round
```

### Feature Engineering

`TeamFeatureEngineer` produces team-level features by:
1. Aggregating player rolling averages (fantasy scores, disposals, etc.) with exponential decay (α=0.9)
2. Computing recent form: wins, margins, scoring shots over last N games
3. Creating `net_*` differentials (home minus away)
4. Binary flags: travel, inexperience penalties (games < 50)
5. `net_advantage_count`: count of features favouring the home team

**Lineup fallback**: When `next_round_lineups.json` has no data for a team, the pipeline uses whoever played in that team's most recent recorded match (typically last week's 22). This is less accurate than the announced lineup — run `make lineups` after Thursday night selections.

### Training Pipeline

1. Load `xdf.parquet` + `ydf.parquet`
2. Filter MID > 300
3. Mean imputation → scale continuous features → quantile-bin + one-hot encode categoricals
4. 80/20 stratified train/test split
5. Isotonic regression calibration (configurable; `ENABLE_CALIBRATION = True`)
6. Save `model.pkl`, imputer, scaler, OHE, and metrics to `models/`

---

## Deployment Architecture

### Production: footyscience.com

```
React app (web/)  →  npm build  →  web/build/
                                        ↓
                          rsync via SSH → AWS Lightsail (bitnami@13.55.191.244)
                                        ↓
                                /opt/bitnami/react-app   (serves footyscience.com)
```

- Server: AWS Lightsail, Bitnami LAMP stack
- SSH key: `~/.ssh/lightsail.pem`
- Deploy command: `make deploy` (builds + syncs) or `make push` (syncs existing build only)
- DNS managed via Lightsail; domain footyscience.com registered separately

### Blog: WordPress CMS on Lightsail

WordPress runs on the same Lightsail instance at `cms.footyscience.com` (path `/wp-admin`).

```
blog/posts/*.md  →  scripts/generate_blog_data.py  →  WordPress REST API (create/update posts)
                                                              ↓
                                                    Fetch all published posts
                                                              ↓
                                                    web/public/blog.json
                                                              ↓
                                                    web/src/components/Blog.js  (React tab)
```

**How `make blog` works:**
1. `sync_local_posts()` — reads each `.md` file in `blog/posts/`, parses YAML frontmatter, converts body to HTML, and POSTs to the WP REST API. Creates the post if slug doesn't exist; updates it if content has changed; skips if unchanged.
2. `fetch_posts()` — pulls all published posts from WP REST API and writes `web/public/blog.json` for the React frontend.

**Blog post format** (`blog/posts/YYYY-MM-DD-slug.md`):
```markdown
---
title: "Opening Round Preview"
date: 2026-03-05
tags: [Tips, Analysis]
excerpt: "Short teaser shown in post list..."
---

Full post content in **Markdown**.
```

**WordPress credentials** — stored in `.env` (never commit):
```
WP_BASE_URL=http://3.107.50.181
WP_USER=your_wp_username
WP_PASSWORD=your_wp_application_password
```
`WP_PASSWORD` should be a WordPress Application Password (generated in WP Admin → Users → Application Passwords), not the login password. **Delete `web/wp/x.txt`** — it contains a plaintext password and must not be committed.

### Blog React Component

`web/src/components/Blog.js` fetches `/blog.json` on mount and renders:
- Tag filter bar (All / Tips / Analysis / Model / etc.)
- Post list filtered by active tag
- Click post header → expands inline rendered HTML content

### Google Analytics

Tag `G-9XMNEE4MV5` is embedded in the React app (`web/public/index.html`). Account: footy.science@gmail.com. View traffic at analytics.google.com.

---

### Adding New Features

1. Add calculation in `src/data_processing/feature_engineering/team_features.py`
2. Register in `config/columns.py` (`FEATURE_CONTINUOUS` or `FEATURE_BINARY`)
3. Configure binning/scaling in `config/settings.py`
4. Increment `CURRENT_VERSION` in `config/settings.py`
5. `make process && make train`
