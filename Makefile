.PHONY: help setup scrape scrape-fw update process process-base process-features merge-fw train train-logistic train-fast train-phase train-phase-fast train-phase-v12 train-phase-v2 train-phase-v3 train-phase-v4 train-phase-v5 predict-phase predict-phase-season clean test all report report-phase report-phase-v12 report-phase-v2 report-phase-v3 report-phase-v4 report-phase-v5 report-headline report-headline-all report-headline-v2-v3 report-headline-v2-v4 report-headline-v4-v5 retrain-phase retrain-phase-v4 retrain-phase-all-variants tune-phase run-phase-cc-experiment run-phase-feature-exploration site predict blog lineups breakdown predict-round predict-deep predict-compare deploy push results rankings ssh-bitnami dataset-report dataset-report-raw dataset-report-processed dataset-report-features dataset-report-compile health-pi cleanup-stale preflight-pi process-safe train-safe update-safe all-safe update-predict build-2027-website

PYTHON ?= /workspace/.venv-1/bin/python
ROUND ?= $(shell $(PYTHON) scripts/next_round_name.py)
QUIET ?= 0
LOG_DIR ?= reports/dataset_quality/logs
DATASET_REPORT_RUN_ID := $(shell date +%Y%m%d-%H%M%S)
DATASET_REPORT_LOG ?= $(LOG_DIR)/dataset_report_$(DATASET_REPORT_RUN_ID).log
LIGHTSAIL_HOST ?= bitnami@13.55.191.244
LIGHTSAIL_KEY ?= /workspace/afl/LightsailDefaultKey-ap-southeast-2.pem

help:
	@echo "AFL Data Analysis - Available commands:"
	@echo "  make setup          - Install dependencies and create directories"
	@echo "  make ssh-bitnami    - SSH into the Lightsail Bitnami WordPress instance"
	@echo "  make scrape         - Scrape new data from AFL website"
	@echo "  make process        - Process raw data into features"
	@echo "  make process-base   - Run Steps 1-3c only (raw -> processed intermediates)"
	@echo "  make process-features - Regenerate xdf only from processed intermediates"
	@echo "  make train          - End-to-end train for logistic + Phase NN models"
	@echo "  make train-fast     - Train only (skip grid search and CV)"
	@echo "  make update         - Fetch all played results + next round lineups (updates raw CSVs only)"
	@echo "  make scrape-fw      - Scrape all played FW results (auto-increments until empty page)"
	@echo "  make scrape-fw ROUND='Round 1' - Scrape FW results for a specific round only"
	@echo "  make lineups        - Scrape announced lineups from FootyWire (auto round)"
	@echo "  make lineups ROUND='Round 1' - Scrape lineups for a specific round"
	@echo "  make predict        - Build blog + predict next round (auto-detected)"
	@echo "  make predict ROUND='Round 1' - Predict a specific round"
	@echo "  make blog           - Build blog.json from blog/posts/*.md"
	@echo "  make site           - Alias for make predict"
	@echo "  make test           - Run tests"
	@echo "  make validate       - Validate data processing only"
	@echo "  make clean          - Clean processed data"
	@echo "  make all            - Run complete pipeline"
	@echo "  make report         - Generate detailed model report (logistic, report-only)"
	@echo "  make dataset-report - Run staged dataset quality checks with progress output"
	@echo "  make dataset-report-raw - Raw file inventory summary"
	@echo "  make dataset-report-processed - Processed parquet summary"
	@echo "  make dataset-report-features - Feature integrity checks"
	@echo "  make dataset-report-compile - Build final markdown report"
	@echo "  make health-pi      - Show CPU/memory/swap and top processes (Pi health check)"
	@echo "  make cleanup-stale  - Kill common stale Python jobs from interrupted runs"
	@echo "  make process-safe   - Pi preflight + data processing"
	@echo "  make train-safe     - Pi preflight + fast training"
	@echo "  make update-safe    - Cleanup stale jobs + Pi preflight + update scrape"
	@echo "  make all-safe       - Cleanup stale jobs + Pi preflight + process + train-fast"
	@echo "  make report-only    - Alias for regenerate the logistic report from existing model"
	@echo "  make report-phase   - Generate Phase NN model report for the default baseline"
	@echo "  make train-phase-v12 - Train Phase NN v12 (current default six-phase baseline)"
	@echo "  make train-phase-v2 - Train Phase NN v2 (legacy features, no interaction)"
	@echo "  make train-phase-v3 - Train Phase NN v3 (legacy features, interaction active)"
	@echo "  make train-phase-v4 - Train Phase NN into data/processed/v4"
	@echo "  make train-phase-v5 - Train Phase NN v5 (new routed features, interaction active)"
	@echo "  make report-phase-v12 - Generate Phase NN v12 model report"
	@echo "  make report-phase-v2 - Generate Phase NN v2 model report"
	@echo "  make report-phase-v3 - Generate Phase NN v3 model report"
	@echo "  make report-phase-v4 - Generate Phase NN v4 model report"
	@echo "  make report-phase-v5 - Generate Phase NN v5 model report"
	@echo "  make report-headline-v2-v3 - Headline compare v2 baseline vs v3 candidate"
	@echo "  make report-headline-v2-v4 - Headline compare v2 baseline vs v4 candidate"
	@echo "  make report-headline-v4-v5 - Headline compare v4 baseline vs v5 candidate"
	@echo "  make report-headline-all - Single headline table for Logistic v1 + Phase v2/v3/v4/v5"
	@echo "  make run-phase-cc-experiment - Run baseline vs chance/context interaction experiment and write comparison report"
	@echo "  make run-phase-feature-exploration - Run Gate 2 feature family screening and add-on exploration report"
	@echo "  make report-headline - Generate one-page model headline summary table"
	@echo "  make retrain-phase  - Retrain Phase NN (no CV) + generate report"
	@echo "  make retrain-phase-v4 - Retrain Phase NN v4 (no CV) + report + headline"
	@echo "  make retrain-phase-all-variants - Retrain and report v2/v3/v4/v5 in isolated version dirs"
	@echo "  make breakdown ROUND='Opening Round' MATCH='Sydney vs Carlton' - Detailed match breakdown"
	@echo "  make results                 - Update all season results → deploy"
	@echo "  make results RESULTS_ROUND='Opening Round' - Update one round → deploy"
	@echo "  make update-predict ROUND='Round 8' - Refresh current season, backfill previous round, predict next round"
	@echo "  make build-2027-website QUIET=1 - Generate all forward 2027 round predictions quietly and refresh the ladder"
	@echo "  make build-2027-website-quiet - Convenience alias for the quiet 2027 build"
	@echo "  make deploy         - Build + deploy to footyscience.com"

setup:
	pip install -r requirements.txt
	$(PYTHON) -c "from config import Settings; Settings.ensure_directories()"

scrape:
	$(PYTHON) scripts/run_scraper.py --scrape_matches --scrape_players

process:
	@echo "Starting data processing with live stdout (unbuffered)..."
	PYTHONUNBUFFERED=1 $(PYTHON) -u scripts/process_data.py

process-base:
	@echo "Starting base data processing steps 1-3c..."
	PYTHONUNBUFFERED=1 $(PYTHON) -u scripts/process_data.py --base-only

process-features:
	@echo "Regenerating feature matrix only (Step 4)..."
	PYTHONUNBUFFERED=1 $(PYTHON) -u scripts/process_data.py --features-only

health-pi:
	@echo "=== System health ==="
	@date
	@echo "\n[Memory + swap]"
	@free -h
	@echo "\n[Swap devices]"
	@swapon --show || true
	@echo "\n[Top CPU processes]"
	@ps -eo pid,ppid,%cpu,%mem,etime,cmd --sort=-%cpu | head -n 15

cleanup-stale:
	@echo "Killing common stale Python jobs from interrupted runs..."
	@pkill -f "scripts/scrape_fw_match.py" || true
	@pkill -f "scripts/process_data.py" || true
	@pkill -f "scripts/utils/training_pipeline.py" || true
	@pkill -f "pipelines/train_phase_nn.py" || true
	@pkill -f "pytest" || true
	@echo "Done."

preflight-pi: health-pi
	@echo "Preflight complete."

process-safe: preflight-pi process

train-safe: preflight-pi train-fast

update-safe: cleanup-stale preflight-pi update

all-safe: cleanup-stale preflight-pi process train-fast
	@echo "Safe pipeline complete."

merge-fw:
	python3 scripts/merge_fw_raw.py --write

train-logistic:
	$(PYTHON) scripts/utils/training_pipeline.py

train:
	@echo "[train] 1/5 Logistic model training (grid search + CV)..."
	$(MAKE) train-logistic
	@echo "[train] 2/5 Logistic model report..."
	$(PYTHON) scripts/report.py --reports-only
	@echo "[train] 3/5 Phase NN model training..."
	$(PYTHON) pipelines/train_phase_nn.py
	@echo "[train] 4/5 Phase NN model report..."
	$(PYTHON) scripts/phase_model_report.py --save
	@echo "[train] 5/5 Combined model headline summary..."
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary.md
	@echo "[train] complete: logistic + Phase NN workflows finished"

train-fast:
	$(PYTHON) scripts/utils/training_pipeline.py --no-grid-search --no-cv

train-phase:
	$(PYTHON) pipelines/train_phase_nn.py

train-phase-fast:
	$(PYTHON) pipelines/train_phase_nn.py --no-cv

train-phase-v12:
	PHASE_MODEL_VERSION=v12 $(PYTHON) pipelines/train_phase_nn.py --phase-feature-profile context_momentum_meld

train-phase-v4:
	PHASE_MODEL_VERSION=v4 $(PYTHON) pipelines/train_phase_nn.py --phase-feature-profile new

train-phase-v2:
	PHASE_MODEL_VERSION=v2 $(PYTHON) pipelines/train_phase_nn.py --phase-feature-profile legacy

train-phase-v3:
	PHASE_MODEL_VERSION=v3 $(PYTHON) pipelines/train_phase_nn.py --phase-feature-profile legacy --use-cc-interaction --interaction-baseline-version v2

train-phase-v5:
	PHASE_MODEL_VERSION=v5 $(PYTHON) pipelines/train_phase_nn.py --phase-feature-profile new --use-cc-interaction --interaction-baseline-version v4

predict-phase:
	@echo "Generating Phase NN predictions for: $(ROUND)"
	$(PYTHON) scripts/generate_phase_web_data.py --round "$(ROUND)"

predict-phase-season:
	@echo "Generating Phase NN predictions for full 2026 season..."
	$(PYTHON) scripts/generate_phase_web_data.py --season 2026

test:
	python -m pytest tests/

clean:
	rm -rf data/processed/v1/*
	@echo "Cleaned processed data"

all: setup process train
	@echo "Complete pipeline finished!"

scrape-fw:
ifeq ($(origin ROUND),command line)
	@echo "Scraping FootyWire results for: $(ROUND)"
	python3 scripts/scrape_fw_match.py --round "$(ROUND)"
else
	@echo "Scraping all played FootyWire results (auto-increment)..."
	python3 scripts/scrape_fw_match.py --update
endif

update:
	@echo "Fetching all played results..."
	python3 scripts/scrape_fw_match.py --update
	@echo "Fetching next round lineups: $(ROUND)"
	python3 scripts/scrape_lineups.py --round "$(ROUND)"
	@echo "Done. Run 'make process && make train-fast && make predict' to rebuild."

lineups:
	@echo "Scraping lineups for: $(ROUND)"
	python3 scripts/scrape_lineups.py --round "$(ROUND)"

blog:
	@echo "Building blog..."
	python3 scripts/generate_blog_data.py

predict:
	@echo "Predicting next round: $(ROUND)"
	python3 scripts/generate_web_data.py --round "$(ROUND)"
	@echo "Generating Phase NN predictions for: $(ROUND)"
	python3 scripts/generate_phase_web_data.py --round "$(ROUND)"
	@echo "Generating Phase NN season predictions..."
	python3 scripts/generate_phase_web_data.py --season 2026

# Refresh the current season only, then backfill the previous round and predict the next one.
# Usage: make update-predict ROUND='Round 8'
update-predict:
	@PREDICT_ROUND="$(ROUND)"; \
	if [ -z "$$PREDICT_ROUND" ]; then PREDICT_ROUND="$$( $(PYTHON) scripts/next_round_name.py )"; fi; \
	CURRENT_YEAR="$$( $(PYTHON) -c 'from scripts.fixture_paths import resolve_fixture_year; print(resolve_fixture_year())' )"; \
	PREV_ROUND="$$( $(PYTHON) -c 'import json, sys; from pathlib import Path; from scripts.fixture_paths import resolve_fixture_year; target_round = sys.argv[1]; season_path = Path("web/public") / f"season_{resolve_fixture_year()}.json"; rounds=[]; \
if season_path.exists(): \
    with open(season_path) as f: \
        rounds = json.load(f).get("rounds", []); \
for i, r in enumerate(rounds): \
    if r.get("round_name") == target_round: \
        print(rounds[i-1]["round_name"] if i > 0 else target_round); raise SystemExit; \
if rounds: \
    print(rounds[-1]["round_name"]); \
else: \
    print(target_round)' "$$PREDICT_ROUND" )"; \
	echo "Refreshing current-season data for year: $$CURRENT_YEAR"; \
	echo "Predicting round: $$PREDICT_ROUND"; \
	echo "Backfilling previous round: $$PREV_ROUND"; \
	$(PYTHON) scripts/run_scraper.py --scrape_matches --scrape_players --start_year "$$CURRENT_YEAR" --end_year "$$CURRENT_YEAR"; \
	$(PYTHON) scripts/process_data.py; \
	$(PYTHON) scripts/update_season_results.py --round "$$PREV_ROUND"; \
	$(PYTHON) scripts/generate_web_data.py --round "$$PREDICT_ROUND"; \
	$(PYTHON) scripts/generate_phase_web_data.py --round "$$PREDICT_ROUND"

# Build all forward predictions for the active 2027 season and refresh the ladder.
# This seeds the website with 2027 fixture projections without touching the historical 2026 data.
# Usage:
#   make build-2027-website QUIET=1
#   make build-2027-website-quiet
build-2027-website:
	@if [ "$(QUIET)" = "1" ]; then export AFL_QUIET=1; else export AFL_QUIET=0; fi; \
		NEXT_ROUND="$$( $(PYTHON) scripts/next_round_name.py )"; \
		if [ -z "$$NEXT_ROUND" ]; then echo "Could not resolve next round from fixture"; exit 1; fi; \
		if [ "$$AFL_QUIET" = "1" ]; then :; else echo "Generating the true upcoming 2027 round only for next_round.json, while seeding the full 2027 season file..."; fi; \
		AFL_QUIET="$$AFL_QUIET" $(PYTHON) - <<'PY'
import json
import os
from datetime import datetime
from scripts.fixture_paths import resolve_fixture_path, resolve_fixture_year
from scripts.generate_web_data import WebDataGenerator

fixture = json.load(open(resolve_fixture_path(resolve_fixture_year())))
round_dates = {}
for game in fixture:
    round_name = game.get('RoundName')
    if not round_name:
        continue
    dt = datetime.fromisoformat(game['DateUtc'].replace('Z', '+00:00'))
    if round_name not in round_dates or dt < round_dates[round_name]:
        round_dates[round_name] = dt

upcoming = sorted(round_dates.items(), key=lambda kv: kv[1])
next_round_name = upcoming[0][0] if upcoming else None
if next_round_name is None:
    raise RuntimeError('Could not resolve next round from fixture data')

generator = WebDataGenerator()
generator.quiet = os.environ.get('AFL_QUIET', '0').lower() in {'1', 'true', 'yes', 'on'}
seen = set()
for game in fixture:
    round_name = game.get('RoundName')
    if not round_name or round_name in seen:
        continue
    seen.add(round_name)
    if generator.quiet is False:
        print(f'[2027] generating {round_name}')
    generator.generate_next_round_data(round_name, write_next_round_file=(round_name == next_round_name))
PY
		if [ "$$AFL_QUIET" = "1" ]; then :; else echo "Refreshing next-round and season phase projections, then ladder..."; fi; \
		AFL_QUIET="$$AFL_QUIET" $(PYTHON) scripts/generate_phase_web_data.py --round "$$NEXT_ROUND"; \
		AFL_QUIET="$$AFL_QUIET" $(PYTHON) scripts/generate_phase_web_data.py --season 2027; \
		AFL_QUIET="$$AFL_QUIET" $(PYTHON) scripts/generate_rankings.py

build-2027-website-quiet: QUIET=1
build-2027-website-quiet: build-2027-website

results:
ifdef RESULTS_ROUND
	@echo "Updating results for: $(RESULTS_ROUND)"
	python3 scripts/update_season_results.py --round "$(RESULTS_ROUND)"
else
	@echo "Updating all season results..."
	python3 scripts/update_season_results.py --all
endif
	cd web && npm run build
	rsync -avz --delete -e "ssh -i $(LIGHTSAIL_KEY)" web/build/ $(LIGHTSAIL_HOST):$(REMOTE_DIR)/
	@echo "Results deployed. https://www.footyscience.com"

breakdown:
	@echo "Generating breakdown for: $(ROUND) - $(MATCH)"
	python3 scripts/generate_match_breakdown.py --round "$(ROUND)" --match "$(MATCH)" --save

rankings:
	@echo "Generating team rankings..."
	python3 scripts/generate_rankings.py

site: predict

validate:
	python scripts/process_data.py --validate-only

# Report generation (benchmark reports deprecated)
report:
	@echo "Generating detailed model report from the existing trained model..."
	$(PYTHON) scripts/report.py --reports-only

# Dataset quality and completeness summary (staged to avoid one large memory spike)
dataset-report-raw:
	@mkdir -p "$(LOG_DIR)"
	@echo "[dataset-report] Stage 1/4: raw file inventory..."
	@echo "[dataset-report] logging to $(DATASET_REPORT_LOG)"
	@set -o pipefail; $(PYTHON) scripts/generate_dataset_quality_report.py --stage raw --output-dir reports/dataset_quality 2>&1 | tee -a "$(DATASET_REPORT_LOG)"


dataset-report-processed:
	@mkdir -p "$(LOG_DIR)"
	@echo "[dataset-report] Stage 2/4: processed parquet inventory..."
	@echo "[dataset-report] logging to $(DATASET_REPORT_LOG)"
	@set -o pipefail; $(PYTHON) scripts/generate_dataset_quality_report.py --stage processed --output-dir reports/dataset_quality 2>&1 | tee -a "$(DATASET_REPORT_LOG)"


dataset-report-features:
	@mkdir -p "$(LOG_DIR)"
	@echo "[dataset-report] Stage 3/4: feature health checks..."
	@echo "[dataset-report] logging to $(DATASET_REPORT_LOG)"
	@set -o pipefail; $(PYTHON) scripts/generate_dataset_quality_report.py --stage features --output-dir reports/dataset_quality --chunk-size 50000 2>&1 | tee -a "$(DATASET_REPORT_LOG)"


dataset-report-compile:
	@mkdir -p "$(LOG_DIR)"
	@echo "[dataset-report] Stage 4/4: compiling final markdown summary..."
	@echo "[dataset-report] logging to $(DATASET_REPORT_LOG)"
	@set -o pipefail; $(PYTHON) scripts/generate_dataset_quality_report.py --stage compile --output-dir reports/dataset_quality --output reports/dataset_quality_report.md 2>&1 | tee -a "$(DATASET_REPORT_LOG)"


dataset-report: dataset-report-raw dataset-report-processed dataset-report-features dataset-report-compile
	@echo "[dataset-report] complete: reports/dataset_quality_report.md" | tee -a "$(DATASET_REPORT_LOG)"

report-only: report

report-phase:
	@echo "Generating Phase NN model report for the default baseline..."
	$(PYTHON) scripts/phase_model_report.py --save

report-phase-v12:
	@echo "Generating Phase NN v12 model report..."
	PHASE_MODEL_VERSION=v12 $(PYTHON) scripts/phase_model_report.py --save

report-phase-v2:
	@echo "Generating Phase NN v2 model report..."
	PHASE_MODEL_VERSION=v2 $(PYTHON) scripts/phase_model_report.py --save

report-phase-v3:
	@echo "Generating Phase NN v3 model report..."
	PHASE_MODEL_VERSION=v3 $(PYTHON) scripts/phase_model_report.py --save

report-phase-v4:
	@echo "Generating Phase NN v4 model report..."
	PHASE_MODEL_VERSION=v4 $(PYTHON) scripts/phase_model_report.py --save

report-phase-v5:
	@echo "Generating Phase NN v5 model report..."
	PHASE_MODEL_VERSION=v5 $(PYTHON) scripts/phase_model_report.py --save

run-phase-cc-experiment:
	@echo "Running baseline vs chance/context interaction Phase NN experiment..."
	$(PYTHON) scripts/phase_cc_interaction_experiment.py

run-phase-feature-exploration:
	@echo "Running Gate 2 phase feature exploration plan..."
	$(PYTHON) scripts/phase_feature_exploration.py

report-headline:
	@echo "Generating one-page cross-model headline summary..."
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary.md --baseline-version v2 --candidate-version v4

report-headline-all:
	@echo "Generating all-variants model headline summary..."
	$(PYTHON) scripts/generate_model_headline_all_variants.py --output reports/model_headline_summary_all_phase_variants.md

report-headline-v2-v3:
	@echo "Generating headline report: v2 baseline vs v3 candidate..."
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary_v2_vs_v3.md --baseline-version v2 --candidate-version v3

report-headline-v2-v4:
	@echo "Generating headline report: v2 baseline vs v4 candidate..."
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary_v2_vs_v4.md --baseline-version v2 --candidate-version v4

report-headline-v4-v5:
	@echo "Generating headline report: v4 baseline vs v5 candidate..."
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary_v4_vs_v5.md --baseline-version v4 --candidate-version v5

retrain-phase:
	@echo "Retraining Phase NN (no CV) and generating report..."
	$(PYTHON) pipelines/train_phase_nn.py --no-cv
	$(PYTHON) scripts/phase_model_report.py --save

retrain-phase-v4:
	@echo "Retraining Phase NN v4 (no CV), then generating report + headline..."
	PHASE_MODEL_VERSION=v4 $(PYTHON) pipelines/train_phase_nn.py --no-cv --phase-feature-profile new
	PHASE_MODEL_VERSION=v4 $(PYTHON) scripts/phase_model_report.py --save
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary.md --baseline-version v2 --candidate-version v4

retrain-phase-all-variants:
	@echo "Retraining v2/v3/v4/v5 Phase NN variants in isolated dirs..."
	PHASE_MODEL_VERSION=v2 $(PYTHON) pipelines/train_phase_nn.py --no-cv --phase-feature-profile legacy
	PHASE_MODEL_VERSION=v3 $(PYTHON) pipelines/train_phase_nn.py --no-cv --phase-feature-profile legacy --use-cc-interaction --interaction-baseline-version v2
	PHASE_MODEL_VERSION=v4 $(PYTHON) pipelines/train_phase_nn.py --no-cv --phase-feature-profile new
	PHASE_MODEL_VERSION=v5 $(PYTHON) pipelines/train_phase_nn.py --no-cv --phase-feature-profile new --use-cc-interaction --interaction-baseline-version v4
	PHASE_MODEL_VERSION=v2 $(PYTHON) scripts/phase_model_report.py --save
	PHASE_MODEL_VERSION=v3 $(PYTHON) scripts/phase_model_report.py --save
	PHASE_MODEL_VERSION=v4 $(PYTHON) scripts/phase_model_report.py --save
	PHASE_MODEL_VERSION=v5 $(PYTHON) scripts/phase_model_report.py --save
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary_v2_vs_v3.md --baseline-version v2 --candidate-version v3
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary_v2_vs_v4.md --baseline-version v2 --candidate-version v4
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary_v4_vs_v5.md --baseline-version v4 --candidate-version v5

tune-phase:
	@echo "Hyperparameter search for Phase NN (Optuna, 50 trials)..."
	$(PYTHON) pipelines/tune_phase_optuna.py --trials 50

# Prediction pipelines
predict-round:
	@echo "🏈 Generating Round 20 prediction summary..."
	./scripts/predict_round_summary.sh summary-20

predict-deep:
	@echo "🏈 Generating Round 20 deep dive analysis..."
	./scripts/predict_round_summary.sh deep-20

predict-compare:
	@echo "🏈 Comparing Round 20 vs 21 predictions..."
	./scripts/predict_round_summary.sh compare

LIGHTSAIL_HOST ?= bitnami@13.55.191.244
LIGHTSAIL_KEY ?= /workspace/afl/LightsailDefaultKey-ap-southeast-2.pem
REMOTE_DIR     = /opt/bitnami/react-app

ssh-bitnami:
	@echo "Connecting to Bitnami via SSH..."
	ssh -i "$(LIGHTSAIL_KEY)" "$(LIGHTSAIL_HOST)"

deploy: predict
	@echo "Building React app..."
	cd web && npm run build
	@echo "Deploying to footyscience.com..."
	rsync -avz --delete -e "ssh -i $(LIGHTSAIL_KEY)" web/build/ $(LIGHTSAIL_HOST):$(REMOTE_DIR)/
	@echo "Deploy complete. https://www.footyscience.com"

push: rankings
	@echo "Pushing existing build to footyscience.com..."
	rsync -avz --delete -e "ssh -i $(LIGHTSAIL_KEY)" web/build/ $(LIGHTSAIL_HOST):$(REMOTE_DIR)/
	@echo "Push complete. https://www.footyscience.com"