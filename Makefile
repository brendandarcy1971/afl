.PHONY: help setup scrape scrape-fw update process merge-fw train train-logistic train-fast train-phase train-phase-fast predict-phase predict-phase-season clean test all report report-phase report-headline retrain-phase tune-phase site predict blog lineups breakdown predict-round predict-deep predict-compare deploy push results rankings ssh-bitnami dataset-report dataset-report-raw dataset-report-processed dataset-report-features dataset-report-compile health-pi cleanup-stale preflight-pi process-safe train-safe update-safe all-safe

PYTHON ?= /workspace/.venv-1/bin/python
ROUND ?= $(shell $(PYTHON) scripts/next_round_name.py)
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
	@echo "  make report-phase   - Generate Phase NN model report"
	@echo "  make report-headline - Generate one-page model headline summary table"
	@echo "  make retrain-phase  - Retrain Phase NN (no CV) + generate report"
	@echo "  make breakdown ROUND='Opening Round' MATCH='Sydney vs Carlton' - Detailed match breakdown"
	@echo "  make results                 - Update all season results → deploy"
	@echo "  make results RESULTS_ROUND='Opening Round' - Update one round → deploy"
	@echo "  make deploy         - Build + deploy to footyscience.com"

setup:
	pip install -r requirements.txt
	$(PYTHON) -c "from config import Settings; Settings.ensure_directories()"

scrape:
	$(PYTHON) scripts/run_scraper.py --scrape_matches --scrape_players

process:
	@echo "Starting data processing with live stdout (unbuffered)..."
	PYTHONUNBUFFERED=1 $(PYTHON) -u scripts/process_data.py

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
	@echo "Generating Phase NN model report..."
	$(PYTHON) scripts/phase_model_report.py --save

report-headline:
	@echo "Generating one-page cross-model headline summary..."
	$(PYTHON) scripts/generate_model_headline_report.py --output reports/model_headline_summary.md

retrain-phase:
	@echo "Retraining Phase NN (no CV) and generating report..."
	$(PYTHON) pipelines/train_phase_nn.py --no-cv
	$(PYTHON) scripts/phase_model_report.py --save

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