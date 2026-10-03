.PHONY: help setup scrape scrape-fw update process merge-fw train train-fast train-phase train-phase-fast predict-phase predict-phase-season clean test all report report-phase retrain-phase tune-phase site predict blog lineups breakdown predict-round predict-deep predict-compare deploy push results rankings ssh-bitnami

PYTHON ?= /workspace/.venv-1/bin/python
ROUND ?= $(shell $(PYTHON) scripts/next_round_name.py)
LIGHTSAIL_HOST ?= bitnami@13.55.191.244
LIGHTSAIL_KEY ?= /workspace/afl/LightsailDefaultKey-ap-southeast-2.pem

help:
	@echo "AFL Data Analysis - Available commands:"
	@echo "  make setup          - Install dependencies and create directories"
	@echo "  make ssh-bitnami    - SSH into the Lightsail Bitnami WordPress instance"
	@echo "  make scrape         - Scrape new data from AFL website"
	@echo "  make process        - Process raw data into features"
	@echo "  make train          - Full train: grid search + CV + report"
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
	@echo "  make report-only    - Alias for regenerate the logistic report from existing model"
	@echo "  make report-phase   - Generate Phase NN model report"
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

merge-fw:
	python3 scripts/merge_fw_raw.py --write

train:
	$(PYTHON) scripts/utils/training_pipeline.py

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

report-only: report

report-phase:
	@echo "Generating Phase NN model report..."
	$(PYTHON) scripts/phase_model_report.py --save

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