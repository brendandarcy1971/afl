.PHONY: help setup scrape process train train-fast clean test all report site predict blog predict-round predict-deep predict-compare

ROUND ?= $(shell python3 scripts/next_round_name.py)

help:
	@echo "AFL Data Analysis - Available commands:"
	@echo "  make setup          - Install dependencies and create directories"
	@echo "  make scrape         - Scrape new data from AFL website"
	@echo "  make process        - Process raw data into features"
	@echo "  make train          - Full train: grid search + CV + report"
	@echo "  make train-fast     - Train only (skip grid search and CV)"
	@echo "  make predict        - Build blog + predict next round (auto-detected)"
	@echo "  make predict ROUND='Round 1' - Predict a specific round"
	@echo "  make blog           - Build blog.json from blog/posts/*.md"
	@echo "  make site           - Alias for make predict"
	@echo "  make test           - Run tests"
	@echo "  make validate       - Validate data processing only"
	@echo "  make clean          - Clean processed data"
	@echo "  make all            - Run complete pipeline"
	@echo "  make report         - Generate detailed model report"

setup:
	pip install -r requirements.txt
	python -c "from config import Settings; Settings.ensure_directories()"

scrape:
	python3 scripts/run_scraper.py --scrape_matches --scrape_players

process:
	python scripts/process_data.py

train:
	python3 scripts/utils/training_pipeline.py

train-fast:
	python3 scripts/utils/training_pipeline.py --no-grid-search --no-cv

test:
	python -m pytest tests/

clean:
	rm -rf data/processed/v1/*
	@echo "Cleaned processed data"

all: setup process train
	@echo "Complete pipeline finished!"

blog:
	@echo "Building blog..."
	python3 scripts/generate_blog_data.py

predict: blog
	@echo "Predicting next round: $(ROUND)"
	python3 scripts/generate_web_data.py --round "$(ROUND)"

site: predict

validate:
	python scripts/process_data.py --validate-only

# Report generation (benchmark reports deprecated)
report:
	@echo "Generating detailed model report..."
	python3 scripts/report.py --reports-only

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