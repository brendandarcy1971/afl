.PHONY: help setup scrape process train train-cv clean test all benchmark benchmark-train benchmark-cv export-csv report-all model-analysis predict-round predict-deep predict-compare

help:
	@echo "AFL Data Analysis - Available commands:"
	@echo "  make setup          - Install dependencies and create directories"
	@echo "  make scrape         - Scrape new data from AFL website"
	@echo "  make process        - Process raw data into features"
	@echo "  make train          - Train the prediction model"
	@echo "  make train-cv       - Train model with cross-validation"
	@echo "  make test           - Run tests"
	@echo "  make validate       - Validate data processing only"
	@echo "  make clean          - Clean processed data"
	@echo "  make all            - Run complete pipeline"
	@echo "  make benchmark      - Generate benchmarking report"
	@echo "  make benchmark-train- Train model with benchmarking"
	@echo "  make benchmark-cv   - Generate benchmarking report with cross-validation"
	@echo "  make export-csv     - Export metrics to CSV"
	@echo "  make model-analysis - Detailed model architecture & feature analysis"
	@echo "  make report-all     - Generate all reports"
	@echo "  make predict-round  - Generate Round 20 prediction summary"
	@echo "  make predict-deep   - Generate Round 20 deep dive analysis"
	@echo "  make predict-compare- Compare Round 20 vs 21 predictions"

setup:
	pip install -r requirements.txt
	python -c "from config import Settings; Settings.ensure_directories()"

scrape:
	python scripts/run_scraper.py --scrape_matches --scrape_players

process:
	python scripts/process_data.py

train:
	python3 pipelines/training_pipeline.py

train-cv:
	python scripts/train_cv.py

test:
	python -m pytest tests/

clean:
	rm -rf data/processed/v1/*
	@echo "Cleaned processed data"

all: setup process train
	@echo "Complete pipeline finished!"

validate:
	python scripts/process_data.py --validate-only

# Benchmarking and reporting
benchmark:
	@echo "Running model benchmarking against naive baselines..."
	./scripts/benchmark_report.sh

benchmark-train:
	@echo "Running full training with benchmarking..."
	./scripts/train_and_benchmark.sh

benchmark-cv:
	@echo "Running benchmarking with cross-validation..."
	python scripts/benchmark_cv.py

export-csv:
	@echo "Exporting metrics to CSV..."
	./scripts/export_metrics_csv.sh

model-analysis:
	@echo "Running detailed model analysis..."
	./scripts/detailed_model_report.sh

# Generate all reports
report-all: benchmark export-csv model-analysis
	@echo "📊 All reports generated!"
	@echo "📁 Check reports/ directory for outputs"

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