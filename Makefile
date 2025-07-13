.PHONY: help setup scrape process train clean test all

help:
	@echo "AFL Data Analysis - Available commands:"
	@echo "  make setup      - Install dependencies and create directories"
	@echo "  make scrape     - Scrape new data from AFL website"
	@echo "  make process    - Process raw data into features"
	@echo "  make train      - Train the prediction model"
	@echo "  make test       - Run tests"
	@echo "  make clean      - Clean processed data"
	@echo "  make all        - Run complete pipeline"

setup:
	pip install -r requirements.txt
	python -c "from config import Settings; Settings.ensure_directories()"

scrape:
	python scripts/run_scraper.py --scrape_matches --scrape_players

process:
	python scripts/process_data.py

train:
	python pipelines/training_pipeline.py

test:
	python -m pytest tests/

clean:
	rm -rf data/processed/v1/*
	@echo "Cleaned processed data"

all: setup process train
	@echo "Complete pipeline finished!"

validate:
	python scripts/process_data.py --validate-only