# AFL pipeline recovery plan

## Objective
Bring each major AFL pipeline up individually so they can be run and debugged independently, without relying on a top-level orchestration layer.

## Scope
This plan covers the main pipeline families already present in the repository:
- data ingestion and scraping
- data processing and feature engineering
- model training
- prediction generation
- reporting and web output generation
- optional specialized models such as Phase NN and ensemble variants

## Priority order
Work through the repository in this order:
1. data ingestion
2. data processing
3. feature engineering validation
4. training pipeline
5. prediction pipeline
6. reporting pipeline
7. specialized model variants

## 1. Data ingestion and scraping pipeline
### Goal
Make sure raw AFL data can be collected and stored locally in a consistent format.

### Tasks
- Inspect the scraper entry points in scripts/ and confirm which ones are still relevant.
- Verify that the expected raw directories exist: data/raw/matches, data/raw/players, data/raw/lineups.
- Run the scraper in a minimal mode first, ideally for a small subset of data rather than the full historical scrape.
- Confirm that downloaded files are saved with the expected naming conventions and schema.
- Check whether any external source changes have broken the scraper.

### Success criteria
- Raw input files are present and readable.
- Scraper output is stable enough to support downstream processing.
- A small sample run completes without manual fixes.

## 2. Data processing pipeline
### Goal
Get the core transformation pipeline working end to end.

### Tasks
- Start with scripts/process_data.py and the underlying DataPipeline class.
- Confirm the required input files are available before processing begins.
- Run the transform steps one at a time if needed: player transformation, match transformation, lineup transformation, feature engineering.
- Verify the intermediate and final outputs in data/processed/v1.
- Check whether the merge step for FootyWire statistics is required for the current run or only for enriched features.
- Validate the output files produced by the processing stage.

### Success criteria
- The processing script runs successfully.
- The required parquet files are created.
- The output schema is consistent enough for training and prediction.

## 3. Feature engineering pipeline
### Goal
Ensure the engineered features used by the model are produced correctly and are not failing silently.

### Tasks
- Review the feature engineering modules under src/data_processing/feature_engineering/.
- Run the feature generation step separately from the rest of the processing pipeline if possible.
- Inspect the most important feature columns and make sure they are populated as expected.
- Investigate any missing values, bad joins, or shape mismatches between player, match, and feature data.
- Determine whether the current configuration in config/settings.py is compatible with the available data.

### Success criteria
- Feature tables contain the expected columns and row counts.
- The engineered feature set is stable and usable for training.
- Any required feature preprocessing steps are understood before model training begins.

## 4. Logistic training pipeline
### Goal
Get the standard model training path working as a standalone workflow.

### Tasks
- Start with scripts/utils/training_pipeline.py.
- Run the training pipeline with the smallest practical configuration first.
- Confirm the data loader can read the processed parquet files.
- Verify that feature preparation succeeds and that the target labels align with the feature rows.
- Run the training step with reduced complexity if the full grid search or cross-validation is too heavy initially.
- Inspect the saved model artifacts and metric outputs.

### Success criteria
- Training completes without crashing.
- Model artifacts are written to the expected processed-data location.
- Metrics and diagnostics are generated and readable.

## 5. Prediction pipeline
### Goal
Make match prediction generation work independently from training.

### Tasks
- Use scripts/predict.py as the main entry point.
- Start with a known match or a small target round rather than a broad prediction batch.
- Confirm that the prediction feature generation uses the latest processed data correctly.
- Validate that predictions can be generated for a specific fixture and that the output is saved in a useful form.
- Check whether the pipeline assumes a specific round or season context and make that explicit.

### Success criteria
- Prediction features can be generated for a target fixture.
- A prediction run completes successfully and produces output that can be inspected.
- The output format is clear enough for downstream reporting or review.

## 6. Reporting pipeline
### Goal
Make reporting work as a separate stage that consumes training and prediction outputs.

### Tasks
- Review the reporting scripts and identify the smallest report that can run first.
- Verify that the report generator can find the model artifacts and prediction outputs it expects.
- Run the reporting script using already generated artifacts to keep the scope narrow.
- Ensure reports are written into the expected reports/ directories.

### Success criteria
- A report can be generated without needing to retrain the model.
- The output is saved in a predictable location and is readable.

## 7. Specialized model pipelines
### Goal
Bring up the more specialized training variants separately after the core workflow is stable.

### Tasks
- Review the scripts in pipelines/ for phase-based and ensemble-style training.
- Treat each as an independent pipeline with its own assumptions about input shape, target format, and output location.
- Verify whether each pipeline requires its own processed feature versions or can reuse the standard ones.
- Run the lightest version first for each specialized pipeline before attempting the full variant.

### Success criteria
- Each specialized pipeline can be executed individually.
- Its dependencies on the base data pipeline are understood.
- It produces its own artifacts without interfering with the standard training pipeline.

## 8. Debugging and validation approach
### Recommended method
- Fix one pipeline at a time.
- Reproduce the issue with the smallest possible input.
- Capture the exact failing step and inspect the intermediate outputs.
- Prefer targeted checks over broad re-runs.

### Validation checkpoints
After each pipeline stage, confirm:
- input files exist
- required columns are present
- output files are written
- row counts and shapes are plausible
- any downstream stage can consume the output

## 9. Practical implementation sequence
1. Verify the environment and install dependencies from requirements.txt.
2. Confirm the raw data directories and file availability.
3. Run the data processing script and inspect the outputs.
4. Validate the engineered feature tables.
5. Run the logistic training script with minimal settings.
6. Run prediction generation for one known match or round.
7. Generate a basic report from existing outputs.
8. Then tackle the specialized pipelines one by one.

## 10. Expected outcome
By the end of this plan, each pipeline should be individually runnable and diagnosable, with clear input/output expectations and a known set of artifacts for each stage.
