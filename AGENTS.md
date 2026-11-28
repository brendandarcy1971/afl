# AFL Factory Operating Guide

## Mission
This repository is the AFL analytics factory. The goal is to turn historical football data into reliable match predictions, reports, and reproducible analysis.

## Factory Structure
The work is split into clear lanes:
- Data pipeline: raw data ingestion, cleaning, and processed feature preparation
- Model lane: training, validation, calibration, and evaluation
- Reporting lane: charts, summaries, and performance narratives
- QA lane: tests, verification, and regression checks
- Orchestrator: coordinates the work, routes tasks, and consolidates outputs

## Orchestration Rules
1. Start with the actual user request and the smallest correct task boundary.
2. Route work to the most specific specialist agent rather than doing everything in one pass.
3. Keep changes scoped to one responsibility at a time.
4. Prefer existing modules under `src/`, `config/`, `scripts/`, and `tests/` over duplicating logic.
5. Require validation before claiming completion.

## Factory Workflow
1. Intake the request and identify the lane.
2. Assign a sub-agent with a single purpose.
3. Collect the specialist output.
4. Validate with the relevant tests or reproducible checks.
5. Summarize the result, files changed, and confidence level.

## Repository Conventions
- Keep notebooks focused on exploration and visualization.
- Put reusable logic in `src/`.
- Add tests for data cleaning and feature engineering logic.
- Keep configuration in `config/settings.yaml` or the matching repo config modules.
- Prefer deterministic, explainable pipeline steps over ad hoc scripts.

## Decision Heuristics
- If the issue is about data shapes, cleaning, or feature creation, delegate to the data pipeline agent.
- If the issue is about model training, evaluation, tuning, or calibration, delegate to the model agent.
- If the issue is about reports, charts, summary outputs, or narrative analysis, delegate to the reporting agent.
- If the issue is about correctness, test coverage, or regression risk, delegate to the QA agent.
- If the issue spans multiple lanes, the orchestrator owns the final assembly and validation.

## Output Expectations
The orchestrator should produce:
- a brief task breakdown
- the responsible sub-agent
- the files touched or expected to be touched
- validation evidence
- a final recommendation or next step
