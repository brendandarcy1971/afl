# Dataset Quality Report Design

## Goal

Create a single governance report that summarises the AFL data estate across raw and processed layers and highlights data quality issues before model training or feature expansion.

This is a design document only. It does not implement the report yet.

---

## Scope

The report should cover:

- raw records
- processed records
- feature inventory
- completeness and coverage by domain
- player and match integrity checks
- missing match / date / round / player-game validation
- domain-level pass/fail summaries
- unit testing requirements for all checks

It should be designed to work with the project’s current data layout:

- raw player data under `data/raw/players/`
- raw match data under `data/raw/matches/`
- processed parquet files under `data/processed/v1/`
- feature matrices produced by the processing pipeline

---

## Report Structure

### 1) Executive summary

Provide a top-level summary with:

- total raw record counts by source and domain
- total processed record counts by file and domain
- feature counts and types
- overall completeness score by domain
- major issues found, grouped by severity

Suggested summary metrics:

- total raw player rows
- total raw match rows
- total processed player rows
- total processed match rows
- total processed feature rows
- feature count: numeric, binary, categorical, derived
- completeness by domain: player, match, lineup, feature matrix
- count of failed validations, warnings, and critical errors

---

### 2) Dataset inventory snapshot

For each dataset, report:

- dataset name
- source path
- row count
- year range
- first and last observation date
- number of unique match IDs
- number of unique player IDs / names
- number of nulls by critical columns
- file format and storage mode

Required domains:

- raw player data
- raw match data
- processed player data (`pldf_processed.parquet`)
- processed match data (`mdf_processed.parquet`)
- processed outcomes (`ydf.parquet`)
- processed feature matrix (`xdf.parquet`)
- lineup data (`ldf_processed.parquet`)

Suggested output form:

- one section per dataset
- one table per dataset with fields like: rows, columns, years covered, completeness, warnings

---

### 3) Raw-to-processed coverage view

This section should explicitly answer:

- how many raw rows were ingested
- how many survived processing
- how many were dropped or rejected
- how many rows have insufficient metadata
- whether raw rows match processed rows by year and round

For each domain:

- raw rows
- processed rows
- retention rate
- unmatched rows
- rows with missing required keys

Examples:

- raw player records vs processed player records
- raw match records vs processed match records
- processed match rows vs outcome rows
- processed player rows vs feature rows after join / merge steps

---

### 4) Feature inventory

Summarise the engineered feature set by type and domain.

Feature categories:

- raw scraped stats
- derived rolling stats
- team-differential features
- matchup / context features
- outcome-target features

For each feature report:

- feature name
- type: continuous / binary / count / ordinal / categorical
- null rate
- zero rate
- min / max
- mean / median / std if numeric
- constant / near-constant flag
- missingness reason (expected null vs data error)

Add a section that flags:

- features with > 20% nulls
- features with zero variance
- features with impossible ranges
- features highly correlated with missingness

---

### 5) Completeness by domain

This is the key section for data-quality governance.

#### 5.1 Player domain completeness

Check completeness for fields such as:

- `player_name`
- `team`
- `year`
- `round`
- `opponent`
- `games_played`
- `rid` / `mid`
- numeric performance columns
- player-season coverage

Metrics:

- % rows with non-null player name
- % rows with non-null year
- % rows with non-null round
- % rows with non-null team
- % rows with non-null opponent
- % player-game rows with valid `mid`
- % rows with numeric stats missing or impossible

#### 5.2 Match domain completeness

Check completeness for fields such as:

- `mid`
- `year`
- `date`
- `round_num`
- `team_1_team_name`
- `team_2_team_name`
- venue / location
- scores and final result

Metrics:

- % matches with valid date
- % matches with valid round
- % matches with valid team names
- % matches with score columns filled
- % matches with duplicate `mid`
- % matches with a date outside the season window

#### 5.3 Cross-domain integrity

Check that:

- each player row maps to a valid match via `mid` or `rid`
- each match row exists for the relevant player-game records
- player-team and opponent relationships are consistent
- match date, year, and round align with fixture data

---

### 6) Missingness checks

This section should explicitly surface the issues the project has previously needed to detect.

#### 6.1 Missing matches

Report:

- matches present in raw data but missing in processed data
- processed matches missing expected fixture coverage
- matches by year and round with zero rows
- missing rounds inside a season
- missing finals / byes / special rounds if applicable

Checks:

- expected number of matches per round vs actual number
- missing round IDs in a season
- round numbers out of sequence
- season-year mismatch between `date` and `year`

#### 6.2 Missing dates

Report:

- rows with null or invalid dates
- dates outside valid AFL season range
- duplicated date entries for same match
- dates that do not align with round numbering

Checks:

- all processed matches must have non-null `date`
- each date must parse correctly
- date must match the season and round

#### 6.3 Missing rounds

Check that:

- every season has the expected rounds
- rounds are contiguous or intentionally include byes / finals gaps
- no match is missing a round label
- no duplicate round labels across the same season for the same match

#### 6.4 Missing player games

This is critical for the player layer.

Check:

- players with zero player-game rows in a season they should have had
- players missing from a team-round combination where they are expected
- player rows missing `games_played` or `round`
- player rows with repeated same `player_name` + `year` + `round` + `team`
- players appearing in match records but not in player records

Examples of report items:

- players with zero rows for a season they should appear in
- expected lineup players missing from processed data
- players whose `team` constant is inconsistent with their recorded `opponent`

---

### 7) Duplicate and anomaly checks

Report duplicate / inconsistent conditions such as:

- duplicate `mid`
- duplicate `rid`
- duplicate `player_name` + `year` + `round` + `team`
- duplicate match-date/team pairs
- players with multiple team assignments for the same round
- impossible combination of `games_played` and stat totals
- negative values in count metrics
- impossible percentages outside valid ranges

These should be listed under:

- critical errors
- warnings
- informational anomalies

---

### 8) Coverage by season and domain

Add a dedicated seasonal coverage table:

- year
- raw player rows
- raw match rows
- processed player rows
- processed match rows
- player completeness %
- match completeness %
- missing rounds count
- missing dates count
- feature matrix coverage %

This report should also allow a quick comparison of current season coverage versus prior seasons.

---

### 9) Failure thresholds and scoring

Each validation should have one of the following statuses:

- pass
- warning
- fail
- critical fail

Suggested thresholds:

- critical fail: missing required key columns, zero records for a year, or empty processed outputs
- warning: > 2% nulls in a critical field, minor round gaps, duplicated player rows
- pass: completeness above target threshold

A domain-level score can then be computed as:

- `score = passed_checks / total_checks`
- with a separate `severity-weighted score` for critical checks

---

## Unit Test Plan

The report should be accompanied by thorough unit tests prior to implementation. The testing strategy should validate both logic and data quality outputs.

### Test categories

#### 1) Raw data validation tests

- verify raw files exist for expected years and domains
- verify required columns are present in raw player and match files
- verify duplicate raw records are detected
- verify date parsing fails correctly for malformed dates

#### 2) Processed data validation tests

- verify processed parquet files exist and are non-empty
- verify key columns exist after processing
- verify row counts are consistent with expected raw-to-processed retention
- verify `mid` and `rid` are unique where required

#### 3) Match integrity tests

- no duplicate `mid`
- no missing `date` or missing `round_num`
- no missing team names
- no match rows with invalid score combinations
- season-year matches the date year
- round numbers are sensible for the dataset

#### 4) Player integrity tests

- no duplicate `player_name` + `year` + `round` + `team`
- no missing player names or teams
- no impossible `games_played` values
- each player row maps to a valid match or season context
- no null critical fields in the processed player dataframe

#### 5) Feature quality tests

- no feature columns are entirely null
- no feature column has zero variance unexpectedly
- no numeric feature has impossible values
- no expected binary feature is non-binary
- no categorical feature dict has invalid values outside the allowed domain

#### 6) Completeness report tests

- dataset summary totals match the underlying row counts
- completeness percentages are within expected bounds
- missing-value counts match the actual null counts in the data
- seasonal coverage tables are sorted and consistent

#### 7) Edge-case tests

- missing rounds in a season
- partial-season or shortened season behavior
- historical years with sparse or inconsistent records
- AFL tables vs FootyWire merge without overwriting legacy values
- matches missing fixture rows or lineup rows

---

## Suggested Output Design

The report should be produced in a format that is usable for both humans and CI.

Recommended outputs:

- markdown summary for review
- CSV or JSON diagnostics for automation
- unit-test assertions for validation gates

Possible sections in the final output:

1. dataset summary
2. raw/processed counts
3. coverage by year
4. completeness by domain
5. missing match/date/round/player-game checks
6. feature health summary
7. fail/pass list
8. recommended next actions

---

## Proposed Acceptance Criteria

The report should be accepted only if it does all of the following:

- summarises raw and processed counts for all relevant datasets
- covers player and match data separately and together
- flags missing matches, dates, rounds, and player-game records explicitly
- surfaces feature completeness and null rates
- provides a clear pass/warning/fail classification
- is backed by a comprehensive unit-test plan before implementation

---

## Next Planned Work

The next phase after this design should be:

1. define the exact dataset list and required columns
2. define the validation logic for each domain
3. write failing unit tests for the checks above
4. implement the report generator itself
5. validate output against a known-good sample dataset

This keeps the work disciplined, test-driven, and aligned with the project’s existing data-quality problems.
