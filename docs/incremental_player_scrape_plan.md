# Incremental Player Scrape and FootyWire Enrichment Plan

## Goal

Reduce player scrape time by avoiding the full alphabetic AFL Tables crawl in normal operations, while keeping a safe full-rebuild path for exceptional cases.

This is intended to be used before historical FootyWire enrichment/backfill, so the project only fetches truly missing player records and then enriches them with FW-only fields.

---

## Problem

The current player scraper in `src/data_ingestion/scrapers/player_scraper.py` is an exhaustive crawl of AFL Tables player pages by letter A–Z. This works, but it is slow because it treats the entire AFL player universe as the scraping target on every run.

For normal weekly operations, we do not need to re-scrape every historical player. We mostly need:

- players already in the model window
- players who debuted or reappeared in the current season
- players with newly observed names that were not previously in the registry

---

## Proposed Architecture

### 1) Build a canonical known-player registry

Use the existing player files and processed data as the source of truth.

Inputs:
- raw player CSVs in `data/raw/players/`
- processed player parquet in the processed version directory
- optionally the current model-window subset used for training/prediction

Registry contents:
- normalized `player_name`
- canonical first/last name
- aliases / variant spellings
- known team history
- seasons seen
- optional metadata for active model window membership

Requirements:
- names must be normalized consistently
- duplicates must be deduplicated across years and teams
- names that are the same person but with historical formatting differences should be matched

This registry becomes the gatekeeper for all future player scraping.

---

### 2) Restrict scraping to the model window

Instead of visiting all A–Z player index pages, limit candidate scraping to players in the active model window.

Model window should be defined as:
- players seen in recent seasons relevant to predictions
- current-season players already known from previous rounds
- newly identified players from fixtures, lineups, or match data

This ensures the normal workflow is incremental and not exhaustive.

---

### 3) Detect and fetch only missing players

Before each fetch cycle:

1. Build the known-player registry
2. Build the coming-round or active-window player list from fixtures / lineups / match data
3. Compare the list against the known-player registry
4. Any missing names are treated as candidate player fetches

Only these missing names should be scraped.

For example:
- if a player already exists in the registry, skip
- if a new debutant appears, fetch that player only
- if a player name is ambiguous or variant-like, send it to a small review queue instead of scraping blindly

---

### 4) Keep a full rebuild mode for one-off repair jobs

The exhaustive A–Z mode should remain available, but only as an explicit operational mode such as:

- full rebuild
- data repair
- historical backfill bootstrap

It should not be the default runtime behavior.

This preserves the ability to recover from missing historical data without making the normal weekly workflow slow.

---

### 5) Only then run FootyWire enrichment/backfill

Once the player registry is current and missing players are fetched, the FootyWire enrichment step should run on the relevant historical seasons and current season.

This matches the existing project design:

- FootyWire is an enhancement layer for advanced stats
- AFL Tables remains the legacy raw player source
- the merge script fills only FW-exclusive columns and preserves old columns

The intended workflow is:

1. known players are up to date
2. missing players are scraped
3. FootyWire match/player data is scraped for the relevant season range
4. `scripts/merge_fw_raw.py --write` enriches the processed player data without overwriting legacy AFL Tables fields

---

## Why This Helps

This approach dramatically reduces runtime because it changes the scraping cost from:

- all players ever seen

to:

- only players missing from the model window or new debutants

This is a much better fit for the project’s operating model, where the dataset is already large and ongoing weekly updates are more important than periodic full historical re-crawls.

---

## Recommended Operational Rules

### Default mode

- use canonical registry
- scrape only missing players from the active model window
- skip known players
- run FootyWire enrichment for the active season / recent seasons only

### Full rebuild mode

- run exhaustive alphabetical AFL Tables scrape
- used for one-off repairs or historical backfills
- not used as daily workflow

---

## Key Decisions to Keep in Mind

### Name normalization

We need a reliable normalization strategy for:
- hyphenation
- apostrophes
- middle names / suffixes
- historical name variants
- same-name players across different seasons

### Debutant detection

A new player should be detected from:
- fixtures
- lineups
- current season round sheets
- observed players from match records

If a player appears in one of those but is missing from the registry, fetch only that record.

### Manual review queue

Unknown names that are ambiguous or likely duplicates should be logged rather than scraped blindly. This reduces false positives and avoids mining irrelevant records.

---

## Expected Outcome

This should produce:

- much faster weekly updates
- lower scrape cost during normal operations
- safer historical enrichments
- no need to re-crawl the entire AFL player universe every time

---

## Next Step

When we return to this, the next concrete task should be defining the exact registry schema and the exact logic for matching new names to existing players before any implementation work begins.
