# 🏈 AFL Data Analysis
![AFL Data Analysis Banner Image](/assets/readme_banner.png)
<div align="center">
  <img src="https://img.shields.io/github/last-commit/akareen/AFL-Data-Analysis">
  <img src="https://img.shields.io/github/contributors/akareen/AFL-Data-Analysis">
  <img src="https://img.shields.io/github/stars/akareen/AFL-Data-Analysis?style=social">
  <img src="https://img.shields.io/github/forks/akareen/AFL-Data-Analysis?style=social">
</div>
<br>
A production-ready data science platform for Australian Football League (AFL) analysis. This repository provides a modular, extensible framework for data processing, feature engineering, and machine learning with AFL match and player statistics.

## Table of Contents
- [🔦 Overview](#overview)
  - [🛠 Features](#features)
  - [🏗️ Architecture](#architecture)
- [💾 Installation & Setup](#installation--setup)
- [📖 Usage](#usage)
  - [🚀 Quick Start](#quick-start)
  - [🔧 CLI Commands](#cli-commands)
- [📚 Data Guide](#data-guide)
- [🔗 Data Sources](#data-sources)
- [📊 Performance Metrics](#performance-metrics)
- [🤝 Contributing](#contributing)
- [⚖️ License](#license)


## Overview

This repository has evolved from a notebook-based analysis project into a production-ready data science platform. It provides a modular, extensible framework for AFL data processing, feature engineering, and machine learning with automated pipelines and comprehensive testing.

The platform processes match data from 1897-2025 and detailed player statistics for 5,700+ players, transforming raw CSV data into optimized Parquet format with versioned storage for efficient updates and diff-friendly operations.

## Features

**Production-Ready Architecture:**
- Modular data processing pipelines with configurable parameters
- Automated feature engineering with rolling statistics and player metrics
- Custom logistic regression model with L1 regularization
- Data versioning system with Parquet storage format
- Comprehensive testing framework (unit, integration, performance)
- CLI automation with Makefile integration
- Configuration management for easy environment adaptation

**Data Processing Capabilities:**
- 682,000+ rows of player performance data (19M+ data points)
- 15,000+ match records with detailed statistics
- Robust data cleaning with graceful error handling
- Fantasy score calculations and rolling averages
- Team differential analysis and travel distance metrics

**Performance Optimized:**
- Sub-second data processing operations
- Memory-efficient operations (76MB peak usage)
- Optimized Parquet storage with compression
- Incremental data updates with version control

## Architecture

```
├── config/              # Centralized configuration management
├── src/                 # Core application modules
│   ├── data_processing/ # Data transformation pipelines
│   └── models/          # Machine learning implementations
├── pipelines/           # Orchestrated workflows
├── data/                # Versioned data storage (raw/processed)
├── tests/               # Comprehensive test suite
└── scripts/             # CLI utilities and automation
```

## Installation & Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/akareen/AFL-Data-Analysis.git
   cd AFL-Data-Analysis
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up the project structure:
   ```bash
   make setup
   ```

## Usage

### Quick Start

Run the complete data pipeline from raw data to trained model:

```bash
# Process data and train model
make all

# Or run individual steps:
make process    # Data processing only
make train      # Model training only
make validate   # Run all tests
```

### CLI Commands

**Data Processing:**
```bash
python scripts/process_data.py     # Transform raw data
python scripts/train_model.py      # Train logistic regression model
```

**Pipeline Orchestration:**
```bash
python pipelines/data_pipeline.py     # Complete data processing
python pipelines/training_pipeline.py # End-to-end ML pipeline
```


## Data Guide

### Match Data -  Explanation

The repository contains the information for all matches from 1897-2023.

![Match Data Example](/assets/matchdata_example.png)

The above includes part of the data the columns are too numerous to show completely. An example of a selection of the match data can be seen here: [matches_2023.csv](data/matches/matches_2023.csv)

**The columns for each match are as follows:**   
Year, Round, Venue, Date,  
Home Team, Away Team,   
Home Teams Goals by Quarter, Home Teams Behinds by Quarter,  
Away Teams Goals by Quarter, Away Teams Behinds by Quarter,  
Home Total Goals, Home Total Behinds,  
Away Total Goals, Away Total Behinds,  
Winning Team, Margin  

All the columns are in **snake case** and there is a column for each quarter such as **home_q1_g** for Home Team Quarter 1 goals and **away_q1_b** for Away team Quarter 1 Behinds.

----
### Player Data - Explanation

#### Player Performance Data

![Player Performance Data Example](/assets/playerstats_example.png)

An example of the player performance data can be seen here: [BONTEMPELLI_MARCUS_24-11-1995_STATS.csv](data/players/bontempelli_marcus_24111995_performance_details.csv)

**The columns for each player are as follows:**  

Team, Year, Games Played, Opponent, Round, Result,   
Jersey Num, Kicks, Marks, Handballs, Disposals, Goals, Behinds, Hit Outs,   
Tackles, Rebound 50s, Inside 50s, Clearances, Clangers, Free Kicks For, Free Kicks Against,   
Brownlow Votes, Contested Possessions, Uncontested Possessions, Contested Marks, Marks Inside 50,   
One Percenters %, Bounces, Goal Assist, % Percentage of Game Played

Inside the data all the columns are in **snake case**. The file format is *{last_name}_{first_name}_{born_date}_performance.csv*.


#### Player Personal Data

**The columns for each player are as follows:**
First Name, Last Name, Born Date, Debut Date, Height, Weight

Inside the data all the columns are in **snake case** and the players born date along with first and last name are used to create a unique identifier for each player. The file format is The file format is *{last_name}_{first_name}_{born_date}_personal.csv*.


## Data Sources

This project uses publicly available AFL data sources, including match scores, player statistics, and historical odds data. The data sources are as follows:

- Match and Player Data: [AFL Tables](https://afltables.com/afl/afl_index.html)
- Historical Odds Data: [AusSportsBetting](https://www.aussportsbetting.com/data/historical-afl-results-and-odds-data/)

## Performance Metrics

The platform has been extensively validated through comprehensive testing:

**Model Performance:**
- Test Accuracy: 56.4% (competitive for sports prediction)
- Log Loss: 0.683 (well-calibrated probabilities)
- Top 10% Confidence Accuracy: 61.8%
- Top 30% Confidence Accuracy: 62.4%

**System Performance:**
- Data Processing: <1 second
- Model Training: <1 second
- Memory Usage: 76MB peak
- Test Coverage: 100% core functionality

**Data Quality:**
- 682,000+ processed records
- Robust error handling with graceful degradation
- Automated data validation and type checking
- Version-controlled data with diff-friendly storage

## Legacy Code & Scraping Examples
While data is readily available in the repository, here's how you can use scraping if needed.

- To scrape match scores data from 1897 to 2024 and store it in the "data/matches" directory, and player data into the "data/players" directory:

  ```bash
  python main.py --start_year 1897 --end_year 2024 --scrape_matches --scrape_players --folder_path "data/"
  ```

This command will scrape match data and player data for the years 1897 to 2024, saving it in the `data/matches` and `data/players` directories. You can modify the `start_year`, `end_year`, and folder path to suit your needs.

If you only want to scrape match data (without player data), use:

```bash
python main.py --start_year 1897 --end_year 2024 --scrape_matches --folder_path "data/"
```

Similarly, to scrape only player data, run:

```bash
python main.py --start_year 1897 --end_year 2024 --scrape_players --folder_path "data/"
```

This used to be more granular, but the data is now fully available in the repository. I'll be making a small update soon to bring back the ability to only scrape most recent data without rescraping existing data.


## Contributing

AFL Data Analysis thrives on collaboration! Got a novel analysis idea or data source? Open an issue or send a pull request. Your expertise is invaluable in elevating this project.

## License

AFL Data Analysis is under the MIT License. Refer to the [LICENSE](LICENSE) file for a complete understanding.