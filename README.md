# Polysemy - Semantic Change in German Words

Code repository for the master's thesis:  
Making Sense of Meaning: Psycholinguistic Predictors of Semantic Change in 20th-Century German.  
University of Vienna, 2026

---

## Project Overview

This project investigates semantic change in German polysemous words using contextual word embeddings and psycholinguistic predictors (Age of Acquisition, Concreteness, Imageability, Frequency).

The pipeline extracts BERT embeddings from DWDS corpus sentences (1900–1999), applies k-means clustering per keyword, and computes distributional metrics of semantic change (JSD, ED, APD, MAV). Results are correlated with psycholinguistic norms and analyzed.

---

## Pipeline Execution Order

Run scripts in the following order. Each step's output is the next step's input.

**1. Data preparation** (`1 embeddings/`)
```
Sentence Extraction Online API.py   # fetch sentences from DWDS API
Context Sentences JSONtoCSV.py      # parse DWDS API JSON → CSV (keyword, year, decade, sentence)
Data Cleaning.py                    # remove duplicate sentences, clean punctuation
```
**1.1 Embeddings & clustering** (`1 embeddings/`)
```
Embeddings and Clustering.py        # BERT target-word embeddings → PCA → K-Means per keyword
```
Outputs: `embeddings_cache.npy`, `sentences_cache.csv`, `clustering_results.csv`

**2. Metrics** (`2 metrics/`)
```
Cluster Acitivity.py                # active cluster counts per keyword × decade
Metrics Semantic Change.py          # JSD, ED, APD, MAV per keyword × period pair
```
Outputs: `cluster_activity.csv`, `metrics_results.xlsx`, `metrics_all_pairs.csv`, `metrics_summary.csv`

**3. Analysis & visualization** (`3 analysis/`) — order within this step does not matter

*Correlational Analysis/*
```
Correlation Analysis.py             # Spearman heatmap: psycholinguistic vars × metrics
```

*Coverage and Distributions/*
```
Corpus Descriptive.py               # descriptive statistics of the corpus
Decade Coverage.py                  # flags keywords with insufficient decade coverage
Sentences per Decade per Keyword.py # sparsity bias check: sentence count vs. cluster count
Vis Sentence Distribution.py        # bar chart of sentence counts per decade
```

*Semantic Change/*
```
Annotation Examples.py              # exports sentences to Excel for manual annotation + area charts
PoS Anlysis.py                      # PoS heatmaps (JSD, |ED|, APD) + violin plot
Volatility Trajectories.py          # MAV per keyword, trajectory plot, mean change rate per decade
```

---

## Repository Structure

```
├── 1 embeddings/
│   ├── Sentence Extraction Online API.py
│   ├── Context Sentences JSONtoCSV.py
│   ├── Data Cleaning.py
│   └── Embeddings and Clustering.py
├── 2 metrics/
│   ├── Cluster Acitivity.py
│   └── Metrics Semantic Change.py
└── 3 analysis/
    ├── Correlational Analysis/
    │   └── Correlation Analysis.py
    ├── Coverage and Distributions/
    │   ├── Corpus Descriptive.py
    │   ├── Decade Coverage.py
    │   ├── Sentences per Decade per Keyword.py
    │   └── Vis Sentence Distribution.py
    └── Semantic Change/
        ├── Annotation Examples.py
        ├── PoS Anlysis.py
        └── Volatility Trajectories.py
README.md
```

---

## Requirements

```
pip install -r requirements.txt
```

Main dependencies:
- Python 3.10+
- transformers
- torch
- scikit-learn
- pandas
- numpy
- scipy
- matplotlib
- seaborn
- tqdm
- openpyxl
- spacy (+ `de_core_news_sm` model)

---

## Data

The corpus data is based on the [DWDS (Digitales Wörterbuch der deutschen Sprache)](https://www.dwds.de/).

Psycholinguistic norms for all keywords were compiled into a single file containing Age of Acquisition, Concreteness, Imageability, Frequency, GermaNet sense count, and Part of Speech. Norms were sourced from:
- Köper & Schulte im Walde (2016) - concreteness & imageability norms
- Schröter & Schroeder (2017) - Age of Acquisition norms
- GermaNet by Fellbaum (2010) - sense counts 
- Chan et al. (2020) - GBERT language model https://huggingface.co/deepset/gbert-large

Raw data files are not included in this repository due to licensing constraints.

---

## Configuration

All input/output paths and tunable parameters are defined as uppercase constants at the top of each script. No hardcoded paths appear elsewhere. Adjust these before running.

Key parameters across scripts:

| Constant | Default | Description |
|---|---|---|
| `N_PCA_COMPONENTS` | 50 | PCA dimensions before clustering |
| `MIN_SENTENCES_PER_CLUSTER` | 5 | minimum sentences per cluster |
| `WINDOW_SIZE` | 10 | decade window size in years |
| `TOP_N_KEYWORDS` | 15 | keywords shown in trajectory plots |

---

## Citation

If you use this code, please cite:  
Rubinskii, Nadejda. 2026. Making Sense if Meaning: Psycholinguistic Predictors of Semantic Change in 20th-Century German. University of Vienna.
