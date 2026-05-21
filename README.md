# Trade.ai : an Earnings Signal Classifier

A multiclass trading signal classifier (Buy / Sell / Hold) that processes public SEC earnings filings for semiconductor and tech hardware companies. Uses a two-stage fusion architecture: frozen FinBERT text encoder + XGBoost classifier over structured financial metrics, NLP sentiment features, and RAG-augmented historical similarity features. Explainability is provided via SHAP feature importance scores.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Setup](#setup)
- [Run Order](#run-order)
- [API Reference](#api-reference)
- [Feature Engineering](#feature-engineering)
- [Model Design](#model-design)
- [Explainability](#explainability)
- [Monitoring & Backtesting](#monitoring--backtesting)
- [Configuration](#configuration)
- [Design Decisions](#design-decisions)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                      New Earnings Report                     │
│              (SEC 8-K / 10-Q / 10-K filing)                 │
└──────────────────────────┬──────────────────────────────────┘
                           │
               ┌───────────▼───────────┐
               │   LangChain Parser    │  PDF / HTML
               │  Section Extractor    │  MD&A, Guidance,
               │    Text Cleaner       │  Risk Factors, CEO
               └───────────┬───────────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
┌─────────▼──────┐ ┌───────▼───────┐ ┌─────▼──────────┐
│   Financial    │ │    FinBERT    │ │  FAISS RAG     │
│   Metrics      │ │  Sentiment    │ │  Retrieval     │
│  (9 features)  │ │ (15 features) │ │  (4 features)  │
│ EPS/Rev        │ │ pos/neg/neu   │ │ k=5 neighbors  │
│ surprise,      │ │ per section   │ │ label ratios   │
│ margins, YoY   │ └───────┬───────┘ └─────┬──────────┘
└─────────┬──────┘         │               │
          │       ┌────────▼───────┐       │
          │       │ FinBERT Encoder│       │
          │       │ (768-d embed)  │       │
          │       └────────┬───────┘       │
          │                │               │
          └────────────────┼───────────────┘
                           │
               ┌───────────▼───────────┐
               │  XGBoost Classifier   │
               │  (796-d feature vec)  │
               └───────────┬───────────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
       BUY (2)          HOLD (1)         SELL (0)
          │
    ┌─────▼─────┐
    │   SHAP    │
    │ Explainer │
    └───────────┘
```

### Pipeline stages

| Stage | Description |
|---|---|
| **Data Ingestion** | Downloads 8-K, 10-Q, 10-K filings from SEC EDGAR (free, no auth). Fetches next-day price returns from yfinance to generate ground-truth labels. |
| **Text Processing** | LangChain `PyPDFLoader` / `UnstructuredHTMLLoader` + `RecursiveCharacterTextSplitter`. Regex-based section extraction for MD&A, Results of Operations, Risk Factors, Guidance, CEO Remarks. |
| **Feature Engineering** | Three parallel feature streams: structured financial metrics, FinBERT per-section sentiment, and FAISS-based RAG similarity features from historical reports. |
| **Model** | Frozen FinBERT produces a cached 768-d embedding. All features are fused into a single vector and classified by XGBoost. Hyperparameters tuned with Optuna. |
| **Explainability** | SHAP TreeExplainer provides per-feature and grouped contributions, plus a human-readable narrative for each prediction. |
| **Monitoring** | Per-class precision/recall/F1, confusion matrix, simulated trading backtest (Sharpe ratio, max drawdown, win rate) vs. buy-and-hold baseline. |
| **Serving** | FastAPI with three prediction endpoints: URL, file upload, and raw text. |

---

## Project Structure

```
summit-interview/
├── main.py                          # FastAPI application entry point
├── config.yaml                      # All thresholds, paths, model params, ticker lists
├── requirements.txt
│
├── data/
│   ├── raw/                         # Downloaded SEC filings (HTML/PDF)
│   │   └── manifest.jsonl           # Filing registry (ticker, date, path, form type)
│   ├── processed/                   # Parsed section JSON files + FAISS index
│   │   ├── {ticker}_{date}_sections.json
│   │   ├── faiss.index
│   │   ├── faiss_metadata.pkl
│   │   ├── embeddings_cache.pkl     # Cached FinBERT embeddings
│   │   ├── xgb_classifier.joblib
│   │   └── shap_explainer.joblib
│   └── labels/
│       └── labels.csv               # Ground-truth labels with price returns
│
├── src/
│   ├── ingestion/
│   │   ├── sec_edgar.py             # EDGAR API client + filing downloader
│   │   └── price_data.py            # yfinance label generator (1D return)
│   │
│   ├── processing/
│   │   ├── pdf_parser.py            # LangChain PDF/HTML loader + chunker
│   │   ├── section_extractor.py     # Regex section extraction + text signals
│   │   ├── text_cleaner.py          # Boilerplate removal, deduplication
│   │   └── preprocess.py            # Batch preprocessing runner
│   │
│   ├── features/
│   │   ├── financial_metrics.py     # EPS/revenue surprise, margins, guidance flag
│   │   ├── sentiment.py             # FinBERT sentiment per section (15 features)
│   │   └── rag_features.py          # FAISS index + k-NN retrieval features
│   │
│   ├── models/
│   │   ├── encoder.py               # FinBERT 768-d encoder with disk cache
│   │   ├── classifier.py            # XGBoost fusion classifier + SHAP explainer
│   │   └── train.py                 # Training pipeline with Optuna tuning
│   │
│   ├── pipeline/
│   │   ├── predict.py               # End-to-end inference (file / URL / text)
│   │   └── explain.py               # SHAP explanation builder + narrative
│   │
│   └── monitoring/
│       ├── metrics.py               # Classification metrics (precision/recall/F1)
│       └── backtester.py            # Trading simulation + Sharpe/drawdown
│
├── notebooks/
│   ├── 01_eda.ipynb                 # Label distribution, feature correlations
│   └── 02_model_experiments.ipynb
│
└── tests/
```

---

## Tech Stack

| Category | Library |
|---|---|
| Data ingestion | `sec-edgar-api`, `yfinance`, `requests`, `beautifulsoup4` |
| Text parsing | `langchain`, `langchain-community`, `pypdf`, `unstructured` |
| NLP / embeddings | `transformers` (ProsusAI/finbert), `sentence-transformers`, `torch` |
| Vector DB | `faiss-cpu` |
| ML | `xgboost`, `scikit-learn`, `optuna`, `shap` |
| API | `fastapi`, `uvicorn`, `pydantic` |
| Data | `pandas`, `numpy` |
| Monitoring | `matplotlib`, `seaborn` |

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) GPU support

If you have a CUDA-capable GPU, replace `faiss-cpu` with `faiss-gpu` and install the matching `torch` build:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install faiss-gpu
```

FinBERT and the sentence-transformer encoder will automatically use the GPU if available.

---

## Run Order

Run these steps in sequence to go from raw data to a live prediction server.

### Step 1 — Download SEC filings

Downloads 8-K, 10-Q, and 10-K filings and writes `data/raw/manifest.jsonl`.

**Full training universe** (all tickers in `config.yaml`, 15-year lookback):
```bash
python -m src.ingestion.sec_edgar
```

**Quick start — single ticker, limited history** (recommended for first runs):
```bash
# Last 5 quarters of Apple filings only
python -m src.ingestion.sec_edgar --tickers AAPL --quarters 5

# Multiple tickers, last 8 quarters
python -m src.ingestion.sec_edgar --tickers AAPL NVDA MSFT --quarters 8
```

| Flag | Description |
|---|---|
| `--tickers TICKER [...]` | One or more ticker symbols. Defaults to `sector_tickers` in `config.yaml`. |
| `--quarters N` | How many quarters back to fetch (1 quarter ≈ 91 days). Overrides `lookback_years` in config. |
| `--config PATH` | Path to an alternative config file (default: `config.yaml`). |

Output: `data/raw/{ticker}/{form_type}/{date}/` + `data/raw/manifest.jsonl`

---

### Step 2 — Generate price labels

Fetches next-trading-day open prices from yfinance and assigns Buy/Sell/Hold labels.

```bash
python -m src.ingestion.price_data
```

Output: `data/labels/labels.csv`

Label thresholds (configurable in `config.yaml`):
- `return_1d > 0.03` → **BUY**
- `return_1d < -0.03` → **SELL**
- otherwise → **HOLD**

---

### Step 3 — Parse and extract sections

Parses every filing and extracts named sections (MD&A, guidance, risk factors, etc.) into JSON files.

```bash
python -m src.processing.preprocess
```

Output: `data/processed/{ticker}_{date}_sections.json` for each filing

---

### Step 4 — Build the FAISS vector index

Embeds the MD&A section of every historical filing and builds the retrieval index used for RAG features.

```python
from src.features.rag_features import build_index_from_labels
build_index_from_labels()
```

Or as a one-liner:

```bash
python -c "from src.features.rag_features import build_index_from_labels; build_index_from_labels()"
```

Output: `data/processed/faiss.index` + `data/processed/faiss_metadata.pkl`

---

### Step 5 — Train the model

Builds the full feature matrix, performs time-based train/val/test split, runs Optuna hyperparameter search, and saves the best model.

```bash
python -m src.models.train
```

Default split:
- **Train**: filings before 2022-01-01
- **Val**: 2022-01-01 to 2023-01-01 (used for Optuna)
- **Test**: after 2023-01-01 (held out, reported at end)

Output: `data/processed/xgb_classifier.joblib` + `data/processed/shap_explainer.joblib`

---

### Step 6 — Start the API server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Interactive API docs: `http://localhost:8000/docs`

---

## API Reference

### `GET /health`

Liveness check.

```json
{ "status": "ok" }
```

---

### `POST /predict/url`

Classify a filing by public URL (e.g., SEC EDGAR direct link).

```json
{
  "ticker": "NVDA",
  "filing_url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581023000017/nvda-20230129.htm",
  "filing_date": "2023-02-22"
}
```

---

### `POST /predict/upload`

Upload a PDF or HTML filing as a multipart form.

```bash
curl -X POST http://localhost:8000/predict/upload \
  -F "ticker=NVDA" \
  -F "filing_date=2023-02-22" \
  -F "file=@nvda_10q.pdf"
```

---

### `POST /predict/text`

Classify from pre-extracted plain text.

```json
{
  "ticker": "NVDA",
  "text": "Revenue for the quarter was $6.05 billion, up 21% year over year...",
  "filing_date": "2023-02-22"
}
```

---

### Response schema (all endpoints)

```json
{
  "signal": "BUY",
  "confidence": 0.8412,
  "probabilities": {
    "BUY": 0.8412,
    "HOLD": 0.1203,
    "SELL": 0.0385
  },
  "shap_explanation": {
    "predicted_class": "BUY",
    "top_features": [
      { "feature": "eps_surprise_pct",       "shap_value":  0.284, "direction": "positive" },
      { "feature": "revenue_surprise_pct",   "shap_value":  0.141, "direction": "positive" },
      { "feature": "mda_positive",           "shap_value":  0.192, "direction": "positive" },
      { "feature": "guidance_positive",      "shap_value":  0.118, "direction": "positive" },
      { "feature": "rag_buy_ratio",          "shap_value":  0.096, "direction": "positive" }
    ],
    "group_contributions": {
      "financial_metrics": 0.418,
      "sentiment":          0.312,
      "rag_similarity":     0.176,
      "text_embedding":     0.094
    },
    "narrative": "Classified as BUY with 84.1% confidence. Primary driver: financial metrics (supporting BUY, contribution=+0.418). Top features: eps_surprise_pct (+0.284); mda_positive (+0.192); revenue_surprise_pct (+0.141)."
  },
  "sections_used": {
    "mda": true,
    "guidance": true,
    "risk_factors": true,
    "results_of_operations": true,
    "ceo_remarks": false
  },
  "ticker": "NVDA",
  "filing_date": "2023-02-22"
}
```

---

## Feature Engineering

### Structured financial metrics (9 features)

| Feature | Description | Source |
|---|---|---|
| `eps_surprise_pct` | (Actual − Estimate) / \|Estimate\| | yfinance analyst calendar |
| `revenue_surprise_pct` | Same for revenue | yfinance |
| `gross_margin` | Gross profit / revenue | Filing tables |
| `op_margin` | Operating income / revenue | Filing tables |
| `revenue_yoy_growth` | YoY revenue change % | Filing vs. prior year |
| `net_income_yoy_growth` | YoY net income change % | Filing vs. prior year |
| `guidance_flag` | +1 raised, 0 maintained, -1 lowered | Regex on guidance section |
| `forward_looking_ratio` | Fraction of sentences with forward-looking language | MD&A + guidance text |
| `uncertainty_count` | Count of hedging/uncertainty terms | MD&A text |

### NLP sentiment features (15 features)

FinBERT (`ProsusAI/finbert`) scores each section independently:

| Section | Features |
|---|---|
| `mda` | `mda_positive`, `mda_negative`, `mda_neutral` |
| `results_of_operations` | `results_of_operations_positive`, ... |
| `guidance` | `guidance_positive`, ... |
| `risk_factors` | `risk_factors_positive`, ... |
| `ceo_remarks` | `ceo_remarks_positive`, ... |

Long sections are split into 512-token chunks and scores are averaged across chunks.

### RAG similarity features (4 features)

At inference, the current filing's MD&A is embedded with `sentence-transformers/all-MiniLM-L6-v2` and k=5 nearest historical filings are retrieved from the FAISS index:

| Feature | Description |
|---|---|
| `rag_mean_label` | Weighted mean label of k neighbors (0=SELL, 1=HOLD, 2=BUY) |
| `rag_top1_similarity` | Cosine similarity to the closest neighbor |
| `rag_buy_ratio` | Fraction of k neighbors labeled BUY |
| `rag_sell_ratio` | Fraction of k neighbors labeled SELL |

### Text embedding (768 features)

FinBERT mean-pools the last hidden state over the MD&A section into a 768-d vector. Embeddings are cached to `data/processed/embeddings_cache.pkl` to avoid re-encoding.

For MD&A sections longer than 512 tokens, the first and last halves are encoded separately and averaged — capturing both the financial summary (typically at the top) and the guidance/outlook (typically at the end).

---

## Model Design

### Why XGBoost over end-to-end fine-tuning

| Consideration | XGBoost fusion | End-to-end neural |
|---|---|---|
| SHAP support | Native (TreeExplainer, exact) | Approximate (KernelSHAP, slow) |
| Dataset size | Works well on ~30K samples | Needs >100K for stable fine-tuning |
| Training speed | Minutes | Hours (GPU required) |
| Overfitting risk | Low (robust to mixed tabular+embedding) | Higher on small financial datasets |
| Interpretability | High | Low |

### Training details

- **Time-based split** — critical to prevent data leakage. Future filings never inform past predictions.
- **Class balancing** — `compute_sample_weight('balanced')` applied during XGBoost training.
- **Optuna tuning** — 50 trials optimizing macro F1 on the validation set. Tuned parameters: `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `gamma`.
- **Final model** — retrained on train + val combined with the best hyperparameters.

### Training data scope

25 S&P 500 semiconductor and tech hardware tickers (GICS sectors 4520 + 4510), 15-year lookback. Estimated ~30,000 filings after filtering. NVIDIA is the primary inference target but the model is domain-general across the sector.

---

## Explainability

Every prediction includes a SHAP explanation with three levels of detail:

**1. Top-N individual features** — ranked by absolute SHAP value, showing exact contribution and direction.

**2. Group contributions** — SHAP values summed by category (financial metrics, sentiment, RAG similarity, text embedding), answering "which data source drove this decision?"

**3. Narrative** — a single human-readable sentence summarizing the signal, confidence, dominant driver, and top features.

Example for a strong beat quarter:
```
Classified as BUY with 84.1% confidence. Primary driver: financial metrics
(supporting BUY, contribution=+0.418). Top features: eps_surprise_pct (+0.284);
mda_positive (+0.192); revenue_surprise_pct (+0.141).
```

---

## Monitoring & Backtesting

### Classification metrics

Run after training, or separately on any predictions DataFrame:

```python
from src.monitoring.metrics import evaluate_predictions
evaluate_predictions(y_true, y_pred, split="test")
```

Reports: per-class precision / recall / F1, overall accuracy, macro F1, weighted F1, and the 3×3 confusion matrix.

### Trading backtest

Simulates a simple long/short/flat strategy driven by the model's signals:

| Signal | Position |
|---|---|
| BUY | +1 (long) |
| SELL | −1 (short) |
| HOLD | 0 (flat) |

```python
from src.monitoring.backtester import run_backtest, load_test_predictions

test_df = load_test_predictions()
# Add model predictions to test_df as a "signal" column, then:
stats = run_backtest(test_df)
```

Reports: cumulative return vs. buy-and-hold, Sharpe ratio, max drawdown, win rate per signal class, and signal accuracy vs. ground-truth label.

---

## Configuration

All runtime parameters live in [`config.yaml`](config.yaml). Key sections:

```yaml
ingestion:
  primary_ticker: NVDA
  sector_tickers: [NVDA, AMD, INTC, ...]   # training universe
  filing_types: [8-K, 10-Q, 10-K]
  lookback_years: 15

labels:
  buy_threshold: 0.03    # >3%  next-day return → BUY
  sell_threshold: -0.03  # <-3% next-day return → SELL

features:
  rag_k: 5              # number of RAG neighbors

training:
  train_cutoff: "2022-01-01"
  val_cutoff: "2023-01-01"

models:
  optuna_trials: 50
```

---

## Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Text encoder | `ProsusAI/finbert` | Pre-trained on financial text corpus — better domain semantics than general RoBERTa |
| Fusion layer | XGBoost | Native SHAP support; handles mixed tabular+embedding features; no GPU needed for fusion |
| RAG index | FAISS (local) | No API cost or network dependency; sufficient for single-stock use case |
| Label definition | yfinance next-day return ±3% | Objective, reproducible, directly tied to market reaction at earnings |
| Train/test split | Chronological (time-based) | Prevents future data leaking into past predictions — standard in finance ML |
| Training universe | S&P 500 semiconductors + tech hardware | Domain-relevant peers provide ~30K reports; single-stock (NVIDIA-only) would yield ~120 |
| Embedding caching | Disk cache (pickle) | FinBERT encoding is slow — caching cuts dataset rebuild from hours to minutes |
