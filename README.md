# Business Semantic Layer

**Abstract.**
Modern applications generate massive volumes of raw telemetry data, but translating those noisy, heterogeneous event streams into actionable business insights remains a fundamental challenge.
Data engineers and analysts expend substantial effort reconciling semantic discrepancies, hand-crafting parsing logics, and maintaining fragile mappings between raw data and business KPIs.
This project presents an end-to-end framework that fully automates the construction of a business semantic layer from application raw logs.
Our approach introduces a two-stage semantic abstraction: first, high-level business features are identified via LLM inference augmented with domain-specific industry knowledge; second, fine-grained business nodes are derived through a structured pipeline comprising data refinement, hybrid retrieval, multi-stage filtering, semantic clustering, and canonical naming. 

## Methodology

### Stage 1: Data Preparation

Refines raw telemetry through two steps:

- **Column Importance Scoring**: Scores each metadata column (1–5) using LLM with statistical profiles (null ratio, distinct count) and a business taxonomy. Low-scoring columns are pruned.
- **Enumeration Normalization**: Tokenizes values, detects random strings (UUIDs, session tokens) via entropy-based classification, masks them with `*`, and consolidates identical masked patterns via regex rules.

### Stage 2: Business Feature Identification

Generates high-level business features from refined data using LLM augmented with industry-specific reference features.

### Stage 3: Candidate Rule Retrieval

Retrieves SQL-like mapping rules for each business feature via RAG:

- Indexes key-value conditions (not entire events) as dense vectors using sentence-transformers
- Complements dense embedding search with BM25 keyword matching
- Fuses scores via weighted linear combination
- Translates retrieved conditions into SQL-like predicates

### Stage 4: Candidate Rule Filtering

Two-phase noise removal:

- **Hard Rule Filtering**: blocks error events and overly generic network requests
- **LLM Semantic Filtering**: LLM judges each candidate independently (Yes/No) — rejects pure input events, meaningless API calls, and off-topic logs

### Stage 5: Business Node Clustering & Naming

Clusters retained rules by semantic equivalence and assigns canonical names.

## Project Structure

```
.
├── config/
│   └── example.json                # Pipeline configuration
├── src/
│   ├── column_importance.py        # Column importance scoring module
│   ├── enumeration_normalizer.py   # Enumeration normalization module
│   ├── rag_retrieval.py            # Lightweight vector store + RAG retrieval
│   ├── semantic_layer_cli.py       # CLI entry point
│   └── semantic_layer_generator.py # Main pipeline orchestration
└── pyproject.toml
```

## Requirements

- Python 3.10+
- OpenAI API access
- sentence-transformers

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Configure API key:

```bash
export OPENAI_API_KEY=your-api-key
```

Or set `llm.api_key` in a local config file.

## Usage

```bash
cp config/example.json config/local.json
semantic-layer --config config/local.json --print-summary
```

Run from source without installing:

```bash
PYTHONPATH=src python3 -m semantic_layer_cli --config config/local.json
```

Override paths:

```bash
semantic-layer \
  --config config/local.json \
  --tracking-logs data/tracking_logs.json \
  --output output/semantic_layer.json
```
