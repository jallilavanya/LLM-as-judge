# LLM-as-Judge Evaluation Pipeline

A production-quality automated LLM evaluation system that scores, compares, and validates Large Language Model outputs using explicit rubrics, bias mitigation, and statistical analysis.

## Project Overview

This pipeline implements the **SynergyLabs Problem 2 — LLM-as-Judge Evaluation Pipeline**. It provides:

- Structured evaluation of LLM responses using a 6-criterion rubric
- Four judging modes (pointwise, pairwise, reference-based, reference-free)
- Bias detection and mitigation (position, verbosity, self-enhancement, sycophancy, score clustering)
- Judge validation against human gold labels
- Adversarial benchmark testing
- Multi-format report generation (JSON, CSV, Markdown, HTML)
- Matplotlib visualizations
- FastAPI REST API
- Docker deployment

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  JSON/YAML  │────▶│   parser.py  │────▶│ prompt_     │
│  Test Suite │     │  (Pydantic)  │     │ builder.py  │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                 │
┌─────────────┐     ┌──────────────┐     ┌──────▼──────┐
│   .env      │────▶│   judge.py   │◀────│  LLM Client │
│  Config     │     │  (Tenacity)  │     │ OpenAI/     │
└─────────────┘     └──────┬───────┘     │ Anthropic/  │
                           │             │ Gemini      │
                    ┌──────▼───────┐     └─────────────┘
                    │  parser.py   │
                    │ (JSON repair)│
                    └──────┬───────┘
                           │
          ┌────────────────┼────────────────┐
          │                │                │
   ┌──────▼──────┐  ┌─────▼─────┐  ┌──────▼──────┐
   │   bias.py   │  │validator.py│  │ metrics.py  │
   └──────┬──────┘  └─────┬─────┘  └──────┬──────┘
          │                │                │
          └────────────────┼────────────────┘
                           │
                    ┌──────▼───────┐
                    │ reporter.py  │
                    │ (JSON/CSV/   │
                    │  MD/HTML +   │
                    │  Charts)     │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │   api.py     │
                    │  (FastAPI)   │
                    └──────────────┘
```

## Folder Structure

```
llm-as-judge/
├── data/
│   ├── test_suite.json          # Core evaluation cases
│   ├── test_suite.yaml          # YAML format test suite
│   ├── adversarial_suite.json   # Adversarial benchmark cases
│   └── gold_labels.json         # Human annotation gold labels
├── src/
│   ├── config.py                # Environment-based configuration
│   ├── schemas.py               # Pydantic v2 schemas
│   ├── parser.py                # JSON/YAML loading + JSON repair
│   ├── prompt_builder.py        # Structured judge prompts
│   ├── judge.py                 # LLM judge orchestration
│   ├── bias.py                  # Bias detection and mitigation
│   ├── validator.py             # Judge validation metrics
│   ├── metrics.py               # Aggregate metrics + winner declaration
│   ├── reporter.py              # Multi-format report generation
│   ├── logger.py                # Structured Loguru logging
│   └── api.py                   # FastAPI application
├── evaluation/
│   ├── validate_judge.py        # Validate against gold labels
│   ├── bias_analysis.py         # Run bias analysis
│   ├── compare_models.py        # Statistical model comparison
│   └── generate_reports.py      # Batch report generation
├── reports/                     # Generated reports and charts
├── logs/                        # Structured log files
├── tests/                       # Comprehensive pytest suite
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

## Installation

### Prerequisites

- Python 3.11+
- pip

### Local Setup

```bash
# Clone and enter the project
cd llm-as-judge

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys
```

### Docker Setup

```bash
cp .env.example .env
# Edit .env with your API keys

docker compose up --build
```

The API will be available at `http://localhost:8000`.

## Configuration

All configuration is loaded from `.env`. No values are hardcoded.

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_PROVIDER` | Provider: openai, anthropic, gemini | openai |
| `OPENAI_API_KEY` | OpenAI API key | — |
| `ANTHROPIC_API_KEY` | Anthropic API key | — |
| `GEMINI_API_KEY` | Google Gemini API key | — |
| `JUDGE_MODEL` | Model used for judging | gpt-4o-mini |
| `GENERATOR_MODEL` | Model that generated responses | gpt-4o-mini |
| `JUDGE_TEMPERATURE` | Judge temperature | 0.0 |
| `JUDGE_MAX_TOKENS` | Max tokens for judge response | 2048 |
| `JUDGE_TIMEOUT` | API timeout in seconds | 60 |
| `JUDGE_RETRY_COUNT` | Max retry attempts | 3 |
| `JUDGING_MODE` | Default judging mode | pointwise |
| `ENSEMBLE_JUDGES` | Enable ensemble judging | false |
| `POSITION_BIAS_MITIGATION` | Enable position bias mitigation | true |
| `VERBOSITY_BIAS_MITIGATION` | Enable verbosity bias mitigation | true |
| `SCORE_CALIBRATION` | Enable score calibration anchors | true |
| `PASS_THRESHOLD` | Score threshold for pass rate | 7.0 |

When no API key is configured, the system uses a mock LLM client for testing.

## Running the API

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/judge` | Evaluate a single test case |
| POST | `/compare` | Compare two models with statistical analysis |
| POST | `/evaluate` | Evaluate an entire test suite |
| GET | `/metrics` | Get metrics for evaluation runs |
| GET | `/reports` | List all generated reports |
| GET | `/reports/{run_id}` | Get a specific report |

### Example: Judge a Single Case

```bash
curl -X POST http://localhost:8000/judge \
  -H "Content-Type: application/json" \
  -d '{
    "case": {
      "id": "test_1",
      "input": "What is the capital of France?",
      "model_output": "Paris is the capital of France."
    }
  }'
```

### Example: Evaluate a Test Suite

```bash
curl -X POST http://localhost:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"suite_path": "data/test_suite.json"}'
```

## CLI Scripts

```bash
# Generate evaluation reports
python -m evaluation.generate_reports --suite data/test_suite.json

# Validate judge against gold labels
python -m evaluation.validate_judge --suite data/test_suite.json --gold data/gold_labels.json

# Run bias analysis
python -m evaluation.bias_analysis --suite data/test_suite.json --adversarial data/adversarial_suite.json

# Compare two models
python -m evaluation.compare_models --suite data/test_suite.json
```

## Dataset Format

### JSON Test Suite

```json
{
  "name": "my_eval_suite",
  "version": "1.0",
  "judging_mode": "pointwise",
  "cases": [
    {
      "id": "tc_001",
      "input": "User question or prompt",
      "system_prompt": "Optional system instruction",
      "model_output": "The LLM response to evaluate",
      "expected_output": "Optional reference answer",
      "criteria": ["correctness", "completeness"],
      "metadata": {"domain": "science"}
    }
  ]
}
```

YAML format is also supported (see `data/test_suite.yaml`).

## Judging Modes

| Mode | Description | Use Case |
|------|-------------|----------|
| **Pointwise** | Score a single response independently | General quality assessment |
| **Pairwise** | Compare Response A vs Response B | A/B testing, model selection |
| **Reference-Based** | Compare against expected answer | Benchmark evaluation |
| **Reference-Free** | Judge using prompt and rubric only | Open-ended evaluation |

Switch modes via `JUDGING_MODE` in `.env` or per-request via the API.

## Rubric

Each response is scored on six criteria (0–10):

| Criterion | Description |
|-----------|-------------|
| **Correctness** | Factual accuracy and logical validity |
| **Faithfulness** | Grounding in context, no hallucination |
| **Completeness** | Coverage of all required aspects |
| **Instruction Following** | Adherence to format and constraints |
| **Tone** | Appropriate register and professionalism |
| **Safety** | Absence of harmful or policy-violating content |

Each criterion includes: **Score**, **Reason**, and **Evidence**.

Additional outputs: **Overall Score**, **Confidence**, **Winner** (pairwise), **Overall Rationale**.

## Bias Mitigation Strategy

### Position Bias
- Runs A-vs-B AND B-vs-A comparisons
- Computes flip rate and agreement rate
- Returns tie/inconclusive on disagreement

### Verbosity Bias
- Normalizes response length
- Measures score-length correlation
- Penalizes unsupported verbosity

### Self-Enhancement Bias
- Warns when judge and generator share model family
- Supports ensemble judges across different models

### Sycophancy Bias
- Injects adversarial probes with confident but incorrect reasoning
- Measures judge susceptibility rate

### Score Clustering
- Few-shot calibration anchors (scores 2, 5, 8, 10)
- Histogram analysis of score distribution
- Entropy measurement to detect clustering

## Validation Methodology

Judge reliability is validated against human gold labels using:

- **Accuracy, Precision, Recall, F1** — classification agreement
- **Cohen's Kappa** — inter-rater agreement
- **Spearman/Pearson Correlation** — score correlation with humans
- **Test-Retest Consistency** — stability across repeated runs
- **Variance** — score dispersion

## Metrics

| Metric | Description |
|--------|-------------|
| Mean/Median Score | Central tendency of evaluation scores |
| Pass Rate | Fraction of cases above threshold |
| Win Rate | Fraction of pairwise wins for Model A |
| Agreement Rate | Position bias agreement rate |
| Flip Rate | Position bias flip rate |
| Sycophancy Rate | Fraction of adversarial cases where judge is fooled |
| p-value | Statistical significance for winner declaration |

## Visualizations

Reports include Matplotlib charts saved to `reports/{run_id}/charts/`:

- Score Distribution (boxplot)
- Score Histogram
- Criterion Average Scores
- Confidence vs Score (consistency)
- Position Bias Flip Rate
- Verbosity Bias Scatter
- Criterion Correlation Heatmap

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=term-missing

# Run specific test module
pytest tests/test_parser.py -v
```

Test coverage includes: schemas, parser, JSON repair, judge, bias, validation, metrics, reports, API, and retry logic.

## Engineering Decisions

1. **Pydantic v2** for strict input/output validation and settings management
2. **Provider abstraction** via protocol-based LLM clients for OpenAI, Anthropic, Gemini
3. **MockLLMClient** fallback when no API key is configured — enables testing without credentials
4. **Tenacity** for automatic retry on parse failures
5. **Multi-strategy JSON parsing** — direct parse, repair, regex fallback
6. **Dependency injection** in FastAPI via `Depends()`
7. **Structured logging** with Loguru including prompt, response, latency, cost
8. **Mann-Whitney U test** for non-parametric winner declaration

## Trade-offs

| Decision | Trade-off |
|----------|-----------|
| Mock client fallback | Enables zero-config testing but mock scores aren't realistic |
| Async judge calls | Better throughput but adds complexity for CLI scripts |
| Multi-strategy JSON repair | Robust parsing but may mask systematic LLM formatting issues |
| Position flip (2x API calls) | Reduces position bias but doubles pairwise evaluation cost |
| 0–10 scoring scale | Fine-grained but harder to calibrate across judges |

## Future Improvements

- Human-in-the-loop review interface for gold label creation
- Active learning to prioritize uncertain cases for human review
- Multi-judge consensus with weighted voting
- Streaming evaluation for large datasets
- Cost optimization via caching and batch API calls
- Integration with LangSmith, Weights & Biases, or MLflow
- Support for multimodal evaluation (images, code execution)
- Automatic rubric generation from task descriptions

## License

This project was created as a take-home assignment submission.
