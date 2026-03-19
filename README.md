# 🛡️ CyberAttack Prediction Pipeline — Three-Agent LLM System with RAG

> **Under active research** — Predicting network intrusion timing using multi-agent LLMs and retrieval-augmented pattern matching

---

## 💡 The Problem

Network intrusion detection systems tell you an attack happened. But what if you could predict WHEN the next attack will happen — before it starts? Traditional time-series models give you a probability curve. We wanted something that can reason about patterns, explain its predictions, and self-correct when its logic is flawed.

---

## 🚀 The Solution

A **three-agent LLM pipeline** where each agent has a distinct role, backed by a **RAG memory** of historical attack patterns:

### Agent 1 — Threat Analyst (Gemini 2.5 Pro)
Analyzes network traffic features — packet rates, byte counts, protocol distributions, rolling statistics. Identifies short-term spikes (imminent attack) vs long-term trend deviations (delayed attack). Produces an initial attack prediction with reasoning trace.

### Agent 2 — Quantitative Estimator (Gemini 2.5 Pro)
Refines Agent 1's prediction. Cross-references with statistical gap analysis (historical inter-attack timing). Tightens or widens the prediction window based on evidence strength. Applies confidence-based width caps.

### Agent 3 — Validator (Gemini 2.5 Flash)
Peer-reviews the combined prediction across 4 checks: feature consistency, timing plausibility, confidence calibration, and gap statistics sanity. If validation fails, identifies which agent needs to retry and provides specific suggestions for improvement.

**If the prediction fails validation → the pipeline retries with targeted feedback, up to 3 attempts.**

---

## 🏗️ Architecture
Raw Network Traffic CSV
↓
Rolling Feature Engineering
(adaptive windows: 5, 10, 20, ... up to 2000 rows)
↓
┌─────────────────────────────┐
│  RAG Pattern Memory         │
│  (ChromaDB + Gemini         │
│   Embeddings)               │
│  Historical attack patterns │
│  with lead times            │
└──────────┬──────────────────┘
↓
┌──────────────────────┐
│  Agent 1: Analyst    │ ← Context + RAG patterns + Gap statistics
│  (Gemini 2.5 Pro)    │
└──────────┬───────────┘
↓
┌──────────────────────┐
│  Agent 2: Estimator  │ ← Agent 1 output + Statistical anchor
│  (Gemini 2.5 Pro)    │
└──────────┬───────────┘
↓
┌──────────────────────┐
│  Agent 3: Validator  │ ← Agent 1 + Agent 2 outputs
│  (Gemini 2.5 Flash)  │
└──────────┬───────────┘
↓
Valid? ──No──→ Retry with suggestion
│
Yes
↓
Final Prediction
(window + confidence + reasoning)

---

## 🔥 Key Features

- **Multi-Agent Reasoning** — Three specialized LLM agents that analyze, refine, and validate predictions with self-correction loops
- **RAG Pattern Memory** — ChromaDB stores historical attack patterns with Gemini embeddings. At prediction time, retrieves the most similar past patterns and their lead times to inform the forecast
- **Adaptive Feature Engineering** — Rolling means, standard deviations, and diffs computed at multiple window sizes. Windows adapt based on dataset size — not hardcoded
- **Statistical Gap Analysis** — Computes full distribution of inter-attack gaps (min, percentiles, max, CV, IQR). Detects "overdue" scenarios where the system has waited longer than the 75th percentile
- **Cross-Correlation Analysis** — Identifies which features are most correlated with attacks and at what lag, feeding this into the LLM prompts
- **Principle-Based Few-Shot Prompting** — 5 carefully designed scenarios (short-term spikes, long-term trends, overdue, sustained signals, conflicting signals) that teach the LLM HOW to reason, not just WHAT to output
- **Confidence Calibration** — Explicit rubric from 0.0 to 1.0 with window width caps tied to confidence level

---

## 📊 Evaluation Metrics

Each prediction is evaluated on:

| Metric | What It Measures |
|--------|-----------------|
| **Coverage** | Did the actual attack fall within the predicted window? |
| **TPA (Temporal Prediction Accuracy)** | How close was the window midpoint to the actual attack? |
| **WP (Window Precision)** | How tight was the prediction window? Tighter = better |
| **LS (Localization Score)** | Combined metric: proximity × precision × coverage |
| **PPE (Point Prediction Error)** | Absolute error between predicted midpoint and actual attack time |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM Agents | Google Gemini 2.5 Pro + Flash (Vertex AI) |
| Embeddings | Gemini Embedding-001 |
| Vector Store | ChromaDB (persistent, cosine similarity) |
| Data Processing | Pandas, NumPy |
| Cloud Platform | Google Cloud / Vertex AI |
| Dataset | Network traffic with labeled attack events |

---

## ⚙️ Configuration

Key parameters in the script:
```python
PROJECT_ID      = "your-gcp-project"    # Google Cloud project
FLASH_MODEL     = "gemini-2.5-flash"    # Validator agent
PRO_MODEL       = "gemini-2.5-pro"      # Analyst + Estimator agents
WINDOW_SIZE     = 50                     # RAG indexing window
MAX_RETRIEVAL   = 7                      # RAG patterns per query
MAX_HORIZON_SEC = 86400                  # 24-hour prediction horizon
MAX_ATTEMPTS    = 3                      # Retry attempts per prediction
N_TRIALS        = 5                      # Trials per experiment point
```

---

## 🚀 How To Run

1. Set up Google Cloud credentials and enable Vertex AI
2. Update `PROJECT_ID` and `DATASET_PATH` in the config section
3. Place your network traffic CSV in the project directory
4. Run:
```bash
python improved_pipeline.py
```

Results are saved as JSON files per experiment point and a combined `all_results_improved.json`.
