# 🎯 ML-RAG Resume Screener

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-189FDD)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Machine Learning-Augmented Retrieval-Augmented Generation Pipeline for Intelligent Resume Screening**

An end-to-end ML pipeline that evaluates candidate resumes against job descriptions using semantic embeddings, multi-stage classification, ensemble learning, and RAG-based justifications.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    Streamlit Web UI                       │
│              (Phase 5 — Interactive Interface)            │
└──────────────┬────────────────────────┬──────────────────┘
               │                        │
    ┌──────────▼──────────┐  ┌─────────▼─────────┐
    │   Inference Engine   │  │   RAG Generator    │
    │  (Phase 3 — Scoring) │  │ (Phase 4 — LLM)   │
    └──────────┬──────────┘  └────────────────────┘
               │
    ┌──────────▼──────────────────────────────────┐
    │           Training Pipeline (Phase 1)        │
    │  Embeddings → PCA → K-Means → DT → SVM →   │
    │                  XGBoost                      │
    └──────────┬──────────────────────────────────┘
               │
    ┌──────────▼──────────┐
    │   Data Generator     │
    │ (Phase 0 — Synthetic)│
    └─────────────────────┘
```

## ⚡ Quick Start

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd ml-rag-screener

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# Install dependencies
pip install -e ".[dev]"
```

### 2. Configure Environment

```bash
copy .env.example .env
# Edit .env and add your DeepSeek API key (optional)
```

### 3. Run the App

```bash
streamlit run app.py
```

### 4. Use the Pipeline

1. Click **Generate Synthetic Data** in the sidebar
2. Click **Train All Models**
3. Click **Evaluate Models** to see metrics
4. Go to the **Screen Candidates** tab, paste a JD and resumes, and click **Screen**

---

## 📁 Project Structure

```
ml-rag-screener/
├── app.py                    # Streamlit web application
├── pyproject.toml            # Project metadata & dependencies
├── requirements.txt          # Legacy dependency list
├── .env.example              # Environment variable template
├── .gitignore                # Git ignore rules
├── README.md                 # This file
│
├── src/                      # Source package
│   ├── __init__.py           # Clean re-exports
│   ├── config.py             # Centralized configuration
│   ├── logger.py             # Logging setup (console + file)
│   ├── exceptions.py         # Custom exception hierarchy
│   ├── data_generator.py     # Phase 0: Synthetic data generation
│   ├── train_pipeline.py     # Phase 1: Multi-stage training
│   ├── evaluator.py          # Phase 2: Model evaluation
│   ├── inference_engine.py   # Phase 3: Production inference
│   └── rag_generator.py      # Phase 4: RAG justification
│
├── models/                   # Trained model artefacts (.joblib)
├── data/                     # Generated datasets (.csv, .json)
├── logs/                     # Pipeline logs
└── tests/                    # Test suite
    ├── test_data_generator.py
    ├── test_train_pipeline.py
    ├── test_evaluator.py
    ├── test_inference_engine.py
    └── test_rag_generator.py
```

---

## 🔬 Pipeline Phases

### Phase 0 — Data Generation
Generates 1,000 synthetic candidate profiles across 5 job descriptions using Faker. Each candidate has a name, degree, skills, experience, resume text, and a ground-truth suitability label.

### Phase 1 — Training Pipeline
| Step | Model | Purpose |
|------|-------|---------|
| A | Sentence Transformer (MiniLM) | 384-dim semantic embeddings |
| B | PCA | Reduce 384 → 50 dimensions |
| C | K-Means (k=5) | Unsupervised domain clustering |
| D | Decision Tree | Seniority classification (Junior/Mid/Senior) |
| E | SVM (RBF kernel) | Suitability boundary detection |
| F | XGBoost | Ensemble meta-model combining all signals |

### Phase 2 — Evaluation
Evaluates on held-out test split (20%): Silhouette Score, SVM accuracy/F1, XGBoost accuracy/F1, confusion matrices.

### Phase 3 — Inference
Processes new resumes through the full pipeline and ranks candidates by Final Match Score (0–100%).

### Phase 4 — RAG Justification
Generates human-readable justifications using LangChain + DeepSeek API. Falls back to template-based generation when no API key is configured.

---

## 🧪 Testing

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=src --cov-report=term-missing
```

---

## 🔑 API Configuration

The RAG generator supports **two modes**:

| Mode | Config | Description |
|------|--------|-------------|
| **LLM** | Set `DEEPSEEK_API_KEY` in `.env` | Uses DeepSeek API via LangChain |
| **Template** | Leave key empty | Uses intelligent template-based generation |

You can also enter the API key directly in the Streamlit sidebar.

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **ML**: Scikit-Learn, XGBoost, Sentence-Transformers
- **RAG**: LangChain, DeepSeek API
- **UI**: Streamlit
- **Data**: Pandas, NumPy, Faker
- **Config**: python-dotenv
- **Testing**: pytest
