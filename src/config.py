"""
Configuration Module
=====================
Centralizes all project paths, model hyperparameters, feature definitions,
and API configuration.  Environment-specific values (API keys, etc.) are
loaded from a ``.env`` file at the project root.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
LOG_DIR = BASE_DIR / "logs"

# Ensure output directories exist
DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Load .env from project root
load_dotenv(BASE_DIR / ".env")

# ---------------------------------------------------------------------------
# Data Generation
# ---------------------------------------------------------------------------
DEFAULT_NUM_CANDIDATES: int = 1000
RANDOM_SEED: int = 42
DEGREE_OPTIONS: list[str] = ["High School", "Bachelor", "Master", "PhD"]
DEGREE_WEIGHTS: list[float] = [0.10, 0.50, 0.30, 0.10]

# ---------------------------------------------------------------------------
# Model Hyperparameters
# ---------------------------------------------------------------------------
# Sentence Transformer
EMBEDDING_MODEL_NAME: str = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int = 384
EMBEDDING_BATCH_SIZE: int = 64

# PCA
PCA_N_COMPONENTS: int = 50

# K-Means
KMEANS_N_CLUSTERS: int = 5
KMEANS_N_INIT: int = 10

# Decision Tree
DT_MAX_DEPTH: int = 5

# SVM
SVM_KERNEL: str = "rbf"
SVM_C: float = 1.0
SVM_GAMMA: str = "scale"

# XGBoost
XGB_N_ESTIMATORS: int = 100
XGB_MAX_DEPTH: int = 5
XGB_LEARNING_RATE: float = 0.1
XGB_EVAL_METRIC: str = "logloss"

# Train / Test Split
TEST_SIZE: float = 0.2

# ---------------------------------------------------------------------------
# Feature Column Definitions
# ---------------------------------------------------------------------------
SVM_FEATURE_COLS: list[str] = [
    "Cosine_Similarity",
    "Cluster_ID",
    "Predicted_Seniority_Encoded",
]

ENSEMBLE_FEATURE_COLS: list[str] = [
    "Degree_Encoded",
    "Years_Experience",
    "Cosine_Similarity",
    "Cluster_ID",
    "Predicted_Seniority_Encoded",
    "SVM_Score",
]

# ---------------------------------------------------------------------------
# Seniority Mapping
# ---------------------------------------------------------------------------
SENIORITY_THRESHOLDS: dict[str, int] = {
    "Junior": 3,   # years < 3
    "Mid": 7,      # 3 <= years < 7
    "Senior": 99,  # years >= 7
}

# ---------------------------------------------------------------------------
# Inference Defaults
# ---------------------------------------------------------------------------
DEFAULT_YEARS_EXPERIENCE: int = 2
MAX_YEARS_EXPERIENCE: int = 30
RESUME_TEXT_PREVIEW_LENGTH: int = 200

# ---------------------------------------------------------------------------
# RAG / LLM Configuration
# ---------------------------------------------------------------------------
DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_API_BASE: str = os.getenv("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL_NAME: str = os.getenv("DEEPSEEK_MODEL_NAME", "deepseek-chat")
LLM_TEMPERATURE: float = 0.7
TOP_CANDIDATES_FOR_RAG: int = 3

# ---------------------------------------------------------------------------
# Model Artifact Filenames
# ---------------------------------------------------------------------------
MODEL_FILES: dict[str, str] = {
    "pca": "pca_model.joblib",
    "kmeans": "kmeans_model.joblib",
    "decision_tree": "decision_tree_model.joblib",
    "svm": "svm_model.joblib",
    "xgboost": "xgboost_model.joblib",
    "degree_encoder": "degree_encoder.joblib",
    "seniority_encoder": "seniority_encoder.joblib",
    "all_embeddings": "all_embeddings.joblib",
    "jd_embeddings": "jd_embeddings.joblib",
    "ensemble_feature_cols": "ensemble_feature_cols.joblib",
    "train_test_split": "train_test_split.joblib",
}

REQUIRED_MODEL_FILES: list[str] = [
    "pca_model.joblib",
    "kmeans_model.joblib",
    "decision_tree_model.joblib",
    "svm_model.joblib",
    "xgboost_model.joblib",
    "degree_encoder.joblib",
    "seniority_encoder.joblib",
]
