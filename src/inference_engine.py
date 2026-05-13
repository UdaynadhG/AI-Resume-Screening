"""
Inference Engine — Phase 3
============================
Production inference: loads trained models, processes new resumes against
a job description, and returns ranked candidates.
"""

import re
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    DEFAULT_YEARS_EXPERIENCE,
    EMBEDDING_MODEL_NAME,
    MAX_YEARS_EXPERIENCE,
    MODEL_DIR,
    MODEL_FILES,
    RESUME_TEXT_PREVIEW_LENGTH,
)
from src.exceptions import InferenceError, ModelNotTrainedError
from src.logger import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

# Singleton model cache
_model_cache: dict[str, Any] = {}


def _load_models() -> dict[str, Any]:
    """Load all saved models from disk (cached after first call).

    Returns:
        Dictionary mapping model name to loaded object.

    Raises:
        ModelNotTrainedError: If any required model file is missing.
    """
    if _model_cache:
        return _model_cache

    logger.info("Loading models from disk...")
    missing = [
        name for name, fname in MODEL_FILES.items()
        if name in ("pca", "kmeans", "decision_tree", "svm", "xgboost", "degree_encoder", "seniority_encoder")
        and not (MODEL_DIR / fname).exists()
    ]
    if missing:
        raise ModelNotTrainedError(missing)

    _model_cache["pca"] = joblib.load(MODEL_DIR / MODEL_FILES["pca"])
    _model_cache["kmeans"] = joblib.load(MODEL_DIR / MODEL_FILES["kmeans"])
    _model_cache["decision_tree"] = joblib.load(MODEL_DIR / MODEL_FILES["decision_tree"])
    _model_cache["svm"] = joblib.load(MODEL_DIR / MODEL_FILES["svm"])
    _model_cache["xgboost"] = joblib.load(MODEL_DIR / MODEL_FILES["xgboost"])
    _model_cache["degree_encoder"] = joblib.load(MODEL_DIR / MODEL_FILES["degree_encoder"])
    _model_cache["seniority_encoder"] = joblib.load(MODEL_DIR / MODEL_FILES["seniority_encoder"])
    _model_cache["embedder"] = SentenceTransformer(EMBEDDING_MODEL_NAME)
    logger.info("All models loaded successfully")
    return _model_cache


def _extract_degree(text: str) -> str:
    """Extract highest degree from resume text using regex heuristics."""
    t = text.lower()
    if any(kw in t for kw in ("phd", "ph.d", "doctorate")):
        return "PhD"
    if any(kw in t for kw in ("master", "m.s.", "m.sc", "mba")):
        return "Master"
    if any(kw in t for kw in ("bachelor", "b.s.", "b.sc", "b.tech")):
        return "Bachelor"
    return "High School"


def _extract_years_experience(text: str) -> int:
    """Extract years of experience from resume text."""
    patterns = [
        r'(\d+)\s*(?:\+\s*)?years?\s*(?:of\s*)?experience',
        r'experience\s*(?:of\s*)?(\d+)\s*years?',
        r'(\d+)\s*years?\s*(?:of\s*)?(?:professional|work)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return min(int(match.group(1)), MAX_YEARS_EXPERIENCE)

    match = re.search(r'(\d+)\s*years', text, re.IGNORECASE)
    if match:
        return min(int(match.group(1)), MAX_YEARS_EXPERIENCE)
    return DEFAULT_YEARS_EXPERIENCE


def _extract_name(text: str, idx: int) -> str:
    """Extract candidate name from first sentence or use default."""
    match = re.match(r'^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', text)
    if match:
        return match.group(1)
    return f"Candidate {idx + 1}"


def evaluate_new_candidates(jd_text: str, resume_texts: list[str]) -> pd.DataFrame:
    """Evaluate new candidates against a job description.

    Runs the full inference pipeline: embed → PCA → cluster → seniority →
    cosine similarity → SVM → XGBoost ensemble → rank.

    Args:
        jd_text: The target job description text.
        resume_texts: List of resume text strings.

    Returns:
        DataFrame with candidates ranked by Final_Match_Score (0–100 %).

    Raises:
        ModelNotTrainedError: If models are not available.
        InferenceError: If inference fails.
    """
    models = _load_models()
    embedder = models["embedder"]
    pca = models["pca"]
    kmeans = models["kmeans"]
    dt = models["decision_tree"]
    svm = models["svm"]
    xgb = models["xgboost"]
    degree_enc = models["degree_encoder"]
    seniority_enc = models["seniority_encoder"]

    jd_embedding = embedder.encode([jd_text])
    results: list[dict[str, Any]] = []

    for idx, resume_text in enumerate(resume_texts):
        try:
            resume_embedding = embedder.encode([resume_text])
            resume_reduced = pca.transform(resume_embedding)
            cluster_id = int(kmeans.predict(resume_reduced)[0])

            degree = _extract_degree(resume_text)
            years_exp = _extract_years_experience(resume_text)
            name = _extract_name(resume_text, idx)

            degree_encoded = degree_enc.transform([[degree]])[0][0]
            dt_features = np.array([[degree_encoded, years_exp]])
            seniority = dt.predict(dt_features)[0]
            seniority_encoded = seniority_enc.transform([seniority])[0]

            cos_sim = cosine_similarity(resume_embedding, jd_embedding)[0][0]
            svm_features = np.array([[cos_sim, cluster_id, seniority_encoded]])
            svm_score = svm.predict_proba(svm_features)[0][1]

            ens_features = np.array([[
                degree_encoded, years_exp, cos_sim,
                cluster_id, seniority_encoded, svm_score,
            ]])
            final_score = round(xgb.predict_proba(ens_features)[0][1] * 100, 2)

            preview = resume_text[:RESUME_TEXT_PREVIEW_LENGTH]
            if len(resume_text) > RESUME_TEXT_PREVIEW_LENGTH:
                preview += "..."

            results.append({
                "Rank": 0,
                "Name": name,
                "Final_Match_Score": final_score,
                "SVM_Score": round(svm_score * 100, 2),
                "Cosine_Similarity": round(cos_sim * 100, 2),
                "Cluster_ID": cluster_id,
                "Seniority": seniority,
                "Degree": degree,
                "Years_Experience": years_exp,
                "Resume_Text": preview,
            })
        except Exception as exc:
            logger.error("Failed to process candidate %d: %s", idx + 1, exc)
            raise InferenceError(f"Candidate {idx + 1}: {exc}") from exc

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("Final_Match_Score", ascending=False).reset_index(drop=True)
    results_df["Rank"] = range(1, len(results_df) + 1)

    col_order = [
        "Rank", "Name", "Final_Match_Score", "SVM_Score", "Cosine_Similarity",
        "Cluster_ID", "Seniority", "Degree", "Years_Experience", "Resume_Text",
    ]
    return results_df[col_order]


def clear_model_cache() -> None:
    """Clear the model cache (useful after retraining)."""
    _model_cache.clear()
    logger.info("Model cache cleared")


if __name__ == "__main__":
    test_jd = (
        "We are looking for a Python developer with experience in machine learning, "
        "TensorFlow, and data analysis. 3+ years experience required."
    )
    test_resumes = [
        "John Smith is a professional with a Master degree and 5 years of experience. "
        "Core competencies include Python, TensorFlow, Scikit-Learn, Data Analysis.",
        "Jane Doe is a professional with a Bachelor degree and 1 years of experience. "
        "Core competencies include JavaScript, React, CSS, HTML.",
    ]
    results = evaluate_new_candidates(test_jd, test_resumes)
    print(results.to_string(index=False))
