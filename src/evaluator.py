"""
Model Evaluator — Phase 2
===========================
Evaluates trained models on the held-out test split and reports metrics
for K-Means, SVM, and XGBoost.
"""

import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)

from src.config import DATA_DIR, ENSEMBLE_FEATURE_COLS, MODEL_DIR, MODEL_FILES, SVM_FEATURE_COLS
from src.exceptions import DataNotFoundError, ModelNotTrainedError
from src.logger import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


def evaluate() -> dict[str, Any]:
    """Run full evaluation on the test split.

    Returns:
        Dictionary of evaluation metrics including silhouette score,
        SVM accuracy/precision/recall/F1, XGBoost accuracy, and
        classification report text.

    Raises:
        DataNotFoundError: If enriched data is missing.
        ModelNotTrainedError: If model artefacts are missing.
    """
    logger.info("=" * 60)
    logger.info("  Phase 2 — Model Evaluation")
    logger.info("=" * 60)

    enriched_path = DATA_DIR / "enriched_resumes.csv"
    if not enriched_path.exists():
        raise DataNotFoundError(str(enriched_path))

    df = pd.read_csv(enriched_path)
    split = joblib.load(MODEL_DIR / MODEL_FILES["train_test_split"])
    test_idx = split["test_index"]
    test_df = df.loc[test_idx]

    # Load models
    try:
        pca = joblib.load(MODEL_DIR / MODEL_FILES["pca"])
        kmeans = joblib.load(MODEL_DIR / MODEL_FILES["kmeans"])
        svm_model = joblib.load(MODEL_DIR / MODEL_FILES["svm"])
        xgb_model = joblib.load(MODEL_DIR / MODEL_FILES["xgboost"])
        all_embeddings = joblib.load(MODEL_DIR / MODEL_FILES["all_embeddings"])
    except FileNotFoundError as exc:
        raise ModelNotTrainedError() from exc

    # --- K-Means Silhouette Score ---
    logger.info("Evaluating K-Means clustering...")
    test_embeddings = all_embeddings[test_idx]
    test_reduced = pca.transform(test_embeddings)
    test_clusters = kmeans.predict(test_reduced)
    sil_score = silhouette_score(test_reduced, test_clusters)
    logger.info("Silhouette Score: %.4f", sil_score)

    # --- SVM ---
    logger.info("Evaluating SVM classifier...")
    X_svm_test = test_df[SVM_FEATURE_COLS].values
    y_test = test_df["Is_Suitable"].values
    svm_preds = svm_model.predict(X_svm_test)

    svm_acc = accuracy_score(y_test, svm_preds)
    svm_prec = precision_score(y_test, svm_preds, zero_division=0)
    svm_rec = recall_score(y_test, svm_preds, zero_division=0)
    svm_f1 = f1_score(y_test, svm_preds, zero_division=0)
    svm_cm = confusion_matrix(y_test, svm_preds).tolist()
    logger.info("SVM — Acc: %.4f  Prec: %.4f  Rec: %.4f  F1: %.4f", svm_acc, svm_prec, svm_rec, svm_f1)

    # --- XGBoost ---
    logger.info("Evaluating XGBoost ensemble...")
    X_ens_test = test_df[ENSEMBLE_FEATURE_COLS].values
    xgb_preds = xgb_model.predict(X_ens_test)
    xgb_acc = accuracy_score(y_test, xgb_preds)
    xgb_f1 = f1_score(y_test, xgb_preds, zero_division=0)
    xgb_prec = precision_score(y_test, xgb_preds, zero_division=0)
    xgb_rec = recall_score(y_test, xgb_preds, zero_division=0)
    xgb_cm = confusion_matrix(y_test, xgb_preds).tolist()

    report = classification_report(y_test, xgb_preds, target_names=["Not Suitable", "Suitable"])
    logger.info("XGBoost — Acc: %.4f  F1: %.4f", xgb_acc, xgb_f1)
    logger.info("Classification Report:\n%s", report)

    logger.info("Evaluation complete")

    return {
        "silhouette_score": sil_score,
        "svm_accuracy": svm_acc,
        "svm_precision": svm_prec,
        "svm_recall": svm_rec,
        "svm_f1": svm_f1,
        "svm_confusion_matrix": svm_cm,
        "xgb_accuracy": xgb_acc,
        "xgb_precision": xgb_prec,
        "xgb_recall": xgb_rec,
        "xgb_f1": xgb_f1,
        "xgb_confusion_matrix": xgb_cm,
        "xgb_classification_report": report,
    }


if __name__ == "__main__":
    evaluate()
