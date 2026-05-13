"""
Training Pipeline — Phase 1
==============================
Multi-stage training: Embeddings → PCA → K-Means → Decision Tree → SVM → XGBoost.
All artefacts are saved to ``models/``.
"""

import json
import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity as cos_sim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    DATA_DIR, DEGREE_OPTIONS, DT_MAX_DEPTH, EMBEDDING_BATCH_SIZE,
    EMBEDDING_MODEL_NAME, ENSEMBLE_FEATURE_COLS, KMEANS_N_CLUSTERS,
    KMEANS_N_INIT, MODEL_DIR, MODEL_FILES, PCA_N_COMPONENTS, RANDOM_SEED,
    SVM_C, SVM_FEATURE_COLS, SVM_GAMMA, SVM_KERNEL, TEST_SIZE,
    XGB_EVAL_METRIC, XGB_LEARNING_RATE, XGB_MAX_DEPTH, XGB_N_ESTIMATORS,
)
from src.exceptions import DataNotFoundError
from src.logger import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


def _derive_seniority(years: int) -> str:
    """Map years of experience to seniority label."""
    if years < 3:
        return "Junior"
    elif years < 7:
        return "Mid"
    return "Senior"


def run_training_pipeline() -> dict[str, Any]:
    """Execute the full training pipeline.

    Returns:
        Dictionary with training metrics.

    Raises:
        DataNotFoundError: If synthetic data files are missing.
    """
    logger.info("=" * 60)
    logger.info("  Phase 1 — Training Pipeline")
    logger.info("=" * 60)

    # Step A: Ingestion
    logger.info("Step A: Loading synthetic data...")
    csv_path = DATA_DIR / "generated_resumes.csv"
    jd_path = DATA_DIR / "generated_jds.json"

    if not csv_path.exists():
        raise DataNotFoundError(str(csv_path))
    if not jd_path.exists():
        raise DataNotFoundError(str(jd_path))

    df = pd.read_csv(csv_path)
    with open(jd_path, "r", encoding="utf-8") as f:
        jds: list[dict] = json.load(f)

    logger.info("Loaded %d candidates, %d JDs", len(df), len(jds))

    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=df["Is_Suitable"],
    )
    joblib.dump(
        {"train_index": train_df.index.tolist(), "test_index": test_df.index.tolist()},
        MODEL_DIR / MODEL_FILES["train_test_split"],
    )
    logger.info("Train: %d, Test: %d", len(train_df), len(test_df))

    # Step B: Embeddings → PCA → K-Means
    logger.info("Step B: Generating sentence embeddings...")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    all_embeddings = np.array(
        embedder.encode(df["Raw_Resume_Text"].tolist(), show_progress_bar=True, batch_size=EMBEDDING_BATCH_SIZE)
    )
    joblib.dump(all_embeddings, MODEL_DIR / MODEL_FILES["all_embeddings"])

    jd_texts = [jd["description"] for jd in jds]
    jd_embeddings = embedder.encode(jd_texts, show_progress_bar=False)
    jd_embed_map = {jd["jd_id"]: emb for jd, emb in zip(jds, jd_embeddings)}
    joblib.dump(jd_embed_map, MODEL_DIR / MODEL_FILES["jd_embeddings"])

    logger.info("Training PCA (%d → %d)...", all_embeddings.shape[1], PCA_N_COMPONENTS)
    pca = PCA(n_components=PCA_N_COMPONENTS, random_state=RANDOM_SEED)
    pca.fit(all_embeddings[train_df.index])
    all_reduced = pca.transform(all_embeddings)
    joblib.dump(pca, MODEL_DIR / MODEL_FILES["pca"])
    logger.info("PCA explained variance: %.4f", pca.explained_variance_ratio_.sum())

    logger.info("Training K-Means (k=%d)...", KMEANS_N_CLUSTERS)
    kmeans = KMeans(n_clusters=KMEANS_N_CLUSTERS, random_state=RANDOM_SEED, n_init=KMEANS_N_INIT)
    kmeans.fit(all_reduced[train_df.index])
    df["Cluster_ID"] = kmeans.predict(all_reduced)
    joblib.dump(kmeans, MODEL_DIR / MODEL_FILES["kmeans"])

    # Step C: Decision Tree for Seniority
    logger.info("Step C: Training Decision Tree...")
    df["Seniority_Level"] = df["Years_Experience"].apply(_derive_seniority)
    degree_encoder = OrdinalEncoder(categories=[DEGREE_OPTIONS])
    df["Degree_Encoded"] = degree_encoder.fit_transform(df[["Degree"]])
    joblib.dump(degree_encoder, MODEL_DIR / MODEL_FILES["degree_encoder"])

    seniority_encoder = LabelEncoder()
    df["Seniority_Encoded"] = seniority_encoder.fit_transform(df["Seniority_Level"])
    joblib.dump(seniority_encoder, MODEL_DIR / MODEL_FILES["seniority_encoder"])

    dt_features = df.loc[train_df.index, ["Degree_Encoded", "Years_Experience"]].values
    dt_labels = df.loc[train_df.index, "Seniority_Level"].values
    dt_model = DecisionTreeClassifier(max_depth=DT_MAX_DEPTH, random_state=RANDOM_SEED)
    dt_model.fit(dt_features, dt_labels)
    joblib.dump(dt_model, MODEL_DIR / MODEL_FILES["decision_tree"])

    df["Predicted_Seniority"] = dt_model.predict(df[["Degree_Encoded", "Years_Experience"]].values)
    df["Predicted_Seniority_Encoded"] = seniority_encoder.transform(df["Predicted_Seniority"])
    dt_train_acc = dt_model.score(dt_features, dt_labels)
    logger.info("Decision Tree accuracy: %.4f", dt_train_acc)

    # Step D: SVM
    logger.info("Step D: Training SVM...")
    cosine_scores = []
    for idx, row in df.iterrows():
        resume_emb = all_embeddings[idx].reshape(1, -1)
        jd_emb = jd_embed_map[row["Target_JD_ID"]].reshape(1, -1)
        cosine_scores.append(cos_sim(resume_emb, jd_emb)[0][0])
    df["Cosine_Similarity"] = cosine_scores

    X_svm_train = df.loc[train_df.index, SVM_FEATURE_COLS].values
    y_svm_train = df.loc[train_df.index, "Is_Suitable"].values
    svm_model = SVC(kernel=SVM_KERNEL, probability=True, random_state=RANDOM_SEED, C=SVM_C, gamma=SVM_GAMMA)
    svm_model.fit(X_svm_train, y_svm_train)
    joblib.dump(svm_model, MODEL_DIR / MODEL_FILES["svm"])

    df["SVM_Score"] = svm_model.predict_proba(df[SVM_FEATURE_COLS].values)[:, 1]
    df["SVM_Prediction"] = svm_model.predict(df[SVM_FEATURE_COLS].values)
    svm_train_acc = svm_model.score(X_svm_train, y_svm_train)
    logger.info("SVM accuracy: %.4f", svm_train_acc)

    # Step E: XGBoost Ensemble
    logger.info("Step E: Training XGBoost...")
    X_ens_train = df.loc[train_df.index, ENSEMBLE_FEATURE_COLS].values
    y_ens_train = df.loc[train_df.index, "Is_Suitable"].values
    xgb_model = XGBClassifier(
        n_estimators=XGB_N_ESTIMATORS, max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE, random_state=RANDOM_SEED,
        use_label_encoder=False, eval_metric=XGB_EVAL_METRIC,
    )
    xgb_model.fit(X_ens_train, y_ens_train)
    joblib.dump(xgb_model, MODEL_DIR / MODEL_FILES["xgboost"])
    joblib.dump(ENSEMBLE_FEATURE_COLS, MODEL_DIR / MODEL_FILES["ensemble_feature_cols"])
    xgb_train_acc = xgb_model.score(X_ens_train, y_ens_train)
    logger.info("XGBoost accuracy: %.4f", xgb_train_acc)

    # Save enriched data
    df.to_csv(DATA_DIR / "enriched_resumes.csv", index=False)
    logger.info("All models trained and saved to %s", MODEL_DIR)

    return {
        "dt_train_accuracy": dt_train_acc,
        "svm_train_accuracy": svm_train_acc,
        "xgb_train_accuracy": xgb_train_acc,
        "n_train": len(train_df),
        "n_test": len(test_df),
    }


if __name__ == "__main__":
    run_training_pipeline()
