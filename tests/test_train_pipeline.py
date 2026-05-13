"""Tests for Phase 1: Training Pipeline."""

import os
import pytest

from src.config import MODEL_DIR, DATA_DIR, REQUIRED_MODEL_FILES


class TestTrainingPipeline:
    """Test that the training pipeline produces expected artefacts.

    NOTE: These tests assume that data generation and training have
    already been run. They verify the *output* rather than re-running
    the full pipeline (which is slow due to embedding computation).
    """

    def test_data_files_exist(self):
        """Verify synthetic data files are present."""
        assert (DATA_DIR / "generated_resumes.csv").exists(), "generated_resumes.csv missing"
        assert (DATA_DIR / "generated_jds.json").exists(), "generated_jds.json missing"

    def test_all_required_models_exist(self):
        """Verify all required model artefacts were created."""
        for model_file in REQUIRED_MODEL_FILES:
            path = MODEL_DIR / model_file
            assert path.exists(), f"Missing model: {model_file}"

    def test_enriched_data_exists(self):
        """Verify enriched dataset was saved."""
        assert (DATA_DIR / "enriched_resumes.csv").exists(), "enriched_resumes.csv missing"

    def test_train_test_split_exists(self):
        """Verify train/test split indices were saved."""
        import joblib
        split_path = MODEL_DIR / "train_test_split.joblib"
        assert split_path.exists()
        split = joblib.load(split_path)
        assert "train_index" in split
        assert "test_index" in split
        assert len(split["train_index"]) > 0
        assert len(split["test_index"]) > 0

    def test_model_files_not_empty(self):
        """Verify model files have non-zero size."""
        for model_file in REQUIRED_MODEL_FILES:
            path = MODEL_DIR / model_file
            if path.exists():
                assert path.stat().st_size > 0, f"{model_file} is empty"
