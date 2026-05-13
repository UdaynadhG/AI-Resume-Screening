"""Tests for Phase 2: Evaluator."""

import pytest

from src.config import MODEL_DIR, REQUIRED_MODEL_FILES


# Skip all tests if models haven't been trained
pytestmark = pytest.mark.skipif(
    not all((MODEL_DIR / m).exists() for m in REQUIRED_MODEL_FILES),
    reason="Models not trained — run training pipeline first",
)


class TestEvaluator:
    """Test model evaluation metrics."""

    def test_evaluate_returns_dict(self):
        from src.evaluator import evaluate
        metrics = evaluate()
        assert isinstance(metrics, dict)

    def test_silhouette_in_range(self):
        from src.evaluator import evaluate
        metrics = evaluate()
        assert -1 <= metrics["silhouette_score"] <= 1

    def test_svm_accuracy_in_range(self):
        from src.evaluator import evaluate
        metrics = evaluate()
        assert 0 <= metrics["svm_accuracy"] <= 1

    def test_xgb_accuracy_in_range(self):
        from src.evaluator import evaluate
        metrics = evaluate()
        assert 0 <= metrics["xgb_accuracy"] <= 1

    def test_confusion_matrices_present(self):
        from src.evaluator import evaluate
        metrics = evaluate()
        assert "svm_confusion_matrix" in metrics
        assert "xgb_confusion_matrix" in metrics

    def test_classification_report_present(self):
        from src.evaluator import evaluate
        metrics = evaluate()
        assert "xgb_classification_report" in metrics
        assert "Suitable" in metrics["xgb_classification_report"]
