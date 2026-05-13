"""Tests for Phase 4: RAG Generator."""

import pandas as pd
import pytest

from src.rag_generator import _build_candidate_context, _template_based_justification


@pytest.fixture
def sample_candidates() -> pd.DataFrame:
    """Create sample candidate data for testing."""
    return pd.DataFrame([
        {
            "Rank": 1, "Name": "Alice Chen", "Final_Match_Score": 92.5,
            "SVM_Score": 88.3, "Cosine_Similarity": 78.2, "Cluster_ID": 2,
            "Seniority": "Senior", "Degree": "Master", "Years_Experience": 7,
            "Resume_Text": "Alice Chen is a senior ML engineer...",
        },
        {
            "Rank": 2, "Name": "Bob Kumar", "Final_Match_Score": 85.1,
            "SVM_Score": 72.1, "Cosine_Similarity": 71.5, "Cluster_ID": 2,
            "Seniority": "Mid", "Degree": "Bachelor", "Years_Experience": 4,
            "Resume_Text": "Bob Kumar is a software developer...",
        },
        {
            "Rank": 3, "Name": "Carol White", "Final_Match_Score": 78.9,
            "SVM_Score": 65.4, "Cosine_Similarity": 68.0, "Cluster_ID": 1,
            "Seniority": "Mid", "Degree": "Master", "Years_Experience": 5,
            "Resume_Text": "Carol White is a data scientist...",
        },
    ])


class TestBuildCandidateContext:
    """Test context building for LLM prompt."""

    def test_contains_candidate_names(self, sample_candidates):
        context = _build_candidate_context(sample_candidates)
        assert "Alice Chen" in context
        assert "Bob Kumar" in context

    def test_contains_scores(self, sample_candidates):
        context = _build_candidate_context(sample_candidates)
        assert "92.5%" in context
        assert "88.3%" in context


class TestTemplateJustification:
    """Test template-based justification generation."""

    def test_non_empty_output(self, sample_candidates):
        result = _template_based_justification("ML Engineer role", sample_candidates)
        assert len(result) > 100

    def test_mentions_top_candidate(self, sample_candidates):
        result = _template_based_justification("ML Engineer role", sample_candidates)
        assert "Alice Chen" in result

    def test_mentions_score(self, sample_candidates):
        result = _template_based_justification("ML Engineer role", sample_candidates)
        assert "92.5%" in result

    def test_empty_candidates(self):
        empty = pd.DataFrame()
        result = _template_based_justification("Some JD", empty)
        assert "No candidates" in result

    def test_has_two_paragraphs(self, sample_candidates):
        result = _template_based_justification("ML role", sample_candidates)
        paragraphs = [p.strip() for p in result.split("\n\n") if p.strip()]
        assert len(paragraphs) >= 2
