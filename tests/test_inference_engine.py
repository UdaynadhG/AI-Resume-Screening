"""Tests for Phase 3: Inference Engine."""

import pytest

from src.inference_engine import _extract_degree, _extract_name, _extract_years_experience


class TestExtractDegree:
    """Test degree extraction from resume text."""

    def test_phd(self):
        assert _extract_degree("Has a PhD in Computer Science") == "PhD"

    def test_master(self):
        assert _extract_degree("Holds a Master degree in AI") == "Master"

    def test_bachelor(self):
        assert _extract_degree("Earned a Bachelor of Science") == "Bachelor"

    def test_btech(self):
        assert _extract_degree("Completed B.Tech from IIT") == "Bachelor"

    def test_default_high_school(self):
        assert _extract_degree("Self-taught developer with great skills") == "High School"

    def test_case_insensitive(self):
        assert _extract_degree("has a PHD in physics") == "PhD"


class TestExtractYearsExperience:
    """Test experience extraction from resume text."""

    def test_standard_pattern(self):
        assert _extract_years_experience("5 years of experience in ML") == 5

    def test_plus_pattern(self):
        assert _extract_years_experience("3+ years experience") == 3

    def test_professional_pattern(self):
        assert _extract_years_experience("10 years of professional work") == 10

    def test_default_fallback(self):
        assert _extract_years_experience("No numeric data here") == 2

    def test_cap_at_max(self):
        assert _extract_years_experience("50 years of experience") == 30


class TestExtractName:
    """Test name extraction from resume text."""

    def test_standard_name(self):
        assert _extract_name("John Smith is a developer", 0) == "John Smith"

    def test_three_word_name(self):
        assert _extract_name("Alice Bob Chen is a professional", 0) == "Alice Bob Chen"

    def test_fallback(self):
        assert _extract_name("123 not a name", 2) == "Candidate 3"
