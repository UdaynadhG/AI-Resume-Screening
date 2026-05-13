"""Tests for Phase 0: Data Generator."""

import pandas as pd
import pytest

from src.data_generator import (
    ALL_SKILLS_POOL,
    JOB_DESCRIPTIONS,
    _compute_suitability,
    _generate_resume_text,
    generate_data,
)


class TestGenerateData:
    """Test synthetic data generation."""

    def test_returns_correct_types(self):
        df, jds = generate_data(n_candidates=10)
        assert isinstance(df, pd.DataFrame)
        assert isinstance(jds, list)

    def test_correct_candidate_count(self):
        df, _ = generate_data(n_candidates=50)
        assert len(df) == 50

    def test_dataframe_columns(self):
        df, _ = generate_data(n_candidates=10)
        expected_cols = {
            "Candidate_ID", "Name", "Degree", "Years_Experience",
            "Skills", "Raw_Resume_Text", "Target_JD_ID", "Is_Suitable",
        }
        assert expected_cols == set(df.columns)

    def test_candidate_id_format(self):
        df, _ = generate_data(n_candidates=5)
        for cid in df["Candidate_ID"]:
            assert cid.startswith("C_")
            assert len(cid) == 6  # C_0001

    def test_is_suitable_binary(self):
        df, _ = generate_data(n_candidates=100)
        assert set(df["Is_Suitable"].unique()).issubset({0, 1})

    def test_degrees_valid(self):
        df, _ = generate_data(n_candidates=100)
        valid = {"High School", "Bachelor", "Master", "PhD"}
        assert set(df["Degree"].unique()).issubset(valid)

    def test_jd_ids_valid(self):
        df, jds = generate_data(n_candidates=50)
        valid_ids = {jd["jd_id"] for jd in jds}
        assert set(df["Target_JD_ID"].unique()).issubset(valid_ids)

    def test_returns_five_jds(self):
        _, jds = generate_data(n_candidates=10)
        assert len(jds) == 5


class TestComputeSuitability:
    """Test ground-truth suitability computation."""

    def test_suitable_candidate(self):
        jd = {"required_skills": ["Python", "SQL", "AWS", "ETL"], "min_experience_years": 2}
        skills = ["Python", "SQL", "AWS"]  # 3/4 = 75% overlap
        assert _compute_suitability(skills, jd, years_exp=3) == 1

    def test_not_suitable_low_overlap(self):
        jd = {"required_skills": ["Python", "SQL", "AWS", "ETL"], "min_experience_years": 2}
        skills = ["Python"]  # 1/4 = 25% overlap
        assert _compute_suitability(skills, jd, years_exp=5) == 0

    def test_not_suitable_low_experience(self):
        jd = {"required_skills": ["Python", "SQL"], "min_experience_years": 5}
        skills = ["Python", "SQL"]  # 100% overlap but low experience
        assert _compute_suitability(skills, jd, years_exp=2) == 0

    def test_case_insensitive(self):
        jd = {"required_skills": ["Python", "SQL"], "min_experience_years": 0}
        skills = ["python", "sql"]
        assert _compute_suitability(skills, jd, years_exp=0) == 1


class TestGenerateResumeText:
    """Test resume text generation."""

    def test_contains_name(self):
        text = _generate_resume_text("John Doe", "Master", 5, ["Python"])
        assert "John Doe" in text

    def test_contains_degree(self):
        text = _generate_resume_text("Jane", "PhD", 3, ["SQL"])
        assert "PhD" in text

    def test_contains_skills(self):
        text = _generate_resume_text("X", "Bachelor", 2, ["Python", "AWS"])
        assert "Python" in text
        assert "AWS" in text
