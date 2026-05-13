"""
Data Generator — Phase 0
==========================
Generates synthetic resume and job description data for the ML-RAG pipeline.

This module creates:
- **Job Descriptions**: 5 distinct roles with required skills, descriptions,
  and minimum experience thresholds.
- **Candidate Profiles**: N synthetic candidates (default 1,000), each with
  a name, degree, years of experience, skill set, resume text, target JD,
  and a ground-truth suitability label.

Usage::

    from src.data_generator import generate_data, save_data
    df, jds = generate_data(n_candidates=1000)
    save_data(df, jds)
"""

import json
import random
from typing import Any

import pandas as pd
from faker import Faker

from src.config import (
    DATA_DIR,
    DEFAULT_NUM_CANDIDATES,
    DEGREE_OPTIONS,
    DEGREE_WEIGHTS,
    RANDOM_SEED,
)
from src.logger import get_logger

logger = get_logger(__name__)

fake = Faker()
Faker.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# ---------------------------------------------------------------------------
# Job Descriptions
# ---------------------------------------------------------------------------
JOB_DESCRIPTIONS: list[dict[str, Any]] = [
    {
        "jd_id": "JD_001",
        "title": "Data Engineer",
        "description": (
            "We are looking for a Data Engineer to design, build, and maintain "
            "scalable data pipelines. The ideal candidate has strong SQL skills, "
            "experience with cloud platforms, and proficiency in Python."
        ),
        "required_skills": ["Python", "SQL", "Apache Spark", "AWS", "ETL", "Airflow", "Data Modeling"],
        "min_experience_years": 2,
    },
    {
        "jd_id": "JD_002",
        "title": "Frontend Developer",
        "description": (
            "Seeking a talented Frontend Developer to create responsive, "
            "accessible web applications. Must be proficient in modern "
            "JavaScript frameworks and have a keen eye for UI/UX design."
        ),
        "required_skills": ["JavaScript", "React", "CSS", "HTML", "TypeScript", "Figma", "REST API"],
        "min_experience_years": 1,
    },
    {
        "jd_id": "JD_003",
        "title": "Machine Learning Engineer",
        "description": (
            "Join our AI team as an ML Engineer. You will develop and deploy "
            "machine learning models at scale, work with large datasets, and "
            "collaborate with research scientists."
        ),
        "required_skills": ["Python", "TensorFlow", "PyTorch", "Scikit-Learn", "MLOps", "Docker", "Statistics"],
        "min_experience_years": 3,
    },
    {
        "jd_id": "JD_004",
        "title": "DevOps Engineer",
        "description": (
            "We need a DevOps Engineer to automate infrastructure, manage CI/CD "
            "pipelines, and ensure high availability of production systems."
        ),
        "required_skills": ["Docker", "Kubernetes", "Terraform", "AWS", "CI/CD", "Linux", "Monitoring"],
        "min_experience_years": 2,
    },
    {
        "jd_id": "JD_005",
        "title": "Product Manager",
        "description": (
            "Looking for an experienced Product Manager to drive product strategy, "
            "work cross-functionally with engineering and design teams, and "
            "deliver user-centric products."
        ),
        "required_skills": [
            "Product Strategy", "Agile", "User Research",
            "Data Analysis", "Roadmapping", "Stakeholder Management",
        ],
        "min_experience_years": 3,
    },
]

# ---------------------------------------------------------------------------
# Skill Pool
# ---------------------------------------------------------------------------
ALL_SKILLS_POOL: list[str] = [
    "Python", "SQL", "Apache Spark", "AWS", "ETL", "Airflow", "Data Modeling",
    "JavaScript", "React", "CSS", "HTML", "TypeScript", "Figma", "REST API",
    "TensorFlow", "PyTorch", "Scikit-Learn", "MLOps", "Docker", "Statistics",
    "Kubernetes", "Terraform", "CI/CD", "Linux", "Monitoring",
    "Product Strategy", "Agile", "User Research", "Data Analysis", "Roadmapping",
    "Stakeholder Management", "Java", "Go", "Rust", "C++", "R",
    "Tableau", "Power BI", "Excel", "Communication", "Leadership",
    "Node.js", "GraphQL", "MongoDB", "PostgreSQL", "Redis",
]


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _generate_resume_text(name: str, degree: str, years_exp: int, skills: list[str]) -> str:
    """Generate a multi-sentence synthetic resume paragraph.

    Args:
        name: Candidate's full name.
        degree: Highest degree attained.
        years_exp: Years of professional experience.
        skills: List of technical / professional skills.

    Returns:
        A synthetic resume paragraph as a single string.
    """
    skill_str = ", ".join(skills)
    company = fake.company()
    city = fake.city()
    lines = [
        f"{name} is a professional with a {degree} degree and {years_exp} years of experience.",
        f"Currently based in {city}, previously worked at {company}.",
        f"Core competencies include {skill_str}.",
        f"{fake.sentence()} {fake.sentence()}",
        "Passionate about leveraging technology to solve complex problems.",
    ]
    return " ".join(lines)


def _compute_suitability(candidate_skills: list[str], jd: dict[str, Any], years_exp: int) -> int:
    """Compute ground-truth suitability label.

    A candidate is considered **suitable** (label = 1) if:
    - They possess at least 50 % of the JD's required skills.
    - Their experience meets or exceeds the JD minimum.

    Args:
        candidate_skills: Skills the candidate possesses.
        jd: Job description dictionary.
        years_exp: Candidate's years of experience.

    Returns:
        ``1`` if suitable, ``0`` otherwise.
    """
    required = {s.lower() for s in jd["required_skills"]}
    possessed = {s.lower() for s in candidate_skills}
    overlap = len(required & possessed) / len(required) if required else 0
    meets_experience = years_exp >= jd["min_experience_years"]
    return 1 if (overlap >= 0.50 and meets_experience) else 0


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def generate_data(n_candidates: int = DEFAULT_NUM_CANDIDATES) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Generate synthetic candidate resumes and job descriptions.

    Args:
        n_candidates: Number of candidate profiles to generate.

    Returns:
        A tuple of ``(DataFrame, list_of_JDs)`` where the DataFrame contains
        one row per candidate and the list holds all job description dicts.
    """
    logger.info("Phase 0 — Synthetic Data Generation")
    logger.info("Generating %d candidate profiles across %d JDs...", n_candidates, len(JOB_DESCRIPTIONS))

    rows: list[dict[str, Any]] = []
    for i in range(n_candidates):
        jd = random.choice(JOB_DESCRIPTIONS)
        degree = random.choices(DEGREE_OPTIONS, weights=DEGREE_WEIGHTS, k=1)[0]
        years_exp = random.randint(0, 15)

        # Skill generation: mix of JD-relevant + random skills
        n_relevant = random.randint(1, len(jd["required_skills"]))
        relevant_skills = random.sample(jd["required_skills"], n_relevant)
        n_random = random.randint(0, 4)
        random_skills = random.sample(
            [s for s in ALL_SKILLS_POOL if s not in relevant_skills],
            min(n_random, len(ALL_SKILLS_POOL) - len(relevant_skills)),
        )
        skills = list(set(relevant_skills + random_skills))

        name = fake.name()
        resume_text = _generate_resume_text(name, degree, years_exp, skills)
        is_suitable = _compute_suitability(skills, jd, years_exp)

        rows.append({
            "Candidate_ID": f"C_{i + 1:04d}",
            "Name": name,
            "Degree": degree,
            "Years_Experience": years_exp,
            "Skills": ", ".join(skills),
            "Raw_Resume_Text": resume_text,
            "Target_JD_ID": jd["jd_id"],
            "Is_Suitable": is_suitable,
        })

    df = pd.DataFrame(rows)

    # Log distribution stats
    logger.info("Label distribution:\n%s", df["Is_Suitable"].value_counts().to_string())
    logger.info("Degree distribution:\n%s", df["Degree"].value_counts().to_string())
    logger.info("JD distribution:\n%s", df["Target_JD_ID"].value_counts().to_string())

    return df, JOB_DESCRIPTIONS


def save_data(df: pd.DataFrame, jds: list[dict[str, Any]]) -> dict[str, int]:
    """Persist generated data to disk.

    Saves:
    - ``data/generated_resumes.csv``
    - ``data/generated_jds.json``

    Args:
        df: Candidate DataFrame.
        jds: List of job description dictionaries.

    Returns:
        Summary dict with ``n_candidates`` and ``n_jds`` counts.
    """
    jd_path = DATA_DIR / "generated_jds.json"
    with open(jd_path, "w", encoding="utf-8") as f:
        json.dump(jds, f, indent=2)
    logger.info("Saved %d Job Descriptions → %s", len(jds), jd_path)

    csv_path = DATA_DIR / "generated_resumes.csv"
    df.to_csv(csv_path, index=False)
    logger.info("Saved %d candidate profiles → %s", len(df), csv_path)

    return {"n_candidates": len(df), "n_jds": len(jds)}


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data_frame, job_descriptions = generate_data()
    save_data(data_frame, job_descriptions)
