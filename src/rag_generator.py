"""
RAG Generator — Phase 4
=========================
Generates human-readable justification summaries for top candidates.
Uses LangChain + DeepSeek API when available; falls back to an intelligent
template-based generator otherwise.
"""

import os
from typing import Any

import pandas as pd

from src.config import (
    DEEPSEEK_API_BASE,
    DEEPSEEK_API_KEY,
    DEEPSEEK_MODEL_NAME,
    LLM_TEMPERATURE,
    TOP_CANDIDATES_FOR_RAG,
)
from src.exceptions import RAGGenerationError
from src.logger import get_logger

logger = get_logger(__name__)


def _build_candidate_context(candidates: pd.DataFrame) -> str:
    """Build a structured context string from top candidates data."""
    parts = []
    for _, row in candidates.iterrows():
        parts.append(
            f"- **{row['Name']}** (Rank #{row['Rank']})\n"
            f"  - Final Match Score: {row['Final_Match_Score']}%\n"
            f"  - SVM Boundary Score: {row['SVM_Score']}%\n"
            f"  - Cosine Similarity: {row['Cosine_Similarity']}%\n"
            f"  - Cluster ID: {row['Cluster_ID']}\n"
            f"  - Seniority: {row['Seniority']}\n"
            f"  - Degree: {row['Degree']}\n"
            f"  - Experience: {row['Years_Experience']} years\n"
            f"  - Resume Excerpt: {row['Resume_Text']}\n"
        )
    return "\n".join(parts)


def _template_based_justification(jd_text: str, candidates: pd.DataFrame) -> str:
    """Generate justification using template logic (no LLM required)."""
    if candidates.empty:
        return "No candidates were evaluated."

    top = candidates.iloc[0]
    n = len(candidates)

    # Paragraph 1: top candidate assessment
    p1 = [
        f"After evaluating the submitted resumes against the provided job description, "
        f"our ML pipeline has identified {n} top candidate{'s' if n > 1 else ''}. "
    ]
    p1.append(
        f"The highest-ranked candidate is **{top['Name']}** with an ensemble match score "
        f"of **{top['Final_Match_Score']}%**. "
        f"This candidate demonstrates strong semantic alignment with the job description "
        f"(cosine similarity: {top['Cosine_Similarity']}%) and was classified as "
        f"**{top['Seniority']}**-level with {top['Years_Experience']} years of experience "
        f"and a {top['Degree']} degree. "
    )
    if top["SVM_Score"] >= 50:
        p1.append(
            f"The SVM boundary classifier confirmed suitability "
            f"with a confidence of {top['SVM_Score']}%. "
        )
    else:
        p1.append(
            f"While the SVM boundary score ({top['SVM_Score']}%) suggests some uncertainty, "
            f"the ensemble model's comprehensive evaluation yielded a strong overall score. "
        )

    # Paragraph 2: comparative analysis
    p2 = []
    if n >= 2:
        s = candidates.iloc[1]
        p2.append(
            f"The second-ranked candidate, **{s['Name']}**, achieved a match score of "
            f"**{s['Final_Match_Score']}%** with cosine similarity of {s['Cosine_Similarity']}%. "
        )
    if n >= 3:
        t = candidates.iloc[2]
        p2.append(
            f"**{t['Name']}** rounds out the top three with a score of "
            f"**{t['Final_Match_Score']}%**. "
        )
    p2.append(
        f"All candidates were clustered using K-Means (cluster IDs: "
        f"{', '.join(str(c) for c in candidates['Cluster_ID'].values)}) "
        f"and evaluated through a multi-stage pipeline combining semantic embeddings, "
        f"decision tree seniority classification, SVM boundary detection, and XGBoost "
        f"ensemble scoring to produce robust, interpretable rankings."
    )

    return "".join(p1) + "\n\n" + "".join(p2)


def _llm_based_justification(jd_text: str, candidates: pd.DataFrame, api_key: str) -> str:
    """Generate justification using LangChain + DeepSeek API."""
    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_community.chat_models import ChatOpenAI

        context = _build_candidate_context(candidates)
        prompt = ChatPromptTemplate.from_template(
            "You are an expert HR analyst. Based on the job description and candidate "
            "evaluation data below, write exactly 2 paragraphs justifying why these are "
            "the best candidates for the role.\n\n"
            "Paragraph 1: Focus on the top candidate — their semantic match (cosine "
            "similarity), feature match (seniority, experience, degree), and why the "
            "ML ensemble rated them highest.\n\n"
            "Paragraph 2: Compare all top candidates, mention their K-Means clusters, "
            "SVM boundary scores, and explain the multi-stage ML pipeline's confidence.\n\n"
            "## Job Description:\n{jd_text}\n\n"
            "## Top Candidates:\n{candidates}\n\n"
            "Write the justification now (exactly 2 paragraphs, no headers):"
        )

        llm = ChatOpenAI(
            model=DEEPSEEK_MODEL_NAME,
            temperature=LLM_TEMPERATURE,
            openai_api_key=api_key,
            openai_api_base=DEEPSEEK_API_BASE,
        )
        chain = prompt | llm
        result = chain.invoke({"jd_text": jd_text, "candidates": context})
        return result.content

    except Exception as exc:
        logger.warning("LLM generation failed: %s — falling back to template", exc)
        return _template_based_justification(jd_text, candidates)


def generate_justification(
    jd_text: str,
    candidates_df: pd.DataFrame,
    api_key_override: str | None = None,
) -> str:
    """Generate a 2-paragraph justification for top candidates.

    Uses LangChain + DeepSeek when an API key is available, otherwise
    falls back to template-based generation.

    Args:
        jd_text: The job description text.
        candidates_df: DataFrame from the inference engine.
        api_key_override: Optional API key (overrides env/config).

    Returns:
        A 2-paragraph justification string.
    """
    top = candidates_df.head(TOP_CANDIDATES_FOR_RAG)
    api_key = api_key_override or DEEPSEEK_API_KEY

    if api_key and api_key.strip():
        logger.info("Using LLM-based generation (DeepSeek)...")
        return _llm_based_justification(jd_text, top, api_key)
    else:
        logger.info("Using template-based generation (no API key configured)...")
        return _template_based_justification(jd_text, top)


if __name__ == "__main__":
    test_data = pd.DataFrame([
        {"Rank": 1, "Name": "Alice Chen", "Final_Match_Score": 92.5,
         "SVM_Score": 88.3, "Cosine_Similarity": 78.2, "Cluster_ID": 2,
         "Seniority": "Senior", "Degree": "Master", "Years_Experience": 7,
         "Resume_Text": "Alice Chen is a senior ML engineer..."},
        {"Rank": 2, "Name": "Bob Kumar", "Final_Match_Score": 85.1,
         "SVM_Score": 72.1, "Cosine_Similarity": 71.5, "Cluster_ID": 2,
         "Seniority": "Mid", "Degree": "Bachelor", "Years_Experience": 4,
         "Resume_Text": "Bob Kumar is a software developer..."},
    ])
    jd = "We need a Machine Learning Engineer with Python, TensorFlow."
    print(generate_justification(jd, test_data))
