"""
ML-RAG Resume Screener — Streamlit Application
=================================================
Production-grade web interface tying together all 5 pipeline phases.

Features:
- Tabbed interface: Screening | Evaluation Dashboard | Pipeline Controls
- PDF resume upload with progress tracking
- CSV export of screening results
- Evaluation charts: bar charts, confusion matrix heatmap
- Session state for persistent results
- API key configuration via sidebar
"""

import os
import sys
import io

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np

from src.config import DATA_DIR, MODEL_DIR, REQUIRED_MODEL_FILES

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ML-RAG Resume Screener",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2rem 1.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        text-align: center;
    }
    .main-header h1 { font-size: 2.2rem; font-weight: 700; margin-bottom: 0.3rem; }
    .main-header p { font-size: 1rem; opacity: 0.9; font-weight: 300; }
    .main-header .version-badge {
        display: inline-block; margin-top: 0.5rem;
        background: rgba(255,255,255,0.2); padding: 2px 12px;
        border-radius: 12px; font-size: 0.75rem; font-weight: 500;
    }

    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.2rem; border-radius: 12px; text-align: center;
        border: 1px solid rgba(0,0,0,0.08);
    }
    .metric-card h3 { font-size: 0.8rem; color: #666; margin-bottom: 0.2rem; font-weight: 500; }
    .metric-card .value { font-size: 1.8rem; font-weight: 700; color: #2d3748; }

    .rag-summary {
        background: linear-gradient(135deg, #e0e7ff 0%, #c7d2fe 100%);
        border-left: 5px solid #667eea; padding: 1.5rem;
        border-radius: 0 12px 12px 0; margin: 1rem 0;
        font-size: 0.95rem; line-height: 1.7; color: #1e293b;
    }

    .score-high { background: linear-gradient(135deg, #10b981, #059669); color: white; padding: 4px 12px; border-radius: 20px; font-weight: 600; }
    .score-mid { background: linear-gradient(135deg, #f59e0b, #d97706); color: white; padding: 4px 12px; border-radius: 20px; font-weight: 600; }
    .score-low { background: linear-gradient(135deg, #ef4444, #dc2626); color: white; padding: 4px 12px; border-radius: 20px; font-weight: 600; }

    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1e1b4b 0%, #312e81 100%); }
    [data-testid="stSidebar"] .stMarkdown { color: #e0e7ff; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color: #c7d2fe !important; }

    .status-dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }
    .dot-green { background: #10b981; }
    .dot-red { background: #ef4444; }
    .dot-yellow { background: #f59e0b; }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .stButton > button { border-radius: 8px; font-weight: 600; transition: all 0.3s; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0; padding: 8px 20px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def check_data_exists() -> bool:
    """Check if synthetic data files exist."""
    return (
        (DATA_DIR / "generated_resumes.csv").exists()
        and (DATA_DIR / "generated_jds.json").exists()
    )


def check_models_exist() -> bool:
    """Check if all required model files exist."""
    return all((MODEL_DIR / m).exists() for m in REQUIRED_MODEL_FILES)


def get_api_key() -> str:
    """Get API key from session state or config."""
    return st.session_state.get("api_key", "") or ""


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🎯 ML-RAG Resume Screener</h1>
    <p>Machine Learning-Augmented Retrieval-Augmented Generation Pipeline for Intelligent Resume Screening</p>
    <span class="version-badge">v1.0.0 • Production</span>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Pipeline Controls")
    st.markdown("---")

    data_exists = check_data_exists()
    models_exist = check_models_exist()

    # Status indicators
    st.markdown("### System Status")
    data_dot = "dot-green" if data_exists else "dot-red"
    model_dot = "dot-green" if models_exist else "dot-red"
    data_label = "Ready" if data_exists else "Not generated"
    model_label = "Trained" if models_exist else "Not trained"
    st.markdown(
        f'<span class="status-dot {data_dot}"></span> **Data**: {data_label}<br>'
        f'<span class="status-dot {model_dot}"></span> **Models**: {model_label}',
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # Phase 0: Data Generation
    st.markdown("### Phase 0: Data Generation")
    if st.button("🗃️ Generate Synthetic Data", use_container_width=True, key="gen_data"):
        with st.spinner("Generating 1,000 synthetic candidates & 5 JDs..."):
            from src.data_generator import generate_data, save_data
            df, jds = generate_data()
            result = save_data(df, jds)
            st.success(f"✅ Generated {result['n_candidates']} candidates & {result['n_jds']} JDs!")
            st.rerun()

    # Phase 1: Training
    st.markdown("### Phase 1: Model Training")
    if st.button("🧠 Train All Models", use_container_width=True, key="train", disabled=not data_exists):
        with st.spinner("Training: Embeddings → PCA → K-Means → DT → SVM → XGBoost..."):
            from src.train_pipeline import run_training_pipeline
            metrics = run_training_pipeline()
            from src.inference_engine import clear_model_cache
            clear_model_cache()
            st.success("✅ All models trained!")
            st.rerun()
    if not data_exists:
        st.caption("⚠️ Generate data first.")

    # Phase 2: Evaluation
    st.markdown("### Phase 2: Evaluation")
    if st.button("📊 Evaluate Models", use_container_width=True, key="eval", disabled=not models_exist):
        with st.spinner("Evaluating on test split..."):
            from src.evaluator import evaluate
            eval_metrics = evaluate()
            st.session_state["eval_metrics"] = eval_metrics
            st.success("✅ Evaluation complete! See Dashboard tab.")
    if not models_exist:
        st.caption("⚠️ Train models first.")

    st.markdown("---")

    # API Key Config
    st.markdown("### 🔑 LLM Configuration")
    api_key_input = st.text_input(
        "DeepSeek API Key",
        type="password",
        value=st.session_state.get("api_key", ""),
        key="api_key_input",
        help="Enter your DeepSeek API key for LLM-powered justifications.",
    )
    if api_key_input:
        st.session_state["api_key"] = api_key_input
        st.markdown('<span class="status-dot dot-green"></span> LLM mode active', unsafe_allow_html=True)
    else:
        st.markdown('<span class="status-dot dot-yellow"></span> Template mode (no API key)', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; font-size:0.7rem; opacity:0.5;'>"
        "ML-RAG Resume Screener v1.0.0<br>"
        "Streamlit • Scikit-Learn • XGBoost • LangChain</p>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main Content — Tabs
# ---------------------------------------------------------------------------
tab_screen, tab_eval, tab_about = st.tabs(["🔍 Screen Candidates", "📊 Evaluation Dashboard", "ℹ️ About"])

# ===================================================================
# TAB 1: Screen Candidates
# ===================================================================
with tab_screen:
    st.markdown("## 🔍 Screen New Candidates")

    col_jd, col_resumes = st.columns([1, 1])

    with col_jd:
        st.markdown("### 📄 Target Job Description")
        jd_text = st.text_area(
            "Paste the job description here:",
            height=250,
            placeholder=(
                "Example: We are looking for a Senior Python Developer with "
                "experience in machine learning, TensorFlow, and cloud platforms. "
                "Must have 3+ years of experience and a Bachelor's degree or higher..."
            ),
            key="jd_input",
        )

    with col_resumes:
        st.markdown("### 👤 Candidate Resumes")
        input_method = st.radio(
            "Input method:", ["Paste Text", "Upload PDFs"],
            horizontal=True, key="input_method",
        )
        resumes_text = ""
        uploaded_files = None

        if input_method == "Paste Text":
            resumes_text = st.text_area(
                "Paste resumes separated by '---':",
                height=250,
                placeholder=(
                    "John Smith is a professional with a Master degree and 5 years "
                    "of experience. Core competencies include Python, TensorFlow...\n"
                    "---\n"
                    "Jane Doe is a professional with a Bachelor degree and 2 years "
                    "of experience. Core competencies include JavaScript, React..."
                ),
                key="resume_input",
            )
        else:
            uploaded_files = st.file_uploader(
                "Upload PDF resumes:",
                type=["pdf"],
                accept_multiple_files=True,
                key="pdf_upload",
            )

    # Screen button
    st.markdown("---")
    sc1, sc2, sc3 = st.columns([1, 2, 1])
    with sc2:
        screen_button = st.button(
            "🎯 Screen Candidates",
            use_container_width=True,
            type="primary",
            disabled=not models_exist,
            key="screen_btn",
        )

    if not models_exist:
        st.info("👈 Please generate data and train models using the sidebar first.")

    # Process screening
    if screen_button and models_exist:
        resume_list = []

        if input_method == "Paste Text" and resumes_text.strip():
            resume_list = [r.strip() for r in resumes_text.split("---") if r.strip()]
        elif input_method == "Upload PDFs" and uploaded_files:
            try:
                from PyPDF2 import PdfReader
                for pdf_file in uploaded_files:
                    reader = PdfReader(pdf_file)
                    text = "".join(page.extract_text() or "" for page in reader.pages)
                    if text.strip():
                        resume_list.append(text.strip())
            except ImportError:
                st.error("📦 PyPDF2 required for PDF upload. Run: `pip install PyPDF2`")

        if not jd_text.strip():
            st.warning("⚠️ Please enter a Job Description.")
        elif not resume_list:
            st.warning("⚠️ Please provide at least one resume.")
        else:
            with st.spinner(f"🔄 Processing {len(resume_list)} candidate(s)..."):
                from src.inference_engine import evaluate_new_candidates
                from src.rag_generator import generate_justification

                results_df = evaluate_new_candidates(jd_text, resume_list)
                justification = generate_justification(
                    jd_text, results_df,
                    api_key_override=get_api_key() or None,
                )

            # Store in session state
            st.session_state["results_df"] = results_df
            st.session_state["justification"] = justification

    # Display Results (from session state)
    if "results_df" in st.session_state:
        results_df = st.session_state["results_df"]
        justification = st.session_state.get("justification", "")

        st.markdown("---")
        st.markdown("## 📊 Screening Results")

        # RAG Justification
        st.markdown("### 🤖 AI-Generated Justification")
        st.markdown(f'<div class="rag-summary">{justification}</div>', unsafe_allow_html=True)

        # Summary metrics
        st.markdown("### 📈 Overview")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                f'<div class="metric-card"><h3>Candidates</h3>'
                f'<div class="value">{len(results_df)}</div></div>',
                unsafe_allow_html=True,
            )
        with m2:
            avg = results_df["Final_Match_Score"].mean()
            st.markdown(
                f'<div class="metric-card"><h3>Avg Match Score</h3>'
                f'<div class="value">{avg:.1f}%</div></div>',
                unsafe_allow_html=True,
            )
        with m3:
            top = results_df["Final_Match_Score"].max()
            st.markdown(
                f'<div class="metric-card"><h3>Top Score</h3>'
                f'<div class="value">{top:.1f}%</div></div>',
                unsafe_allow_html=True,
            )
        with m4:
            nc = results_df["Cluster_ID"].nunique()
            st.markdown(
                f'<div class="metric-card"><h3>Clusters</h3>'
                f'<div class="value">{nc}</div></div>',
                unsafe_allow_html=True,
            )

        # Leaderboard
        st.markdown("### 🏆 Candidate Leaderboard")
        for _, row in results_df.iterrows():
            with st.container():
                c1, c2, c3, c4, c5, c6 = st.columns([0.5, 2, 1.5, 1, 1, 1])
                with c1:
                    rank = int(row["Rank"])
                    medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"#{rank}"
                    st.markdown(f"### {medal}")
                with c2:
                    st.markdown(f"**{row['Name']}**")
                    st.caption(f"{row['Degree']} • {row['Years_Experience']}y exp • {row['Seniority']}")
                with c3:
                    score = row["Final_Match_Score"]
                    st.markdown("**Match Score**")
                    st.progress(score / 100)
                    st.caption(f"{score}%")
                with c4:
                    st.metric("SVM Score", f"{row['SVM_Score']}%")
                with c5:
                    st.metric("Cosine Sim", f"{row['Cosine_Similarity']}%")
                with c6:
                    st.metric("Cluster", f"#{row['Cluster_ID']}")
                st.markdown("---")

        # Export + Full Table
        col_export, col_spacer = st.columns([1, 3])
        with col_export:
            csv_data = results_df.drop(columns=["Resume_Text"], errors="ignore").to_csv(index=False)
            st.download_button(
                label="📥 Export Results (CSV)",
                data=csv_data,
                file_name="screening_results.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with st.expander("📋 View Full Data Table"):
            display_cols = [
                "Rank", "Name", "Final_Match_Score", "SVM_Score",
                "Cosine_Similarity", "Cluster_ID", "Seniority",
                "Degree", "Years_Experience",
            ]
            st.dataframe(results_df[display_cols], use_container_width=True, hide_index=True)


# ===================================================================
# TAB 2: Evaluation Dashboard
# ===================================================================
with tab_eval:
    st.markdown("## 📊 Model Evaluation Dashboard")

    if "eval_metrics" not in st.session_state:
        st.info("👈 Run **Evaluate Models** from the sidebar to see metrics here.")
    else:
        metrics = st.session_state["eval_metrics"]

        # Top-level metrics
        st.markdown("### Performance Summary")
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            st.metric("Silhouette Score", f"{metrics['silhouette_score']:.4f}")
        with e2:
            st.metric("SVM Accuracy", f"{metrics['svm_accuracy']:.2%}")
        with e3:
            st.metric("XGBoost Accuracy", f"{metrics['xgb_accuracy']:.2%}")
        with e4:
            st.metric("XGBoost F1", f"{metrics['xgb_f1']:.4f}")

        st.markdown("---")

        # Accuracy Comparison Bar Chart
        st.markdown("### 📊 Model Accuracy Comparison")
        chart_data = pd.DataFrame({
            "Model": ["SVM", "XGBoost"],
            "Accuracy": [metrics["svm_accuracy"], metrics["xgb_accuracy"]],
        })
        st.bar_chart(chart_data.set_index("Model"), height=300)

        # Detailed metrics side by side
        st.markdown("### Detailed Metrics")
        svm_col, xgb_col = st.columns(2)

        with svm_col:
            st.markdown("#### SVM Classifier")
            svm_detail = pd.DataFrame({
                "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
                "Value": [
                    f"{metrics['svm_accuracy']:.4f}",
                    f"{metrics['svm_precision']:.4f}",
                    f"{metrics['svm_recall']:.4f}",
                    f"{metrics['svm_f1']:.4f}",
                ],
            })
            st.dataframe(svm_detail, use_container_width=True, hide_index=True)

            # Confusion Matrix
            if "svm_confusion_matrix" in metrics:
                st.markdown("**Confusion Matrix**")
                cm = np.array(metrics["svm_confusion_matrix"])
                cm_df = pd.DataFrame(
                    cm,
                    index=["Actual: Not Suitable", "Actual: Suitable"],
                    columns=["Pred: Not Suitable", "Pred: Suitable"],
                )
                st.dataframe(cm_df, use_container_width=True)

        with xgb_col:
            st.markdown("#### XGBoost Ensemble")
            xgb_detail = pd.DataFrame({
                "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
                "Value": [
                    f"{metrics['xgb_accuracy']:.4f}",
                    f"{metrics['xgb_precision']:.4f}",
                    f"{metrics['xgb_recall']:.4f}",
                    f"{metrics['xgb_f1']:.4f}",
                ],
            })
            st.dataframe(xgb_detail, use_container_width=True, hide_index=True)

            if "xgb_confusion_matrix" in metrics:
                st.markdown("**Confusion Matrix**")
                cm = np.array(metrics["xgb_confusion_matrix"])
                cm_df = pd.DataFrame(
                    cm,
                    index=["Actual: Not Suitable", "Actual: Suitable"],
                    columns=["Pred: Not Suitable", "Pred: Suitable"],
                )
                st.dataframe(cm_df, use_container_width=True)

        # Classification Report
        if "xgb_classification_report" in metrics:
            st.markdown("### 📋 XGBoost Classification Report")
            st.code(metrics["xgb_classification_report"], language="text")


# ===================================================================
# TAB 3: About
# ===================================================================
with tab_about:
    st.markdown("## ℹ️ About This Project")
    st.markdown("""
    ### ML-RAG Resume Screener

    An end-to-end **Machine Learning-Augmented RAG Pipeline** for intelligent resume screening.

    ---

    #### 🏗️ Pipeline Architecture

    | Phase | Component | Purpose |
    |-------|-----------|---------|
    | **0** | Data Generator | Synthetic candidates + job descriptions |
    | **1** | Training Pipeline | Embeddings → PCA → K-Means → DT → SVM → XGBoost |
    | **2** | Evaluator | Test-split metrics: silhouette, accuracy, F1 |
    | **3** | Inference Engine | Score new candidates against any JD |
    | **4** | RAG Generator | LLM/template justification for top candidates |
    | **5** | Streamlit UI | Interactive web interface (this app) |

    ---

    #### 🔧 Tech Stack

    - **ML**: Scikit-Learn, XGBoost, Sentence-Transformers (MiniLM)
    - **RAG**: LangChain + DeepSeek API (with template fallback)
    - **UI**: Streamlit
    - **Language**: Python 3.10+

    ---

    #### 📁 Project Structure

    ```
    ml-rag-screener/
    ├── app.py                  # Streamlit application
    ├── pyproject.toml          # Project metadata & dependencies
    ├── .env.example            # Environment variable template
    ├── .gitignore
    ├── README.md
    ├── src/
    │   ├── __init__.py         # Clean re-exports
    │   ├── config.py           # Centralized configuration
    │   ├── logger.py           # Logging setup
    │   ├── exceptions.py       # Custom exception classes
    │   ├── data_generator.py   # Phase 0: Synthetic data
    │   ├── train_pipeline.py   # Phase 1: Model training
    │   ├── evaluator.py        # Phase 2: Evaluation
    │   ├── inference_engine.py # Phase 3: Inference
    │   └── rag_generator.py    # Phase 4: RAG justification
    ├── models/                 # Trained model artefacts
    ├── data/                   # Generated datasets
    ├── logs/                   # Pipeline logs
    └── tests/                  # Test suite
    ```
    """)

    # System info
    st.markdown("---")
    st.markdown("### 🖥️ System Info")
    info1, info2, info3 = st.columns(3)
    with info1:
        st.metric("Data Directory", "✅ Ready" if check_data_exists() else "❌ Missing")
    with info2:
        st.metric("Models Directory", "✅ Trained" if check_models_exist() else "❌ Not Trained")
    with info3:
        st.metric("LLM Mode", "Active" if get_api_key() else "Template")
