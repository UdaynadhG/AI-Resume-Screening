"""
Custom Exceptions
==================
Domain-specific exception classes for the ML-RAG pipeline.
Each exception carries a descriptive message that can be surfaced
directly in the Streamlit UI or logged for debugging.
"""


class PipelineError(Exception):
    """Base exception for all ML-RAG pipeline errors."""


class DataNotFoundError(PipelineError):
    """Raised when required data files are missing.

    Typically indicates that Phase 0 (data generation) has not been run yet.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        super().__init__(
            f"Required data file not found: {path}. "
            "Please run data generation (Phase 0) first."
        )


class ModelNotTrainedError(PipelineError):
    """Raised when required model artifacts are missing.

    Typically indicates that Phase 1 (model training) has not been run yet.
    """

    def __init__(self, missing_models: list[str] | None = None) -> None:
        self.missing_models = missing_models or []
        detail = ", ".join(self.missing_models) if self.missing_models else "one or more models"
        super().__init__(
            f"Required model artifacts not found: {detail}. "
            "Please run model training (Phase 1) first."
        )


class InferenceError(PipelineError):
    """Raised when inference fails on one or more candidates."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"Inference error: {detail}")


class FeatureExtractionError(PipelineError):
    """Raised when feature extraction from resume text fails."""

    def __init__(self, field: str, detail: str) -> None:
        self.field = field
        super().__init__(f"Failed to extract '{field}' from resume: {detail}")


class RAGGenerationError(PipelineError):
    """Raised when RAG justification generation fails."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"RAG generation error: {detail}")
