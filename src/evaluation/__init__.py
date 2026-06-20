"""Evaluation: metrics computation and session serialization."""

from src.evaluation.metrics import EvaluationPipeline
from src.evaluation.session_serializer import SessionSerializer, SessionValidationError

__all__ = ["EvaluationPipeline", "SessionSerializer", "SessionValidationError"]
