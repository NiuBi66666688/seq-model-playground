"""Models: a linear baseline and a from-scratch 1-D CNN."""
from .cnn import Conv1dClassifier
from .linear import LinearScorer

__all__ = ["Conv1dClassifier", "LinearScorer"]
