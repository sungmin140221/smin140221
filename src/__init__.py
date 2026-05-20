"""Cursor AI Agent Package"""

__version__ = "1.0.0"
__author__ = "Cursor AI Team"

from .agent import CursorAIAgent
from .model.architecture import TransformerModel
from .search import WebSearch

__all__ = [
    "CursorAIAgent",
    "TransformerModel",
    "WebSearch",
]
