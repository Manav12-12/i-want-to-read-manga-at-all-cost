from __future__ import annotations

from manga_agent.models import (
    AgentTrace,
    BoundingBox,
    DetectedBubble,
    GlossaryEntry,
    LayoutFitResult,
    OcrCandidate,
    PageTranslationResult,
    ToolCallRecord,
    TranslatedBubble,
)
from manga_agent.storage import Storage, compute_page_hash

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AgentTrace",
    "BoundingBox",
    "DetectedBubble",
    "GlossaryEntry",
    "LayoutFitResult",
    "OcrCandidate",
    "PageTranslationResult",
    "Storage",
    "ToolCallRecord",
    "TranslatedBubble",
    "compute_page_hash",
]
