"""Session-based generation history management for HEADLINE AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List


@dataclass
class HistoryEntry:
    """Represents a single headline generation session entry."""

    entry_id: int
    timestamp: str
    article_preview: str
    full_article: str
    article_word_count: int
    model_name: str
    headlines: List[Dict[str, Any]] = field(default_factory=list)


def init_history_state(session_state: Any) -> None:
    """Initialize history structures in Streamlit session_state if absent."""
    if "generation_history" not in session_state:
        session_state.generation_history = []
    if "history_counter" not in session_state:
        session_state.history_counter = 0


def add_history_entry(
    session_state: Any,
    article_text: str,
    article_word_count: int,
    model_name: str,
    headlines: List[Dict[str, Any]],
) -> HistoryEntry:
    """Record a new headline generation run in session history (newest first)."""
    init_history_state(session_state)
    session_state.history_counter += 1
    preview = article_text[:180].strip() + ("..." if len(article_text) > 180 else "")

    entry = HistoryEntry(
        entry_id=session_state.history_counter,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        article_preview=preview,
        full_article=article_text,
        article_word_count=article_word_count,
        model_name=model_name,
        headlines=headlines,
    )
    session_state.generation_history.insert(0, entry)
    return entry


def get_history_entries(session_state: Any) -> List[HistoryEntry]:
    """Return all recorded history entries."""
    init_history_state(session_state)
    return session_state.generation_history


def clear_history(session_state: Any) -> None:
    """Remove all entries from session-based history."""
    session_state.generation_history = []
    session_state.history_counter = 0

