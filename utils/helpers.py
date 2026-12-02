"""Helper utilities for text statistics, formatting, and sample article loading."""

from __future__ import annotations

import os
import re
from typing import Dict, List


def count_words(text: str) -> int:
    """Return whitespace-delimited word count."""
    if not text or not text.strip():
        return 0
    return len(text.strip().split())


def count_chars(text: str) -> int:
    """Return character count of trimmed text."""
    return len(text.strip()) if text else 0


def format_headline_case(headline: str, style_key: str = "professional") -> str:
    """Apply clean headline formatting without corrupting acronyms or proper nouns."""
    text = re.sub(r"\s+", " ", headline).strip()
    # Remove trailing sentence periods typical of summarization outputs
    text = text.rstrip(" .")
    if not text:
        return text

    # Ensure first character is capitalized
    text = text[0].upper() + text[1:]

    if style_key in {"professional", "seo"}:
        minor_words = {
            "a", "an", "and", "as", "at", "but", "by", "for", "in",
            "nor", "of", "on", "or", "per", "the", "to", "vs", "via",
        }
        tokens = text.split(" ")
        formatted: List[str] = []
        for idx, tok in enumerate(tokens):
            # Preserve all-caps acronyms (AI, NASA, GDP, US) or mixed-case tokens (iPhone)
            alpha_only = re.sub(r"[^A-Za-z]", "", tok)
            if alpha_only.isupper() and len(alpha_only) >= 2:
                formatted.append(tok)
            elif idx != 0 and idx != len(tokens) - 1 and tok.lower() in minor_words:
                formatted.append(tok.lower())
            elif tok and tok[0].islower():
                formatted.append(tok[0].upper() + tok[1:])
            else:
                formatted.append(tok)
        return " ".join(formatted)

    return text


def load_sample_articles(file_path: str) -> Dict[str, str]:
    """Parse sample_articles.txt into a {title: article_body} dictionary."""
    if not os.path.exists(file_path):
        return {}

    with open(file_path, "r", encoding="utf-8") as f:
        raw = f.read()

    articles: Dict[str, str] = {}
    blocks = raw.split("=== ARTICLE:")
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        header = lines[0].replace("===", "").strip()
        body = "\n".join(lines[1:]).strip()
        if header and body:
            articles[header] = body

    return articles

