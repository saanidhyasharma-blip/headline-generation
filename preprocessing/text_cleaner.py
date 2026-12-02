"""NLP Text Preprocessing Pipeline for News Articles.

Note on Transformer Preprocessing:
    Unlike classical Bag-of-Words or TF-IDF pipelines, pretrained encoder-decoder
    transformers (BART, T5) rely on intact natural sentence structure, function
    words, and punctuation to construct contextual attention representations.
    Therefore, this module intentionally avoids stopword removal and aggressive
    stemming/lemmatization before model inference.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Tuple

import nltk

from config import MIN_ARTICLE_CHARS, MIN_ARTICLE_WORDS


def ensure_nltk_resources() -> None:
    """Ensure NLTK sentence tokenizer data is available locally."""
    for resource_path, package_name in [
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("tokenizers/punkt", "punkt"),
    ]:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                # Offline fallback handled in tokenize_sentences()
                pass


@dataclass
class PreprocessedArticle:
    """Structured output of the NLP preprocessing pipeline."""

    raw_text: str
    cleaned_text: str
    sentences: List[str]
    word_count: int
    char_count: int
    sentence_count: int
    avg_sentence_length: float
    top_keywords: List[str]
    was_truncated_notice: bool = False


def normalize_unicode_and_punctuation(text: str) -> str:
    """Normalize unicode quotes/dashes and fix spacing around punctuation."""
    text = unicodedata.normalize("NFKC", text)

    # Standardize curly quotes and typographic dashes into clean ASCII equivalents
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": " - ",
        "\u2026": "...",
        "\xa0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Remove control characters except newlines and tabs
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Remove URLs and email addresses that add noise to news headlines
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"\S+@\S+\.\S+", "", text)

    # Collapse repeated punctuation (e.g., "!!!" -> "!") while preserving "..."
    text = re.sub(r"([!?]){2,}", r"\1", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])([^\s\d\"')\]])", r"\1 \2", text)

    return text


def clean_whitespace(text: str) -> str:
    """Collapse redundant spaces and blank lines while keeping sentence boundaries."""
    # Replace line breaks inside paragraphs with single spaces
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    joined = " ".join(lines)
    return re.sub(r"\s+", " ", joined).strip()


def tokenize_sentences(text: str) -> List[str]:
    """Split cleaned text into sentences using NLTK with regex fallback."""
    if not text:
        return []
    ensure_nltk_resources()
    try:
        sentences = nltk.sent_tokenize(text)
    except LookupError:
        sentences = re.split(r"(?<=[.!?])\s+", text)

    return [s.strip() for s in sentences if s.strip()]


def extract_salient_keywords(text: str, top_n: int = 6) -> List[str]:
    """Extract frequent meaningful terms for SEO analysis and keyword-focused lead selection.

    Note: This is used only for keyword display and SEO sentence ranking—NOT to strip
    stopwords from the article text sent to BART.
    """
    basic_stopwords = {
        "the", "a", "an", "and", "or", "but", "if", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "as", "is", "was", "are", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "this", "that", "these", "those", "it",
        "its", "they", "their", "them", "he", "she", "his", "her", "we", "our",
        "you", "your", "said", "says", "also", "more", "than", "into", "over",
        "after", "before", "about", "between", "through", "during", "which", "who",
        "whom", "whose", "where", "when", "why", "how", "all", "new", "year", "years",
        "while", "using", "across", "nearly", "other", "several", "first", "second",
        "third", "including", "under", "most", "much", "many", "such", "well", "still",
    }
    words = re.findall(r"\b[a-zA-Z][a-zA-Z\-]{2,}\b", text.lower())
    freq: dict[str, int] = {}
    for w in words:
        if w not in basic_stopwords:
            freq[w] = freq.get(w, 0) + 1

    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return [word for word, _ in ranked[:top_n]]


def build_keyword_focused_text(sentences: List[str], keywords: List[str], max_sentences: int = 8) -> str:
    """Reorder or select high-salience sentences while preserving natural sentence grammar.

    Always keeps the lead sentence first (journalistic inverted pyramid), then adds
    sentences rich in top article keywords for SEO-oriented headline generation.
    """
    if len(sentences) <= 3:
        return " ".join(sentences)

    kw_set = set(keywords)
    lead = sentences[0]
    scored = []
    for idx, sent in enumerate(sentences[1:], start=1):
        tokens = set(re.findall(r"\b[a-zA-Z][a-zA-Z\-]{2,}\b", sent.lower()))
        overlap = len(tokens & kw_set)
        scored.append((overlap, -idx, idx, sent))

    scored.sort(reverse=True)
    selected_indices = {0}
    for _, _, idx, _ in scored[: max_sentences - 1]:
        selected_indices.add(idx)

    ordered = [sentences[i] for i in sorted(selected_indices)]
    return " ".join(ordered) if ordered else lead


def validate_article_input(text: str) -> Tuple[bool, str]:
    """Validate that the user provided a sufficiently long news article."""
    if not text or not text.strip():
        return False, "Please paste a news article or upload a .txt file before generating headlines."

    cleaned = clean_whitespace(normalize_unicode_and_punctuation(text))
    words = cleaned.split()
    if len(cleaned) < MIN_ARTICLE_CHARS or len(words) < MIN_ARTICLE_WORDS:
        return (
            False,
            f"Input is too short ({len(words)} words, {len(cleaned)} characters). "
            f"Please enter at least {MIN_ARTICLE_WORDS} words and {MIN_ARTICLE_CHARS} characters "
            "so the NLP model has enough context.",
        )
    return True, ""


def preprocess_article(raw_text: str) -> PreprocessedArticle:
    """Run the complete transformer-safe preprocessing pipeline on an article."""
    normalized = normalize_unicode_and_punctuation(raw_text)
    cleaned = clean_whitespace(normalized)
    sentences = tokenize_sentences(cleaned)

    words = cleaned.split()
    word_count = len(words)
    char_count = len(cleaned)
    sentence_count = len(sentences)
    avg_sentence_len = round(word_count / sentence_count, 1) if sentence_count else 0.0
    keywords = extract_salient_keywords(cleaned, top_n=6)

    return PreprocessedArticle(
        raw_text=raw_text,
        cleaned_text=cleaned,
        sentences=sentences,
        word_count=word_count,
        char_count=char_count,
        sentence_count=sentence_count,
        avg_sentence_length=avg_sentence_len,
        top_keywords=keywords,
    )

