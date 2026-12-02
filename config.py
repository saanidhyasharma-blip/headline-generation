"""Central configuration for HEADLINE AI."""

from dataclasses import dataclass, field
from typing import Dict, Any


APP_NAME = "HEADLINE AI"
APP_TAGLINE = "Turn Stories Into Headlines."
COURSE_TITLE = "Machine Learning Lab Practicals (MLLP)"
PROJECT_TITLE = "AI-Powered News Headline Generator Using Natural Language Processing"

# Pretrained Transformer Model IDs (Hugging Face Hub)
PRIMARY_MODEL_ID = "facebook/bart-large-cnn"
COMPARATIVE_MODEL_ID = "t5-small"

# Input & Preprocessing Constraints
MIN_ARTICLE_WORDS = 20
MIN_ARTICLE_CHARS = 100
MAX_INPUT_TOKENS = 1024  # BART encoder maximum positional length
T5_MAX_INPUT_TOKENS = 512
CHUNK_WORD_LIMIT = 450   # Safe word window per chunk for long articles
CHUNK_OVERLAP_SENTENCES = 1

# Post-processing Bounds
MAX_HEADLINE_WORDS = 26


@dataclass(frozen=True)
class StyleConfig:
    """Configuration for a specific headline generation style."""

    key: str
    name: str
    badge: str
    description: str
    generation_params: Dict[str, Any] = field(default_factory=dict)
    use_keyword_lead: bool = False


HEADLINE_STYLES: list[StyleConfig] = [
    StyleConfig(
        key="professional",
        name="Professional News Headline",
        badge="Editorial",
        description="Balanced, authoritative broadsheet-style headline using deterministic beam search.",
        generation_params={
            "min_new_tokens": 10,
            "max_new_tokens": 60,
            "num_beams": 6,
            "length_penalty": 0.9,
            "repetition_penalty": 1.2,
            "no_repeat_ngram_size": 3,
            "do_sample": False,
            "early_stopping": True,
        },
    ),
    StyleConfig(
        key="concise",
        name="Short and Concise Headline",
        badge="Brief",
        description="Compact mobile/breaking-news headline selecting the crispest complete low-penalty generation.",
        generation_params={
            "min_new_tokens": 6,
            "max_new_tokens": 48,
            "num_beams": 1,
            "repetition_penalty": 1.25,
            "no_repeat_ngram_size": 3,
            "do_sample": True,
            "top_p": 0.88,
            "top_k": 40,
            "temperature": 0.65,
        },
    ),
    StyleConfig(
        key="engaging",
        name="Engaging Headline",
        badge="Reader-First",
        description="Expressive, curiosity-sparking variation produced with nucleus sampling (top-p).",
        generation_params={
            "min_new_tokens": 10,
            "max_new_tokens": 60,
            "num_beams": 1,
            "repetition_penalty": 1.25,
            "no_repeat_ngram_size": 3,
            "do_sample": True,
            "top_p": 0.92,
            "top_k": 50,
            "temperature": 0.85,
        },
    ),
    StyleConfig(
        key="informative",
        name="Informative Headline",
        badge="Context-Rich",
        description="Detail-oriented summary headline prioritizing key facts via higher length penalty.",
        generation_params={
            "min_new_tokens": 18,
            "max_new_tokens": 72,
            "num_beams": 5,
            "length_penalty": 1.8,
            "repetition_penalty": 1.15,
            "no_repeat_ngram_size": 3,
            "do_sample": False,
            "early_stopping": True,
        },
    ),
    StyleConfig(
        key="seo",
        name="SEO-Friendly Headline",
        badge="Search-Optimized",
        description="Keyword-focused headline emphasizing salient article entities and core topic terms.",
        generation_params={
            "min_new_tokens": 10,
            "max_new_tokens": 60,
            "num_beams": 1,
            "repetition_penalty": 1.25,
            "no_repeat_ngram_size": 3,
            "do_sample": True,
            "top_p": 0.90,
            "top_k": 40,
            "temperature": 0.72,
        },
        use_keyword_lead=True,
    ),
]

