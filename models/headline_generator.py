"""Transformer-based Headline Generation Engine (BART & T5).

Implements real pretrained sequence-to-sequence inference using Hugging Face
Transformers and PyTorch—no hardcoded or synthetic outputs.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import (
    HEADLINE_STYLES,
    MAX_HEADLINE_WORDS,
    MAX_INPUT_TOKENS,
    PRIMARY_MODEL_ID,
    StyleConfig,
    T5_MAX_INPUT_TOKENS,
)
from preprocessing.text_cleaner import (
    PreprocessedArticle,
    build_keyword_focused_text,
    tokenize_sentences,
)
from utils.helpers import count_words, format_headline_case


class ModelLoadError(RuntimeError):
    """Raised when a pretrained Hugging Face model cannot be loaded."""


@dataclass
class LoadedModelBundle:
    """Container holding a loaded seq2seq tokenizer, model, and runtime metadata."""

    model_id: str
    tokenizer: Any
    model: Any
    device: str
    max_input_tokens: int
    is_t5: bool
    load_time_sec: float


@dataclass
class GeneratedHeadline:
    """Represents a single generated headline and its decoding metadata."""

    style_key: str
    style_name: str
    badge: str
    description: str
    headline: str
    word_count: int
    char_count: int
    generation_params: Dict[str, Any]
    model_id: str
    inference_time_sec: float


@dataclass
class GenerationResult:
    """Complete result object returned by the headline generation pipeline."""

    model_id: str
    device: str
    headlines: List[GeneratedHeadline] = field(default_factory=list)
    total_inference_sec: float = 0.0
    input_token_count: int = 0
    was_chunked: bool = False
    chunk_count: int = 1
    comparative_headline: Optional[GeneratedHeadline] = None


def load_seq2seq_model(model_id: str = PRIMARY_MODEL_ID) -> LoadedModelBundle:
    """Load a pretrained encoder-decoder Transformer model and tokenizer.

    Raises ModelLoadError with an actionable message if downloading or loading fails
    (e.g., offline environment without cached weights).
    """
    start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    is_t5 = "t5" in model_id.lower()
    max_tokens = T5_MAX_INPUT_TOKENS if is_t5 else MAX_INPUT_TOKENS

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        # Clear preset length bounds so style-specific min_new_tokens/max_new_tokens control cleanly
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None
            model.generation_config.min_length = None
        model.to(device)
        model.eval()
    except OSError as exc:
        raise ModelLoadError(
            f"Unable to load pretrained model '{model_id}'. If this is the first run, "
            "an active internet connection is required to download weights from Hugging Face Hub. "
            f"Original error: {exc}"
        ) from exc
    except Exception as exc:
        raise ModelLoadError(
            f"Unexpected error while initializing model '{model_id}': {exc}"
        ) from exc

    elapsed = round(time.perf_counter() - start, 2)
    return LoadedModelBundle(
        model_id=model_id,
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_input_tokens=max_tokens,
        is_t5=is_t5,
        load_time_sec=elapsed,
    )


def _format_model_input(text: str, bundle: LoadedModelBundle) -> str:
    """Prepend task prefix for T5 models while passing raw natural text to BART."""
    if bundle.is_t5:
        return f"summarize: {text}"
    return text


def _chunk_sentences_by_tokens(
    sentences: List[str],
    bundle: LoadedModelBundle,
    safety_margin: int = 24,
) -> List[str]:
    """Group sentences into token-bounded chunks for long-article handling."""
    budget = max(128, bundle.max_input_tokens - safety_margin)
    chunks: List[str] = []
    current_sents: List[str] = []

    for sent in sentences:
        candidate = " ".join(current_sents + [sent])
        token_len = len(
            bundle.tokenizer.encode(
                _format_model_input(candidate, bundle),
                add_special_tokens=True,
                truncation=False,
            )
        )
        if token_len <= budget:
            current_sents.append(sent)
        else:
            if current_sents:
                chunks.append(" ".join(current_sents))
                # Overlap last sentence for cross-chunk context continuity
                current_sents = [current_sents[-1], sent]
                overlap_len = len(
                    bundle.tokenizer.encode(
                        _format_model_input(" ".join(current_sents), bundle),
                        add_special_tokens=True,
                        truncation=False,
                    )
                )
                if overlap_len > budget:
                    current_sents = [sent]
            else:
                # Single very long sentence: let tokenizer truncate cleanly
                chunks.append(sent)
                current_sents = []

    if current_sents:
        chunks.append(" ".join(current_sents))

    return chunks if chunks else [" ".join(sentences)]


def _condense_long_article(
    article: PreprocessedArticle,
    bundle: LoadedModelBundle,
) -> tuple[str, int, bool, int]:
    """Condense articles exceeding the model's context window via hierarchical chunking."""
    formatted_full = _format_model_input(article.cleaned_text, bundle)
    full_tokens = len(
        bundle.tokenizer.encode(formatted_full, add_special_tokens=True, truncation=False)
    )

    if full_tokens <= bundle.max_input_tokens - 16:
        return article.cleaned_text, full_tokens, False, 1

    chunks = _chunk_sentences_by_tokens(article.sentences, bundle)
    if len(chunks) <= 1:
        return article.cleaned_text, full_tokens, False, 1

    chunk_summaries: List[str] = []
    with torch.no_grad():
        for chunk_text in chunks:
            inputs = bundle.tokenizer(
                _format_model_input(chunk_text, bundle),
                return_tensors="pt",
                max_length=bundle.max_input_tokens,
                truncation=True,
            ).to(bundle.device)

            output_ids = bundle.model.generate(
                **inputs,
                min_new_tokens=20,
                max_new_tokens=65,
                num_beams=2,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
            summary = bundle.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
            if summary:
                chunk_summaries.append(summary)

    condensed = " ".join(chunk_summaries).strip() or article.cleaned_text
    return condensed, full_tokens, True, len(chunks)


def _postprocess_to_headline(raw_output: str, style_key: str) -> str:
    """Convert raw seq2seq output into a crisp, complete single-line news headline."""
    cleaned = re.sub(r"\s+", " ", raw_output).strip()
    if not cleaned:
        return ""

    # Summarization models often emit 2+ sentences; extract clean complete sentence(s)
    sentences = tokenize_sentences(cleaned)
    if sentences:
        primary = sentences[0]
        if count_words(primary) < 4 and len(sentences) > 1:
            primary = f"{primary} {sentences[1]}"
        elif (
            style_key == "informative"
            and len(sentences) > 1
            and count_words(primary) + count_words(sentences[1]) <= MAX_HEADLINE_WORDS
        ):
            # Combine lead + key detail sentence for context-rich Informative style
            primary = f"{primary.rstrip('.')} — {sentences[1]}"
        cleaned = primary

    # Remove dangling trailing words if generation hit token limit without punctuation
    dangling_endings = {
        "a", "an", "the", "and", "or", "but", "of", "in", "on", "at", "to", "for",
        "with", "by", "from", "as", "new", "is", "are", "was", "were", "that",
        "unveiled", "announced", "confirmed", "reported", "launched", "said",
    }
    words = cleaned.split()
    while len(words) > 5 and words[-1].lower().rstrip(".,;:") in dangling_endings:
        words.pop()
    cleaned = " ".join(words)

    # Trim overly long clauses cleanly at natural clause boundaries
    words = cleaned.split()
    if len(words) > MAX_HEADLINE_WORDS:
        truncated = " ".join(words[:MAX_HEADLINE_WORDS])
        for sep in [" — ", ";", " - ", ",", " while ", " that ", " which "]:
            idx = truncated.lower().rfind(sep)
            if idx > len(truncated) * 0.45:
                truncated = truncated[:idx]
                break
        words = truncated.split()
        while len(words) > 5 and words[-1].lower().rstrip(".,;:") in dangling_endings:
            words.pop()
        cleaned = " ".join(words)

    return format_headline_case(cleaned, style_key=style_key)


def _normalize_for_dedup(text: str) -> str:
    """Normalize text for duplicate headline detection."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _run_generation_call(
    input_text: str,
    bundle: LoadedModelBundle,
    gen_params: Dict[str, Any],
    num_return_sequences: int = 1,
) -> List[str]:
    """Execute PyTorch inference with the Hugging Face seq2seq model."""
    formatted = _format_model_input(input_text, bundle)
    inputs = bundle.tokenizer(
        formatted,
        return_tensors="pt",
        max_length=bundle.max_input_tokens,
        truncation=True,
    ).to(bundle.device)

    call_kwargs = dict(gen_params)
    if num_return_sequences > 1:
        call_kwargs["num_return_sequences"] = num_return_sequences
        if not call_kwargs.get("do_sample", False):
            call_kwargs["num_beams"] = max(call_kwargs.get("num_beams", 4), num_return_sequences)

    # Remove decoding flags incompatible with the selected search/sampling mode
    if not call_kwargs.get("do_sample", False):
        call_kwargs.pop("temperature", None)
        call_kwargs.pop("top_p", None)
        call_kwargs.pop("top_k", None)
    elif call_kwargs.get("num_beams", 1) <= 1:
        call_kwargs.pop("length_penalty", None)
        call_kwargs.pop("early_stopping", None)

    with torch.no_grad():
        output_ids = bundle.model.generate(**inputs, **call_kwargs)

    return [
        bundle.tokenizer.decode(seq, skip_special_tokens=True).strip()
        for seq in output_ids
    ]


def generate_single_style_headline(
    article: PreprocessedArticle,
    base_text: str,
    bundle: LoadedModelBundle,
    style: StyleConfig,
    seen_normalized: Set[str],
    force_variation: bool = False,
) -> GeneratedHeadline:
    """Generate one headline for a specific style while avoiding duplicates."""
    t0 = time.perf_counter()

    source_text = base_text
    if style.use_keyword_lead:
        kw_text = build_keyword_focused_text(article.sentences, article.top_keywords)
        # Use keyword-focused lead only when not already chunked down
        if len(base_text) >= len(kw_text) * 0.8:
            source_text = kw_text

    params = dict(style.generation_params)

    # On user-triggered "Regenerate", enable controlled sampling on deterministic styles
    # or return multiple beams so the user observes genuine model variations.
    if force_variation and not params.get("do_sample", False):
        params["do_sample"] = True
        params["top_p"] = 0.92
        params["top_k"] = 50
        params["temperature"] = 0.8

    # Request multiple candidates so we can avoid duplicates and match style length goals
    num_candidates = 6 if style.key == "concise" else 4
    candidates = _run_generation_call(
        source_text, bundle, params, num_return_sequences=num_candidates
    )

    processed_candidates = []
    for raw_cand in candidates:
        formatted = _postprocess_to_headline(raw_cand, style.key)
        norm = _normalize_for_dedup(formatted)
        if formatted and norm not in seen_normalized and count_words(formatted) >= 5:
            processed_candidates.append((formatted, norm))

    chosen_headline = ""
    if processed_candidates:
        if style.key == "concise":
            # Prefer the shortest complete grammatical candidate (ideally 6-14 words)
            processed_candidates.sort(key=lambda pair: count_words(pair[0]))
        elif style.key == "informative":
            # Prefer the richest detailed candidate
            processed_candidates.sort(key=lambda pair: -count_words(pair[0]))
        elif style.key == "seo" and article.top_keywords:
            # Prefer the candidate containing the highest number of salient article keywords
            kw_set = set(article.top_keywords)
            processed_candidates.sort(
                key=lambda pair: -len(set(pair[0].lower().split()) & kw_set)
            )
        chosen_headline, chosen_norm = processed_candidates[0]
        seen_normalized.add(chosen_norm)

    # Fallback retry with stochastic nucleus sampling if all beam candidates collided
    if not chosen_headline:
        diverse_params = dict(params)
        diverse_params.update(
            {
                "do_sample": True,
                "num_beams": 1,
                "top_p": 0.93,
                "top_k": 60,
                "temperature": 0.95,
            }
        )
        retry_candidates = _run_generation_call(
            source_text, bundle, diverse_params, num_return_sequences=3
        )
        for raw_cand in retry_candidates:
            formatted = _postprocess_to_headline(raw_cand, style.key)
            norm = _normalize_for_dedup(formatted)
            if formatted and norm not in seen_normalized:
                chosen_headline = formatted
                seen_normalized.add(norm)
                params = diverse_params
                break

    if not chosen_headline and candidates:
        chosen_headline = _postprocess_to_headline(candidates[0], style.key)

    elapsed = round(time.perf_counter() - t0, 2)
    return GeneratedHeadline(
        style_key=style.key,
        style_name=style.name,
        badge=style.badge,
        description=style.description,
        headline=chosen_headline,
        word_count=count_words(chosen_headline),
        char_count=len(chosen_headline),
        generation_params=params,
        model_id=bundle.model_id,
        inference_time_sec=elapsed,
    )


def generate_headlines(
    article: PreprocessedArticle,
    bundle: LoadedModelBundle,
    comparative_bundle: Optional[LoadedModelBundle] = None,
    force_variation: bool = False,
) -> GenerationResult:
    """Run the end-to-end headline generation pipeline across all five styles."""
    total_start = time.perf_counter()

    # Step 1: Handle long articles via hierarchical sentence-aware chunking
    base_text, token_count, was_chunked, chunk_count = _condense_long_article(article, bundle)

    # Step 2: Generate five distinct styled headlines using BART (or selected primary model)
    seen: Set[str] = set()
    generated_list: List[GeneratedHeadline] = []
    for style in HEADLINE_STYLES:
        item = generate_single_style_headline(
            article=article,
            base_text=base_text,
            bundle=bundle,
            style=style,
            seen_normalized=seen,
            force_variation=force_variation,
        )
        generated_list.append(item)

    # Step 3: Optional comparative headline using T5-small
    comp_headline: Optional[GeneratedHeadline] = None
    if comparative_bundle is not None:
        comp_base, _, _, _ = _condense_long_article(article, comparative_bundle)
        comp_headline = generate_single_style_headline(
            article=article,
            base_text=comp_base,
            bundle=comparative_bundle,
            style=HEADLINE_STYLES[0],
            seen_normalized=set(),
            force_variation=False,
        )

    total_elapsed = round(time.perf_counter() - total_start, 2)
    return GenerationResult(
        model_id=bundle.model_id,
        device=bundle.device,
        headlines=generated_list,
        total_inference_sec=total_elapsed,
        input_token_count=token_count,
        was_chunked=was_chunked,
        chunk_count=chunk_count,
        comparative_headline=comp_headline,
    )

