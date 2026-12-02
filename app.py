"""HEADLINE AI — Streamlit Application.

AI-Powered News Headline Generator Using Natural Language Processing.
Developed for Machine Learning Lab Practicals (MLLP).
"""

from __future__ import annotations

import html
import json
import os
import urllib.parse
from typing import Optional

import streamlit as st

from config import (
    APP_NAME,
    APP_TAGLINE,
    COMPARATIVE_MODEL_ID,
    COURSE_TITLE,
    HEADLINE_STYLES,
    MIN_ARTICLE_CHARS,
    MIN_ARTICLE_WORDS,
    PRIMARY_MODEL_ID,
    PROJECT_TITLE,
)
from evaluation.rouge_evaluator import (
    create_multi_style_rouge_chart,
    create_rouge_bar_chart,
    evaluate_headline_rouge,
)
from models.headline_generator import (
    GenerationResult,
    LoadedModelBundle,
    ModelLoadError,
    generate_headlines,
    load_seq2seq_model,
)
from preprocessing.text_cleaner import (
    PreprocessedArticle,
    preprocess_article,
    validate_article_input,
)
from utils.helpers import count_chars, count_words, load_sample_articles
from utils.history import (
    add_history_entry,
    clear_history,
    get_history_entries,
    init_history_state,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(BASE_DIR, "assets", "styles.css")
SAMPLE_DATA_PATH = os.path.join(BASE_DIR, "sample_data", "sample_articles.txt")

PAGES = [
    "Home",
    "Generate Headlines",
    "Model Evaluation",
    "Generation History",
    "About the Project",
]


st.set_page_config(
    page_title=f"{APP_NAME} | {APP_TAGLINE}",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Load and inject custom dark-navy CSS styling."""
    if os.path.exists(CSS_PATH):
        with open(CSS_PATH, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_cached_model(model_id: str) -> LoadedModelBundle:
    """Cache the loaded Hugging Face Transformer model across reruns."""
    return load_seq2seq_model(model_id)


def init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    init_history_state(st.session_state)
    defaults = {
        "current_page": "Home",
        "nav_radio": "Home",
        "_pending_page": None,
        "article_input": "",
        "latest_result": None,
        "latest_preprocessed": None,
        "last_used_article": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def navigate_to(page_name: str) -> None:
    """Queue navigation to another page safely before widgets render."""
    st.session_state._pending_page = page_name
    st.rerun()


def render_copy_button(text_to_copy: str, unique_id: str) -> None:
    """Render a client-side copy-to-clipboard button with visual confirmation."""
    js_text = json.dumps(text_to_copy)
    safe_id = html.escape(unique_id)
    button_html = f"""<!DOCTYPE html>
<html>
<body style="margin:0;padding:0;background:transparent;overflow:hidden;">
  <button id="btn_{safe_id}" onclick="copyText_{safe_id}()"
    style="
      background: linear-gradient(90deg, rgba(56,189,248,0.16), rgba(139,92,246,0.20));
      color: #e2e8f0;
      border: 1px solid rgba(99,102,241,0.45);
      border-radius: 8px;
      padding: 6px 14px;
      font-family: Inter, system-ui, sans-serif;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
    ">
    Copy Headline
  </button>
  <script>
    function copyText_{safe_id}() {{
      const val = {js_text};
      const btn = document.getElementById("btn_{safe_id}");
      function markCopied() {{
        btn.innerText = "Copied ✓";
        btn.style.borderColor = "#38bdf8";
        btn.style.color = "#38bdf8";
        setTimeout(() => {{
          btn.innerText = "Copy Headline";
          btn.style.borderColor = "rgba(99,102,241,0.45)";
          btn.style.color = "#e2e8f0";
        }}, 1800);
      }}
      if (navigator.clipboard && window.isSecureContext) {{
        navigator.clipboard.writeText(val).then(markCopied).catch(() => fallbackCopy(val));
      }} else {{
        fallbackCopy(val);
      }}
      function fallbackCopy(txt) {{
        const ta = document.createElement("textarea");
        ta.value = txt;
        ta.style.position = "fixed";
        ta.style.left = "-9999px";
        document.body.appendChild(ta);
        ta.select();
        try {{ document.execCommand("copy"); markCopied(); }} catch (e) {{}}
        document.body.removeChild(ta);
      }}
    }}
  </script>
</body>
</html>"""
    data_uri = "data:text/html;charset=utf-8," + urllib.parse.quote(button_html)
    st.iframe(data_uri, height=38)


def render_sidebar() -> str:
    """Render sidebar branding, navigation radio, and quick model telemetry."""
    if st.session_state._pending_page is not None:
        st.session_state.nav_radio = st.session_state._pending_page
        st.session_state.current_page = st.session_state._pending_page
        st.session_state._pending_page = None

    with st.sidebar:
        st.markdown(
            f"""
            <div class="brand-box">
                <div class="brand-title">{APP_NAME}</div>
                <div class="brand-tagline">{APP_TAGLINE}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected = st.radio(
            "Navigation",
            PAGES,
            key="nav_radio",
            label_visibility="collapsed",
        )
        st.session_state.current_page = selected

        st.markdown("---")
        st.markdown("**Academic Context**")
        st.caption(f"{COURSE_TITLE}")
        st.caption(f"Primary Model: `{PRIMARY_MODEL_ID}`")
        st.caption(f"Comparative Model: `{COMPARATIVE_MODEL_ID}`")

        history_count = len(get_history_entries(st.session_state))
        st.caption(f"Session Runs Recorded: **{history_count}**")

    return selected


def render_home_page() -> None:
    """Render the Home dashboard with overview, features, and NLP pipeline."""
    st.markdown(
        f"""
        <div class="hero-card">
            <span class="hero-kicker">{COURSE_TITLE} • NLP Seq2Seq System</span>
            <h1 class="hero-title">{APP_NAME}: {APP_TAGLINE}</h1>
            <p class="hero-subtitle">
                <strong>{PROJECT_TITLE}</strong><br>
                An end-to-end Natural Language Processing application powered by pretrained
                Encoder-Decoder Transformers (<code>{PRIMARY_MODEL_ID}</code> and optional
                <code>{COMPARATIVE_MODEL_ID}</code> comparison) that transforms full-length news
                stories into five distinct, context-aware headlines and evaluates output quality
                using ROUGE metrics.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_cta1, col_cta2, _ = st.columns([1.4, 1.4, 3])
    with col_cta1:
        if st.button("Start Generating Headlines →", type="primary", use_container_width=True):
            navigate_to("Generate Headlines")
    with col_cta2:
        if st.button("Explore Model Architecture", use_container_width=True):
            navigate_to("About the Project")

    st.markdown("### How It Works")
    hw1, hw2, hw3 = st.columns(3)
    with hw1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">1. Input & Transformer-Safe Cleaning</div>
                <div class="card-body">
                    Paste a news story, upload a <code>.txt</code> file, or load a sample article.
                    The pipeline normalizes unicode punctuation, collapses noisy whitespace, and
                    runs NLTK sentence tokenization—while preserving grammar and stopwords needed
                    by attention layers.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hw2:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">2. BART Seq2Seq Headline Decoding</div>
                <div class="card-body">
                    <code>facebook/bart-large-cnn</code> encodes contextual relationships across the
                    article and decodes five distinct styles—Professional, Short & Concise,
                    Engaging, Informative, and SEO-Friendly—using tuned beam search, length
                    penalties, n-gram blocking, and nucleus sampling.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hw3:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">3. ROUGE Evaluation & History</div>
                <div class="card-body">
                    Compare generated headlines against a human reference using ROUGE-1, ROUGE-2,
                    and ROUGE-L Precision, Recall, and F1 visualizations in Plotly, and revisit
                    previous articles inside your session history.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Key Features")
    kf1, kf2, kf3, kf4 = st.columns(4)
    features = [
        ("5 Headline Styles", "Diverse outputs controlled via real PyTorch decoding hyperparameters."),
        ("Long-Article Chunking", "Hierarchical sentence-aware chunking handles articles beyond 1024 tokens."),
        ("BART vs T5 Comparison", "Optional side-by-side baseline comparison with Google's t5-small."),
        ("Interactive ROUGE Charts", "Visual Precision, Recall, and F1 analysis across all generated styles."),
    ]
    for col, (title, desc) in zip([kf1, kf2, kf3, kf4], features):
        with col:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="card-title">{title}</div>
                    <div class="card-body">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### End-to-End Machine Learning & NLP Pipeline")
    pipeline_stages = [
        ("Stage 1", "Input Article", "Paste / .txt upload"),
        ("Stage 2", "Text Validation", f"≥ {MIN_ARTICLE_WORDS} words"),
        ("Stage 3", "Preprocessing", "Unicode & NLTK sent."),
        ("Stage 4", "Tokenization", "BART BPE subwords"),
        ("Stage 5", "BART Model", "Encoder-Decoder"),
        ("Stage 6", "Generation", "5 decoding configs"),
        ("Stage 7", "Post-processing", "Headline formatting"),
        ("Stage 8", "5 Headline Cards", "Distinct + copyable"),
        ("Stage 9", "ROUGE Eval", "R-1 / R-2 / R-L"),
    ]

    row1 = st.columns(5)
    for col, (num, label, sub) in zip(row1, pipeline_stages[:5]):
        with col:
            st.markdown(
                f"""
                <div class="pipeline-step">
                    <div class="pipeline-num">{num}</div>
                    <div class="pipeline-label">{label}</div>
                    <div class="pipeline-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    row2 = st.columns(4)
    for col, (num, label, sub) in zip(row2, pipeline_stages[5:]):
        with col:
            st.markdown(
                f"""
                <div class="pipeline-step">
                    <div class="pipeline-num">{num}</div>
                    <div class="pipeline-label">{label}</div>
                    <div class="pipeline-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _execute_generation(
    raw_text: str,
    use_t5_compare: bool,
    force_variation: bool,
) -> None:
    """Validate, preprocess, run model inference, and persist results to session state."""
    is_valid, err_msg = validate_article_input(raw_text)
    if not is_valid:
        st.error(err_msg)
        return

    preprocessed: PreprocessedArticle = preprocess_article(raw_text)

    try:
        with st.spinner(f"Loading primary transformer ({PRIMARY_MODEL_ID})..."):
            primary_bundle = get_cached_model(PRIMARY_MODEL_ID)

        comp_bundle: Optional[LoadedModelBundle] = None
        if use_t5_compare:
            with st.spinner(f"Loading comparative model ({COMPARATIVE_MODEL_ID})..."):
                comp_bundle = get_cached_model(COMPARATIVE_MODEL_ID)

        with st.spinner("Running transformer tokenization & generating 5 headline styles..."):
            result: GenerationResult = generate_headlines(
                article=preprocessed,
                bundle=primary_bundle,
                comparative_bundle=comp_bundle,
                force_variation=force_variation,
            )
    except ModelLoadError as exc:
        st.error(f"Model Initialization Error: {exc}")
        return
    except Exception as exc:
        st.error(f"Inference failed unexpectedly: {exc}")
        return

    st.session_state.latest_result = result
    st.session_state.latest_preprocessed = preprocessed
    st.session_state.last_used_article = raw_text

    add_history_entry(
        session_state=st.session_state,
        article_text=preprocessed.cleaned_text,
        article_word_count=preprocessed.word_count,
        model_name=result.model_id,
        headlines=[
            {
                "style_key": h.style_key,
                "style_name": h.style_name,
                "badge": h.badge,
                "headline": h.headline,
                "word_count": h.word_count,
                "inference_time_sec": h.inference_time_sec,
            }
            for h in result.headlines
        ],
    )


def render_generate_page() -> None:
    """Render the main Headline Generation workspace."""
    st.title("Generate Headlines")
    st.caption(
        f"Enter a news article below to generate 5 styled headlines using `{PRIMARY_MODEL_ID}`."
    )

    samples = load_sample_articles(SAMPLE_DATA_PATH)
    sample_options = ["-- Select a sample news article --"] + list(samples.keys())

    ctrl_col1, ctrl_col2 = st.columns([2, 1.3])
    with ctrl_col1:
        chosen_sample = st.selectbox("Load Sample Article", sample_options)
        if chosen_sample != "-- Select a sample news article --":
            if st.button("Load Selected Sample into Editor"):
                st.session_state.article_input = samples[chosen_sample]
                st.rerun()

    with ctrl_col2:
        uploaded_file = st.file_uploader(
            "Or Upload a .txt Article",
            type=["txt"],
            help="Plain UTF-8 text file containing a news article.",
        )
        if uploaded_file is not None:
            try:
                file_text = uploaded_file.read().decode("utf-8", errors="replace")
                if file_text.strip() and file_text != st.session_state.get("_last_uploaded"):
                    st.session_state._last_uploaded = file_text
                    st.session_state.article_input = file_text
                    st.success(f"Loaded '{uploaded_file.name}' into editor.")
            except Exception as exc:
                st.error(f"Could not read uploaded file: {exc}")

    article_text = st.text_area(
        "News Article Input",
        key="article_input",
        height=240,
        placeholder=(
            "Paste a full news article here (at least "
            f"{MIN_ARTICLE_WORDS} words / {MIN_ARTICLE_CHARS} characters)..."
        ),
    )

    w_count = count_words(article_text)
    c_count = count_chars(article_text)

    stat_c1, stat_c2, stat_c3 = st.columns([1, 1, 2])
    stat_c1.metric("Word Count", w_count)
    stat_c2.metric("Character Count", c_count)
    with stat_c3:
        use_t5_compare = st.checkbox(
            f"Compare with `{COMPARATIVE_MODEL_ID}` baseline",
            value=False,
            help="Also generate a comparative headline using Google's T5-small model.",
        )

    btn_c1, btn_c2, btn_c3 = st.columns([1.4, 1.4, 2.2])
    generate_clicked = btn_c1.button("Generate 5 Headlines", type="primary", use_container_width=True)
    regenerate_clicked = btn_c2.button(
        "Regenerate Headlines",
        disabled=not bool(article_text.strip()),
        use_container_width=True,
    )
    if btn_c3.button("Clear Input", use_container_width=True):
        st.session_state.article_input = ""
        st.session_state.latest_result = None
        st.session_state.latest_preprocessed = None
        st.rerun()

    if generate_clicked:
        _execute_generation(article_text, use_t5_compare=use_t5_compare, force_variation=False)
    elif regenerate_clicked:
        _execute_generation(article_text, use_t5_compare=use_t5_compare, force_variation=True)

    result: Optional[GenerationResult] = st.session_state.latest_result
    preprocessed: Optional[PreprocessedArticle] = st.session_state.latest_preprocessed

    if result is not None and preprocessed is not None:
        st.markdown("---")
        st.subheader("Generated Headline Variations")

        tel1, tel2, tel3, tel4 = st.columns(4)
        tel1.metric("Primary Model", result.model_id.split("/")[-1])
        tel2.metric("Compute Device", result.device.upper())
        tel3.metric("Input Tokens", result.input_token_count)
        tel4.metric("Total Inference", f"{result.total_inference_sec:.2f}s")

        if result.was_chunked:
            st.info(
                f"Long article detected ({result.input_token_count} tokens). "
                f"Hierarchically condensed across {result.chunk_count} sentence-aware chunks before headline decoding."
            )

        for idx, item in enumerate(result.headlines):
            safe_headline = html.escape(item.headline)
            safe_style = html.escape(item.style_name)
            safe_badge = html.escape(item.badge)
            safe_desc = html.escape(item.description)

            st.markdown(
                f"""
                <div class="headline-card">
                    <div class="headline-meta-row">
                        <span class="style-pill">{safe_style} • {safe_badge}</span>
                        <span class="stat-pill">{item.word_count} words • {item.char_count} chars • {item.inference_time_sec:.2f}s</span>
                    </div>
                    <div class="headline-text">{safe_headline}</div>
                    <p class="headline-desc">{safe_desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            act_col1, act_col2 = st.columns([1.2, 4.8])
            with act_col1:
                render_copy_button(item.headline, unique_id=f"hl_{idx}_{item.style_key}")
            with act_col2:
                with st.expander("Decoding Parameters"):
                    st.json(item.generation_params)

        if result.comparative_headline is not None:
            comp = result.comparative_headline
            st.markdown("### Comparative Baseline Output (`t5-small`)")
            st.markdown(
                f"""
                <div class="headline-card" style="border-left-color: #38bdf8;">
                    <div class="headline-meta-row">
                        <span class="style-pill">T5-Small Comparative Baseline</span>
                        <span class="stat-pill">{comp.word_count} words • {comp.inference_time_sec:.2f}s</span>
                    </div>
                    <div class="headline-text">{html.escape(comp.headline)}</div>
                    <p class="headline-desc">Generated with <code>{COMPARATIVE_MODEL_ID}</code> using the "summarize:" prefix.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            render_copy_button(comp.headline, unique_id="hl_t5_comp")

        with st.expander("Inspect NLP Preprocessing Telemetry"):
            st.markdown(
                "**Why stopwords are preserved:** Pretrained BART models rely on function words and intact syntax "
                "for bidirectional self-attention. We clean noise without stripping stopwords or stemming."
            )
            st.write(
                f"- **Sentences Detected:** {preprocessed.sentence_count}\n"
                f"- **Avg. Sentence Length:** {preprocessed.avg_sentence_length} words\n"
                f"- **Top Extracted Topic Terms (for SEO focus):**"
            )
            kw_html = "".join(
                f'<span class="keyword-tag">{html.escape(kw)}</span>'
                for kw in preprocessed.top_keywords
            )
            st.markdown(kw_html, unsafe_allow_html=True)
            st.markdown("**Cleaned Text Passed to Tokenizer**")
            st.code(preprocessed.cleaned_text, language=None)

        if st.button("Evaluate These Headlines with ROUGE →", type="primary"):
            navigate_to("Model Evaluation")


def render_evaluation_page() -> None:
    """Render the ROUGE Evaluation page with Plotly visualizations."""
    st.title("Model Evaluation (ROUGE Metrics)")
    st.caption(
        "Compare a generated headline against a human-written reference headline using ROUGE-1, ROUGE-2, and ROUGE-L."
    )

    latest_result: Optional[GenerationResult] = st.session_state.latest_result
    candidate_default = ""
    style_items = []

    if latest_result and latest_result.headlines:
        style_items = [
            {"style_name": h.style_name, "headline": h.headline}
            for h in latest_result.headlines
        ]
        options = [f"{h.style_name}: {h.headline}" for h in latest_result.headlines]
        selected_opt = st.selectbox("Pick a Generated Headline from Your Latest Run", options)
        selected_idx = options.index(selected_opt)
        candidate_default = latest_result.headlines[selected_idx].headline
    else:
        st.info(
            "Tip: Generate headlines on the **Generate Headlines** page first to auto-populate candidates, "
            "or type any candidate headline below."
        )

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        reference_headline = st.text_input(
            "Reference Headline (Ground Truth)",
            placeholder="e.g., Photonic AI Chip Cuts Inference Power Usage by 60 Percent",
        )
    with col_in2:
        candidate_headline = st.text_input(
            "Candidate Headline (Model Output)",
            value=candidate_default,
            placeholder="Paste or select a generated headline...",
        )

    if st.button("Compute ROUGE Scores", type="primary"):
        if not reference_headline.strip() or not candidate_headline.strip():
            st.warning("Please provide both a reference headline and a candidate headline.")
        else:
            report = evaluate_headline_rouge(reference_headline, candidate_headline)

            m1, m2, m3 = st.columns(3)
            for col, metric_key in zip([m1, m2, m3], ["ROUGE-1", "ROUGE-2", "ROUGE-L"]):
                d = report.scores[metric_key]
                with col:
                    st.markdown(
                        f"""
                        <div class="metric-box">
                            <div class="metric-val">{d.f1:.1f}%</div>
                            <div class="metric-lbl">{metric_key} F1 Score</div>
                            <div style="font-size:0.78rem;color:#cbd5e1;margin-top:0.35rem;">
                                Precision: {d.precision:.1f}% &nbsp;|&nbsp; Recall: {d.recall:.1f}%
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.plotly_chart(create_rouge_bar_chart(report), width="stretch")

            if style_items:
                st.plotly_chart(
                    create_multi_style_rouge_chart(reference_headline, style_items),
                    width="stretch",
                )

    st.warning(
        "**Important NLP Evaluation Note:** ROUGE measures *lexical overlap* (matching unigrams, bigrams, "
        "and longest common subsequences) between the generated headline and one reference headline. "
        "It does **not** independently establish factual correctness, semantic equivalence across synonyms, "
        "or journalistic appeal—a valid paraphrased headline can receive a low ROUGE score while still being accurate."
    )


def render_history_page() -> None:
    """Render session-based Generation History."""
    st.title("Generation History")
    st.caption("Session-based record of your generated headlines and source articles.")

    entries = get_history_entries(st.session_state)

    top_c1, top_c2 = st.columns([3, 1])
    with top_c1:
        st.write(f"Total runs in current session: **{len(entries)}**")
    with top_c2:
        if st.button("Clear History", disabled=len(entries) == 0, use_container_width=True):
            clear_history(st.session_state)
            st.rerun()

    if not entries:
        st.info("No headlines generated yet in this session. Head to **Generate Headlines** to start!")
        return

    for entry in entries:
        with st.expander(
            f"Run #{entry.entry_id} • {entry.timestamp} • {entry.article_word_count} words • {entry.model_name}",
            expanded=(entry.entry_id == entries[0].entry_id),
        ):
            st.markdown(f"**Article Preview:** {html.escape(entry.article_preview)}")
            for h in entry.headlines:
                st.markdown(
                    f"- **{h['style_name']}** ({h['word_count']} words): *{h['headline']}*"
                )
            if st.button(f"Revisit Article #{entry.entry_id}", key=f"revisit_{entry.entry_id}"):
                st.session_state.article_input = entry.full_article
                navigate_to("Generate Headlines")


def render_about_page() -> None:
    """Render Model Information and Academic NLP Overview."""
    st.title("About the Project & Model Architecture")
    st.caption(f"{PROJECT_TITLE} — {APP_NAME}")

    st.info(
        "**Scope Disclosure:** This application performs inference using pretrained weights from Hugging Face "
        f"(`{PRIMARY_MODEL_ID}` and `{COMPARATIVE_MODEL_ID}`). No custom model training or fine-tuning is performed locally."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">What is Natural Language Processing (NLP)?</div>
                <div class="card-body">
                    NLP is a subfield of Artificial Intelligence concerned with enabling computers to parse,
                    represent, understand, and generate human language. Modern NLP replaces brittle rule-based
                    grammars with deep neural networks trained on vast text corpora to capture syntax, semantics,
                    and discourse context.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">What is Text Summarization?</div>
                <div class="card-body">
                    Text summarization condenses long documents into concise statements while preserving core meaning.
                    <strong>Extractive</strong> summarization selects verbatim sentences, whereas
                    <strong>Abstractive</strong> summarization (used here) generates novel phrasing and compressed
                    clauses—making it ideal for writing crisp news headlines.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")
    c3, c4 = st.columns(2)
    with c3:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">Transformer & Encoder-Decoder Architecture</div>
                <div class="card-body">
                    Introduced by Vaswani et al. (2017), the Transformer relies on <strong>Self-Attention</strong>
                    to weigh relationships between all tokens in parallel. In an <strong>Encoder-Decoder</strong>
                    setup, the bidirectional Encoder builds contextual representations of the entire news article,
                    while the autoregressive Decoder attends to those representations via <strong>Cross-Attention</strong>
                    to generate headlines token by token.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="glass-card">
                <div class="card-title">How BART Works & Why Pretrained Models Matter</div>
                <div class="card-body">
                    <strong>BART</strong> (Bidirectional and Auto-Regressive Transformers) combines a BERT-like
                    bidirectional encoder with a GPT-like causal decoder, pretrained as a denoising autoencoder
                    by corrupting and reconstructing text. <code>facebook/bart-large-cnn</code> is further fine-tuned
                    on CNN/DailyMail news summaries. Pretrained models transfer rich linguistic knowledge without
                    requiring massive GPU clusters or labeled datasets from scratch.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Active Model & Style Generation Settings")
    st.write(
        f"- **Primary Model:** `{PRIMARY_MODEL_ID}` (406M parameters, 1024-token encoder window)\n"
        f"- **Comparative Baseline:** `{COMPARATIVE_MODEL_ID}` (60M parameters, 512-token window)\n"
        "- **Framework:** PyTorch + Hugging Face `transformers`"
    )

    style_rows = []
    for s in HEADLINE_STYLES:
        p = s.generation_params
        style_rows.append(
            {
                "Style": s.name,
                "min_new_tokens": p.get("min_new_tokens"),
                "max_new_tokens": p.get("max_new_tokens"),
                "num_beams": p.get("num_beams"),
                "length_penalty": p.get("length_penalty"),
                "repetition_penalty": p.get("repetition_penalty"),
                "no_repeat_ngram_size": p.get("no_repeat_ngram_size"),
                "do_sample": p.get("do_sample"),
            }
        )
    st.dataframe(style_rows, width="stretch", hide_index=True)


def main() -> None:
    """Entry point for the Streamlit application."""
    inject_custom_css()
    init_session_state()
    page = render_sidebar()

    if page == "Home":
        render_home_page()
    elif page == "Generate Headlines":
        render_generate_page()
    elif page == "Model Evaluation":
        render_evaluation_page()
    elif page == "Generation History":
        render_history_page()
    elif page == "About the Project":
        render_about_page()


if __name__ == "__main__":
    main()

