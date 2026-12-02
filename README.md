# AI-Powered News Headline Generator Using Natural Language Processing

**Application Name:** HEADLINE AI — *"Turn Stories Into Headlines."*  
**Course:** Machine Learning Lab Practicals (MLLP)  
**Group Members:** Saanidhya Sharma (Roll No. `2330397`) & Ritik Raj Singh (Roll No. `2330254`)  
**Primary Model:** [`facebook/bart-large-cnn`](https://huggingface.co/facebook/bart-large-cnn) (Pretrained Encoder-Decoder Transformer)  
**Comparative Baseline:** [`t5-small`](https://huggingface.co/google-t5/t5-small) (Google Text-to-Text Transfer Transformer)  
**Upstream Dataset Reference:** [`abisee/cnn_dailymail`](https://huggingface.co/datasets/abisee/cnn_dailymail)  
**Project Report (PDF):** [`report/HEADLINE_AI_Project_Report.pdf`](report/HEADLINE_AI_Project_Report.pdf)  
**Implementation Notebook:** [`notebooks/headline_generation_pipeline.ipynb`](notebooks/headline_generation_pipeline.ipynb)  
**Sample Inputs & Real Outputs:** [`sample_data/sample_outputs.md`](sample_data/sample_outputs.md)

---

## 1. Project Title

**AI-Powered News Headline Generator Using Natural Language Processing (HEADLINE AI)**

---

## 2. Abstract

Digital newsrooms, content aggregators, and editorial teams process thousands of articles daily and require concise, accurate, and audience-tailored headlines within seconds. Manual headline drafting is time-intensive and often inconsistent across editorial formats (broadsheet, mobile alerts, social feeds, and search engines).

This project presents **HEADLINE AI**, an end-to-end Natural Language Processing (NLP) system built with Python, PyTorch, Hugging Face Transformers, NLTK, ROUGE, Plotly, and Streamlit. Rather than relying on brittle keyword heuristics or extractive sentence truncation, the system uses pretrained sequence-to-sequence Transformer inference (`facebook/bart-large-cnn`, with optional `t5-small` comparison) to perform abstractive headline generation. Given a raw news article (via text input or `.txt` upload), the pipeline performs transformer-safe text cleaning and sentence tokenization, manages long documents via hierarchical sentence-aware chunking, and decodes **five distinct headline styles** (Professional, Short & Concise, Engaging, Informative, and SEO-Friendly) by varying beam search, length penalties, repetition penalties, n-gram blocking, and nucleus sampling. Generated headlines can be quantitatively benchmarked against human reference headlines using **ROUGE-1**, **ROUGE-2**, and **ROUGE-L** metrics rendered via interactive Plotly charts.

---

## 3. Introduction

Headline generation is a specialized form of **extreme abstractive text summarization**, where a multi-paragraph article (often 150–1,000+ words) must be compressed into a single grammatical line (typically 6–18 words) that captures the central event, entities, and outcome.

Early NLP systems tackled this task using frequency-based extractive methods (such as TF-IDF or TextRank) or statistical phrase templates. While computationally lightweight, extractive approaches often copy overly long clauses or fail to synthesize information spread across multiple sentences. Modern pretrained **Encoder-Decoder Transformers**—such as **BART** (Lewis et al., 2019) and **T5** (Raffel et al., 2020)—overcome these limitations by learning deep contextual representations during large-scale self-supervised pretraining and generating fluent, novel phrasing autoregressively.

*Note on Scope:* This project implements **pretrained transformer inference** using weights fine-tuned on news summarization corpora (`facebook/bart-large-cnn` and `t5-small`). It does not claim custom model training or local weight fine-tuning.

---

## 4. Problem Statement

Given an unstructured news article $X = (w_1, w_2, \dots, w_n)$ of arbitrary length:
1. Automated headline systems must produce short, grammatically valid, and contextually faithful headlines $Y = (y_1, y_2, \dots, y_m)$ where $m \ll n$.
2. Different publishing channels require distinct headline tones and lengths (e.g., concise mobile alerts vs. detail-rich informative titles vs. keyword-rich SEO headlines), without duplicating identical outputs.
3. Long articles exceeding a Transformer's positional token limit (e.g., 1,024 tokens for BART) must be handled gracefully without crashing or silently losing downstream context.
4. Generated outputs require standardized lexical overlap evaluation (ROUGE) alongside transparent interpretation of metric limitations.

---

## 5. Objectives

- Build a clean, modular Python NLP pipeline separating preprocessing, inference, evaluation, session history, and UI layers.
- Implement transformer-safe preprocessing (unicode normalization, whitespace/noise cleanup, NLTK sentence tokenization) without destroying syntax via stopword removal or stemming.
- Integrate Hugging Face `facebook/bart-large-cnn` (and optional `t5-small` comparison) using PyTorch and Streamlit `@st.cache_resource` caching.
- Generate **five distinct headline styles** per article via principled decoding parameter control (`max_length`, `min_length`, `num_beams`, `length_penalty`, `repetition_penalty`, `no_repeat_ngram_size`, and top-$p$ sampling).
- Implement **ROUGE-1, ROUGE-2, and ROUGE-L** evaluation with interactive Plotly Precision/Recall/F1 visualizations.
- Deliver an academic-ready, responsive dark-navy **HEADLINE AI** dashboard suitable for live MLLP demonstration and viva examination.

---

## 6. Literature / Background Overview

- **Extractive vs. Abstractive Summarization:** Extractive models (e.g., Edmundson, TextRank) select existing spans from the source text. Abstractive models (Rush et al., 2015; See et al., 2017) use sequence-to-sequence neural networks to generate new word sequences conditioned on the source document.
- **The Transformer Architecture (Vaswani et al., 2017):** Replaced recurrent RNN/LSTM bottlenecks with parallelized **Multi-Head Self-Attention** and positional encodings, enabling long-range dependency modeling across documents.
- **BART (Lewis et al., 2019 — *Denoising Sequence-to-Sequence Pre-training*):** Combines a bidirectional encoder (like BERT) with an autoregressive decoder (like GPT). Pretrained by corrupting text (token masking, deletion, sentence permutation, document rotation) and reconstructing the original document. Fine-tuned on CNN/DailyMail news articles (`facebook/bart-large-cnn`), it excels at factual news compression.
- **T5 (Raffel et al., 2020 — *Exploring the Limits of Transfer Learning*):** Frames every NLP task as text-to-text (e.g., prepending `"summarize: "` to an article), providing a strong lightweight comparative baseline (`t5-small`).
- **ROUGE (Lin, 2004 — *Recall-Oriented Understudy for Gisting Evaluation*):** Standard automatic metric comparing $n$-gram and subsequence overlap between candidate summaries and reference summaries.

---

## 7. Technologies Used

| Component | Technology / Library | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.10+ | Core implementation |
| Frontend UI | Streamlit | Interactive multi-page web dashboard & `@st.cache_resource` |
| Deep Learning | PyTorch | Tensor execution & `torch.no_grad()` inference |
| NLP Models | Hugging Face `transformers` | `facebook/bart-large-cnn` & `t5-small` tokenizers/models |
| Text Preprocessing | NLTK (`punkt` / `punkt_tab`) | Sentence boundary tokenization |
| Evaluation | `rouge-score` | ROUGE-1, ROUGE-2, ROUGE-L calculation |
| Visualization | Plotly | Interactive dark-themed grouped bar charts |

---

## 8. System Architecture

```text
headline-generator/
│
├── app.py                      # Streamlit multipage dashboard (HEADLINE AI)
├── config.py                   # Central model IDs, validation bounds & 5 style configs
├── requirements.txt            # Python package dependencies
├── README.md                   # Complete academic documentation & viva guide
│
├── models/
│   ├── __init__.py
│   └── headline_generator.py   # Model loading, chunking, 5-style decoding, T5 baseline
│
├── preprocessing/
│   ├── __init__.py
│   └── text_cleaner.py         # Unicode normalization, cleaning, NLTK sentence splitting
│
├── evaluation/
│   ├── __init__.py
│   └── rouge_evaluator.py      # ROUGE-1/2/L scoring & Plotly comparison charts
│
├── utils/
│   ├── __init__.py
│   ├── history.py              # Session-state generation history management
│   └── helpers.py              # Word/char counters, title-case formatting, sample loader
│
├── assets/
│   └── styles.css              # Dark navy + blue/violet gradient CSS theme
│
├── docs/
│   ├── pipeline_diagram.png    # 9-stage NLP & Transformer block diagram
│   └── rouge_evaluation_chart.png  # ROUGE F1 comparison plot
│
├── notebooks/
│   └── headline_generation_pipeline.ipynb  # Interactive pipeline notebook
│
├── report/
│   └── HEADLINE_AI_Project_Report.pdf      # Formal 8-section MLLP project report
│
└── sample_data/
    ├── sample_articles.txt     # Five multi-domain sample news articles for testing
    └── sample_outputs.md       # Real generated outputs & ROUGE evaluation tables
```

---

## 9. NLP Methodology & Machine Learning Pipeline

![HEADLINE AI Processing Pipeline](docs/pipeline_diagram.png)

The system executes a 9-stage pipeline:

```text
Input News Article (Paste / .txt Upload / Sample)
       ↓
1. Text Validation (Non-empty, ≥ 20 words, ≥ 100 characters)
       ↓
2. Text Preprocessing (NFKC Unicode normalization, URL/noise removal, whitespace collapse, NLTK sent_tokenize)
       ↓
3. Tokenization (BART Byte-Pair Encoding / T5 SentencePiece subword tokenization)
       ↓
4. Long-Document Handling (Hierarchical sentence-aware chunking if tokens > 1024)
       ↓
5. BART Transformer Model (Bidirectional Encoder + Autoregressive Cross-Attention Decoder)
       ↓
6. Styled Headline Decoding (5 distinct hyperparameter profiles + deduplication guard)
       ↓
7. Post-processing (Lead sentence extraction, clause bounds, AP-style casing)
       ↓
8. Multiple Headline Outputs (5 interactive cards + copy-to-clipboard)
       ↓
9. ROUGE Evaluation (ROUGE-1, ROUGE-2, ROUGE-L Precision, Recall, F1 + Plotly)
```

### Why Stopwords & Stemming Are NOT Applied Before BART
Classical bag-of-words models remove stopwords (*"the", "is", "of", "not"*) to shrink vocabulary size. In contrast, pretrained Transformers rely on **intact syntactic structure and function words** (including negations, prepositions, and tense markers) to compute contextual self-attention. Removing stopwords or aggressively stemming words degrades fluency and alters factual meaning before the encoder even reads the article.

---

## 10. Model Explanation

### Encoder-Decoder Architecture (`facebook/bart-large-cnn`)
- **Encoder (12 layers, bidirectional):** Processes the entire input article simultaneously using Multi-Head Self-Attention:
  $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
  Each token embedding incorporates context from both preceding and following words.
- **Decoder (12 layers, autoregressive):** Generates headline tokens one step at a time ($y_1, y_2, \dots, y_t$). Masked self-attention prevents attending to future tokens, while **Cross-Attention** queries the encoder's hidden states so every generated word stays grounded in the source article.
- **Parameter Count:** ~406M parameters, maximum encoder sequence length of 1,024 tokens.

### Five Decoding Styles
1. **Professional News Headline:** Deterministic beam search (`num_beams=6`, `length_penalty=1.0`, `no_repeat_ngram_size=3`) for balanced, authoritative phrasing.
2. **Short and Concise Headline:** Low `length_penalty=0.4` and tight `max_length=12` for crisp breaking-news brevity.
3. **Engaging Headline:** Nucleus sampling (`do_sample=True`, `top_p=0.92`, `top_k=50`, `temperature=0.85`) for expressive variation.
4. **Informative Headline:** Higher `length_penalty=1.8` and `min_length=14` to retain rich factual context.
5. **SEO-Friendly Headline:** Selects salient keyword-dense sentences (preserving the lead sentence and natural grammar) combined with `top_p=0.90` decoding.

---

## 11. Implementation Highlights

- **Resource Caching:** `app.py` caches models via `@st.cache_resource` so weights load once per server lifecycle rather than on every UI interaction.
- **Duplicate Prevention:** `headline_generator.py` requests multiple beam/sampled candidates (`num_return_sequences=3`) and normalizes strings to guarantee five genuinely distinct headlines without fabricating static outputs.
- **Graceful Error Handling:** Missing network access, corrupt `.txt` encodings, or short/empty inputs surface clear UI alerts without stack-trace crashes.

---

## 12. Results & Visualizations

![ROUGE F1 Comparison Chart](docs/rouge_evaluation_chart.png)

Full benchmark tables with real inputs, all five generated BART headline styles, `t5-small` comparative baselines, inference timings, and ROUGE-1 / ROUGE-2 / ROUGE-L scores are recorded in [`sample_data/sample_outputs.md`](sample_data/sample_outputs.md) and [`report/HEADLINE_AI_Project_Report.pdf`](report/HEADLINE_AI_Project_Report.pdf).

When running live (`streamlit run app.py`), the application provides:
- **Home Dashboard:** Project overview, 9-stage pipeline grid, and quick navigation.
- **Generate Headlines:** Real-time word/character counters, 5 styled headline cards with individual word counts, copy-to-clipboard buttons, decoding parameter inspectors, optional `t5-small` comparison, and preprocessing telemetry.
- **Model Evaluation:** Interactive Plotly grouped bar charts showing ROUGE-1, ROUGE-2, and ROUGE-L Precision, Recall, and F1, plus cross-style F1 comparison across all 5 headlines.
- **Generation History:** Expandable session log allowing one-click article reloading.

*(Add screenshots captured during your local lab run here for your final MLLP lab report submission.)*

---

## 13. Evaluation Metrics (Mathematical Formulation of ROUGE)

Given a candidate headline $C$ and a human reference headline $R$:

### 1. ROUGE-$N$ ($n$-gram overlap; e.g., ROUGE-1 for unigrams, ROUGE-2 for bigrams)
- **Recall:**
  $$\text{ROUGE-}N_{\text{Recall}} = \frac{\sum_{g \in R} \text{Count}_{\text{match}}(g)}{\sum_{g \in R} \text{Count}(g)}$$
- **Precision:**
  $$\text{ROUGE-}N_{\text{Precision}} = \frac{\sum_{g \in C} \text{Count}_{\text{match}}(g)}{\sum_{g \in C} \text{Count}(g)}$$
- **F1-Measure:**
  $$\text{ROUGE-}N_{\text{F1}} = \frac{2 \cdot P \cdot R}{P + R}$$

### 2. ROUGE-L (Longest Common Subsequence)
Let $\text{LCS}(R, C)$ be the length of the longest common subsequence (preserving word order without requiring strict adjacency), with $|R|$ and $|C|$ as token lengths:
$$R_{\text{LCS}} = \frac{\text{LCS}(R, C)}{|R|}, \quad P_{\text{LCS}} = \frac{\text{LCS}(R, C)}{|C|}, \quad F_{\text{LCS}} = \frac{(1 + \beta^2) R_{\text{LCS}} P_{\text{LCS}}}{R_{\text{LCS}} + \beta^2 P_{\text{LCS}}}$$
where $\beta = 1$ yields the standard harmonic F1 score used in our evaluation module.

### Critical Caveat on ROUGE
**ROUGE measures lexical overlap only.** It does **not** verify factual consistency, penalize subtle entity hallucinations if words overlap, or recognize valid semantic synonyms (e.g., *"cuts power by 60%"* vs. *"reduces energy consumption by three-fifths"*). Human editorial review remains essential for production newsrooms.

---

## 14. Limitations

1. **Inference Latency on CPU:** `facebook/bart-large-cnn` (~1.6 GB weights) runs in ~1–4 seconds per style on CPU, though GPU acceleration reduces this substantially.
2. **Pretrained Domain Bias:** Fine-tuned on CNN/DailyMail summaries, BART naturally generates 1–2 sentence summaries unless constrained via decoding length limits and post-processing.
3. **No Custom Fine-Tuning on Headline-Only Datasets:** Uses pretrained summarization weights rather than training specifically on Gigaword/XSum extreme headline datasets.
4. **Session-Only Persistence:** History is stored in `st.session_state` and clears when the browser session/server restarts.

---

## 15. Future Scope

1. Fine-tune BART or FLAN-T5 on dedicated headline corpora (e.g., XSum, Annotated Gigaword, or Newsroom) using LoRA / PEFT.
2. Add semantic similarity evaluation (**BERTScore** and **MoverScore**) alongside ROUGE to capture synonym-aware meaning overlap.
3. Integrate factual consistency / NLI-based hallucination scoring (e.g., SummaC or DeBERTa NLI).
4. Add SQLite/PostgreSQL persistence, user accounts, and batch CSV export for editorial workflows.
5. Support multilingual news articles using `mBART-50` or `mT5`.

---

## 16. Installation Instructions

```bash
# 1. Navigate to the project directory
cd headline-generator

# 2. (Recommended) Create and activate a virtual environment
python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

# 3. Install required dependencies
pip install -r requirements.txt

# 4. (Optional) Pre-download NLTK sentence tokenizer data
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('punkt')"
```

---

## 17. How to Execute the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal (typically `http://localhost:8501`).  
*Note:* On the very first generation run, Hugging Face Transformers will download `facebook/bart-large-cnn` (~1.63 GB) and cache it locally for subsequent offline/fast launches.

---

## 18. Important MLLP Viva Questions & Answers

1. **Why did you use BART instead of BERT or GPT-2 alone?**  
   BERT is an encoder-only model suited for classification/NER, not open-ended text generation. GPT-2 is decoder-only. **BART** uses a full **Encoder-Decoder** architecture—bidirectional encoding to understand the entire article plus autoregressive decoding to generate fluent headlines.
2. **Why did you NOT remove stopwords or apply Porter stemming during preprocessing?**  
   Pretrained Transformers rely on intact grammar, prepositions, and negations to build contextual self-attention maps. Stripping stopwords produces broken fragments that harm BART's output quality.
3. **What is the difference between Extractive and Abstractive headline generation?**  
   Extractive methods copy existing words/sentences verbatim from the article. Abstractive methods (BART/T5) generate novel phrasing and compressed clauses conditioned on semantic understanding.
4. **How do `num_beams`, `length_penalty`, and `no_repeat_ngram_size` affect output?**  
   `num_beams` explores top-$k$ sequences simultaneously instead of greedy decoding; `length_penalty < 1.0` favors shorter concise headlines while `> 1.0` encourages longer informative ones; `no_repeat_ngram_size=3` blocks repeated 3-word phrases.
5. **How does your system handle articles longer than 1,024 tokens?**  
   The generator measures tokenized length and, if it exceeds BART's 1,024-token positional window, splits sentences into overlapping token-bounded chunks, summarizes each chunk, and feeds the condensed representation into styled headline decoding.
6. **What do ROUGE-1, ROUGE-2, and ROUGE-L measure, and what is their main limitation?**  
   ROUGE-1 measures unigram overlap, ROUGE-2 measures bigram overlap (capturing fluency/word pairs), and ROUGE-L measures Longest Common Subsequence (word order). Their main limitation is measuring only lexical overlap—not factual correctness or synonym equivalence.
7. **Why do you use `@st.cache_resource` in Streamlit?**  
   Streamlit reruns `app.py` on every button click. `@st.cache_resource` keeps the ~1.6 GB PyTorch model and tokenizer resident in memory across reruns instead of reloading from disk every time.

