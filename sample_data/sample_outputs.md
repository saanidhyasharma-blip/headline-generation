# Sample Inputs and Real Generated Outputs

This document records actual outputs produced by **HEADLINE AI** using pretrained `facebook/bart-large-cnn` (primary) and `t5-small` (comparative baseline) on CPU (`torch 2.12.0+cpu`, `transformers 5.10.2`), evaluated against reference headlines using `rouge-score` (`use_stemmer=True`).

---

## Sample 1: Technology — Global AI Semiconductor Breakthrough
- **Input Stats:** 144 words | 1,108 characters | 5 sentences | 170 BART tokens
- **Extracted Salient Keywords:** `data`, `percent`, `power`, `accelerates`, `accelerator`, `adoption`
- **Reference Headline (for ROUGE):** *Photonic AI Accelerator Chip Cuts Power Usage by 60 Percent*
- **Total BART 5-Style Inference Time:** 17.60s (CPU)

| Style | Generated Headline | Words | Time (s) | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Professional News** | Researchers at a Consortium of European and Asian Microelectronics Institutes Unveiled a New Photonic AI Accelerator Chip on Tuesday | 19 | 3.69 | 27.59% | 22.22% | 27.59% |
| **Short and Concise** | The photonic AI accelerator chip uses lasers to process data | 10 | 2.89 | 40.00% | 33.33% | 40.00% |
| **Engaging** | The chip uses microscopic optical waveguides to perform matrix multiplications | 10 | 2.99 | 10.00% | 0.00% | 10.00% |
| **Informative** | Researchers at a consortium of European and Asian microelectronics institutes unveiled a new photonic AI accelerator chip | 17 | 3.96 | 29.63% | 24.00% | 29.63% |
| **SEO-Friendly** | Researchers at a Consortium of European and Asian Microelectronics Institutes Unveiled the New Photonic AI Accelerator Chip on Tuesday | 19 | 2.99 | 27.59% | 22.22% | 27.59% |
| **T5-small (Baseline)** | A Consortium of European and Asian Microelectronics Institutes Unveiled a New Photonic AI Accelerator Chip on Tuesday | 17 | 1.08 | 29.63% | 24.00% | 29.63% |

---

## Sample 2: Space & Science — NASA Webb Telescope Water Vapor Discovery
- **Input Stats:** 148 words | 1,073 characters | 5 sentences | 196 BART tokens
- **Extracted Salient Keywords:** `atmospheric`, `earth`, `space`, `star`, `water`, `analyzing`
- **Reference Headline (for ROUGE):** *James Webb Telescope Detects Water Vapor on Exoplanet K2-418c*
- **Total BART 5-Style Inference Time:** 17.96s (CPU)

| Style | Generated Headline | Words | Time (s) | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Professional News** | Astronomers Analyzing Fresh Infrared Spectroscopy Readings From the James Webb Space Telescope Have Confirmed Clear Signatures of Water Vapor and Carbon-bearing Molecules | 22 | 3.73 | 30.30% | 12.90% | 30.30% |
| **Short and Concise** | Astronomers analyze infrared spectroscopy readings from the James Webb Space Telescope | 11 | 2.86 | 28.57% | 10.53% | 28.57% |
| **Engaging** | Planet K2-418c sits within its host star's habitable zone | 9 | 3.05 | 19.05% | 10.53% | 19.05% |
| **Informative** | Astronomers analyzing fresh infrared spectroscopy readings from the James Webb Space Telescope have confirmed clear signatures of water vapor and carbon-bearing molecules in the upper atmosphere | 26 | 4.20 | 27.03% | 11.43% | 27.03% |
| **SEO-Friendly** | James Webb Space Telescope Has Confirmed Clear Signatures of Water Vapor and Carbon-bearing Molecules in Upper Atmosphere of Temperate Exoplanet | 20 | 3.05 | 38.71% | 13.79% | 38.71% |
| **T5-small (Baseline)** | Clear Signatures of Water Vapor and Carbon-bearing Molecules in the Upper Atmosphere of a Temperate Exoplanet Orbiting a Red Dwarf Star Roughly Ninety Light-years From Earth | 26 | 1.06 | 15.79% | 5.56% | 15.79% |

---

## Sample 3: Economy & Finance — Central Banks Signal Gradual Rate Pivot
- **Input Stats:** 134 words | 961 characters | 4 sentences | 149 BART tokens
- **Extracted Salient Keywords:** `inflation`, `price`, `two`, `america`, `annual`, `applicants`
- **Reference Headline (for ROUGE):** *Major Central Banks Signal Interest Rate Cuts as Inflation Cools*
- **Total BART 5-Style Inference Time:** 15.14s (CPU)

| Style | Generated Headline | Words | Time (s) | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Professional News** | Major Central Banks Across North America and Europe Signaled on Thursday That Inflation Has Cooled | 15 | 2.66 | 48.00% | 17.39% | 48.00% |
| **Short and Concise** | Core consumer price inflation falls for fourth consecutive month | 9 | 2.75 | 10.53% | 0.00% | 10.53% |
| **Engaging** | Core consumer price inflation fell for the fourth consecutive month to an annual pace of two point four percent | 19 | 2.96 | 6.90% | 0.00% | 6.90% |
| **Informative** | Major central banks across North America and Europe signaled on Thursday that inflation has cooled steadily enough to consider a measured sequence of interest rate reductions | 26 | 2.78 | 44.44% | 17.65% | 33.33% |
| **SEO-Friendly** | Core Consumer Price Inflation Falls for the Fourth Consecutive Month to an Annual Pace of Two Point Four Percent | 19 | 3.05 | 6.90% | 0.00% | 6.90% |
| **T5-small (Baseline)** | Core Consumer Price Inflation Fell for the Fourth Consecutive Month to an Annual Pace of Two Point Four Percent | 19 | 0.92 | 6.90% | 0.00% | 6.90% |

---

### Key Observation on ROUGE Scores
Notice in Sample 1 (*Engaging*) and Sample 3 (*Short and Concise*), valid, factually accurate headlines focusing on a secondary metric (*"uses microscopic optical waveguides"* or *"Core consumer price inflation falls for fourth consecutive month"*) received lower ROUGE-1 scores (10.0% / 10.53%) simply because they used different wording or highlighted a different factual angle than the single chosen reference headline. This illustrates why ROUGE measures **lexical overlap** rather than factual accuracy or journalistic quality.
