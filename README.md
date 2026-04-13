# Multi-Task Semantic Role Labeling (SRL) via Transformer and Agentic Architectures

> **"Who did what to whom, where, and when?"** — the core question Semantic Role Labeling answers.

---

## 📌 Overview

This project explores the **Shared Knowledge Hypothesis**: that an AI model's semantic understanding (SRL) significantly improves when it is simultaneously trained on syntax (POS tagging) and entities (NER) through a **Multi-Task Learning (MTL)** framework.

A comprehensive comparison is conducted across five architectures — from traditional sequential models to generative LLMs to a proposed multi-agent agentic pipeline.

| Detail | Info |
|---|---|
| **Author** | Ishan Srivastava |
| **Program** | B.Tech Data Science & Artificial Intelligence, Year 3 |
| **Institution** | Indian Institute of Information Technology (IIIT) Dharwad |
| **Supervisor** | Prof. Krishnendu Ghosh |

---

## 📚 Dataset Recognition
 
### Data Source & Acknowledgement
 
This project utilizes the **Universal Propositions (UP) English Web Treebank (EWT)** — a gold-standard corpus derived from diverse web genres including weblogs, newsgroups, emails, reviews, and Q&A.
 
| Layer | Source | Quality |
|---|---|---|
| SRL Annotations | UP-EWT v1.0 (Akbik et al., 2015) | Gold |
| POS Tags (UPOS) | UP-EWT v1.0 (Akbik et al., 2015) | Gold |
| NER Labels | Self-generated via `en_core_web_trf` | Silver |
 
- **Primary Corpus:** Dependency-based SRL and Universal POS tags sourced from [UP-EWT v1.0](https://github.com/UniversalPropositions/UP-1.0), providing high-quality, linguistically grounded annotations across multiple web domains.
 
- **Custom Enhancements (Silver Labels):** The NER layer was self-generated for this project using a Transformer-based spaCy pipeline (`en_core_web_trf`), producing "Silver" NER annotations to enable the construction of our unified Multi-Task Learning (MTL) dataset.
 
> We express our gratitude to the **Universal Dependencies** and **Universal Propositions** contributors for providing the foundational open-source linguistic resources that made this research possible.
 
### Citation
 
```bibtex
@inproceedings{akbik2015generating,
  title     = {Generating High Quality Proposition Banks for Multilingual Semantic Role Labeling},
  author    = {Akbik, Alan and Chiticariu, Laura and Danilevsky, Marina and
               Li, Yunyao and Vaithyanathan, Shivakumar and Zhu, Huaiyu},
  booktitle = {Proceedings of ACL},
  year      = {2015}
}
```

## 🗃️ Dataset Engineering

Building a unified dataset for a three-task architecture required significant data engineering to bridge annotation format gaps.

### Span-based → Dependency-based Shift
Standard SRL datasets (e.g., CoNLL-2005) use rigid span-based annotations. This project pivots to a **dependency-based approach** using the **UP-EWT (Universal Propositions – English Web Treebank)** corpus, enabling the model to capture deeper, non-projective syntactic relations.

### "Silver Labeling" Pipeline
UP-EWT provides high-quality SRL and POS tags but lacks Named Entity annotations. A Transformer-based spaCy model (`en_core_web_trf`) was used to generate **Silver NER Labels** across the full corpus, enabling training of the NER head.

### Custom `.toon` Format
To feed three independent target arrays into a RoBERTa tokenizer without dimension mismatches, data was re-engineered into a custom horizontal `.toon` format. A PyTorch `Dataset` class was implemented using the **`-100` ignore index trick** to correctly align sub-word tokens with their parent word-level tags.

---

## 🏛️ Architecture: The Five Pillars

### 1. 🔁 Baseline — BiLSTM (Single-Task)
A traditional Recurrent Neural Network for sequence memory and token tagging. Used to establish a performance baseline.

### 2. ✍️ Generative Baseline — FLAN-T5 Base (Seq2Seq)
SRL reframed as an **instruction-tuned generative task**: `flan-t5-base` is prompted to output semantic roles in a structured text format, evaluating the viability of generative LLMs for strict information extraction.

### 3. 🤖 Intermediate — RoBERTa (Single-Task)
`roberta-base` fine-tuned exclusively on **43 PropBank SRL classes** via token classification. Serves as a strong encoder-only baseline.

### 4. 🐍 Proposed Model — MTL RoBERTa ("Three-Headed Hydra")
A custom PyTorch multi-task architecture. A **single shared RoBERTa encoder** branches into three independent linear classification heads:

```
                  ┌─────────────────────────┐
                  │   Shared RoBERTa Encoder │
                  └──────────┬──────────────┘
               ┌─────────────┼─────────────┐
               ▼             ▼             ▼
          SRL Head       POS Head      NER Head
       (43 classes)    (POS tags)    (NER tags)
```

The **joint loss function** backpropagates errors from POS and NER into the shared linguistic space, effectively regularizing the primary SRL head.

### 5. 🧠 Future Proof-of-Concept — LangGraph Agents ("The Thinker")
A proposed **multi-agent workflow** bridging neural extraction with symbolic reasoning:
- **Extractor Agent** — proposes semantic roles
- **Critic Agent** — validates them against the official PropBank XML ruleset to eliminate hallucinations

---

## 📊 Experimental Results

The MTL framework yields a **+1.86% absolute F1 improvement** over the single-task Transformer baseline and outperforms all other approaches.

| Model | SRL F1 (Micro) | POS Accuracy | NER F1 |
|---|---|---|---|
| BiLSTM (Baseline) | 78.20% | — | — |
| FLAN-T5 Base | *70.00%* | — | — |
| RoBERTa Single-Task | 84.39% | — | — |
| **MTL RoBERTa (Ours)** | **86.25%** | **95.99%** | **82.25%** |

> **Note:** FLAN-T5 metrics to be updated in the final report based on exact evaluation logs. The 82.25% NER score reflects performance on AI-generated "Silver" labels, demonstrating that the shared encoder successfully learns robust entity-aware features.

---

## 🔭 Future Work

- **Graph Neural Networks (GNNs):** Implementing Syntax-Aware GNNs directly on dependency trees to replace standard linear classification heads.
- **Agentic Refinement:** Fully deploying the LangGraph Critic-Loop pipeline for production-grade, zero-hallucination semantic extraction.
- **Cross-Lingual Transfer:** Swapping `roberta-base` for `xlm-roberta-base` to achieve zero-shot SRL tagging in Indian languages.

---

## 📁 Repository Structure

```


---

## 🛠️ Tech Stack

`PyTorch` · `HuggingFace Transformers` · `RoBERTa` · `FLAN-T5` · `spaCy` · `LangGraph` · `UP-EWT` · `PropBank`

