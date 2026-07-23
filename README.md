# 🛡️ Enterprise Knowledge Assistant & Production RAG Pipeline

<div align="center">

### Production-ready Retrieval-Augmented Generation (RAG) System for Enterprise Knowledge Bases

*A modular, security-first RAG pipeline built for technical documentation, SOPs, architecture guides, internal knowledge bases, troubleshooting manuals, and enterprise support workflows.*

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-LCEL-success?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-5E4AE3?style=for-the-badge)
![BM25](https://img.shields.io/badge/Retrieval-BM25-orange?style=for-the-badge)
![Portkey](https://img.shields.io/badge/LLM-Portkey-blue?style=for-the-badge)
![NeMo Guardrails](https://img.shields.io/badge/Security-NeMo_Guardrails-76B900?style=for-the-badge)

</div>

---

# 📖 Overview

Modern enterprise documentation is scattered across PDFs, Word documents, presentations, HTML pages, and internal guides. Traditional keyword search often fails to understand user intent, while standalone LLMs lack access to proprietary organizational knowledge and may hallucinate when answering technical questions.

This project addresses those challenges by implementing a **production-inspired Retrieval-Augmented Generation (RAG) pipeline** that combines hybrid retrieval, conversational memory, multi-provider LLM routing, layered security guardrails, and automated evaluation into a single modular system.

Rather than relying solely on semantic search or a single LLM provider, the system combines multiple retrieval strategies, reranks retrieved context for precision, rewrites ambiguous queries using conversation history, and routes requests through a resilient LLM gateway before validating the generated response.

The result is an architecture that prioritizes **retrieval quality, reliability, explainability, and maintainability** while remaining modular enough for future extensions.

---

# ✨ Key Capabilities

| Capability | Description |
|------------|-------------|
| 📄 Multi-format Ingestion | Supports PDF, DOCX, PPTX and HTML documents through a unified ingestion pipeline. |
| 🔁 Incremental Indexing | Uses MD5-based hashing to detect modified documents and skip unnecessary re-indexing. |
| 🔍 Hybrid Retrieval | Combines semantic vector search with lexical BM25 retrieval for balanced search quality. |
| 🎯 Cross-Encoder Reranking | Reorders retrieved chunks using sentence-pair relevance scoring before generation. |
| 💬 Conversational Memory | Maintains recent dialogue alongside rolling summaries for long conversations. |
| 🔄 Query Rewriting | Converts ambiguous follow-up questions into standalone queries before retrieval. |
| 🌐 Multi-LLM Routing | Uses Portkey Gateway for centralized routing and provider fallback. |
| 🛡️ Two-Layer Guardrails | Protects both input and generated output using security validation. |
| 📊 Evaluation Dashboard | Measures retrieval quality, latency, and generation performance. |

---

# 🏗️ System Architecture

```text
                                        Enterprise Knowledge Assistant

                                   ┌────────────────────────────────────┐
                                   │     Enterprise Documents           │
                                   │ PDF • DOCX • PPTX • HTML           │
                                   └────────────────┬───────────────────┘
                                                    │
                                                    ▼
                        ┌─────────────────────────────────────────────────────┐
                        │            Offline Ingestion Pipeline               │
                        │ Loader → MD5 Ledger → Chunking → Embeddings → BM25 │
                        └────────────────┬────────────────────────────────────┘
                                         │
                                         ▼
                    ┌─────────────────────────────────────────────────────┐
                    │            ChromaDB + BM25 Indexes                  │
                    └────────────────┬────────────────────────────────────┘
                                     │
───────────────────────────────────── Runtime ─────────────────────────────────────
                                     │
                                     ▼
                           User Question
                                     │
                                     ▼
                 ┌─────────────────────────────────────────┐
                 │      Input Security Guardrails          │
                 │ Character Limits + NeMo Validation      │
                 └────────────────┬────────────────────────┘
                                  │
                                  ▼
              ┌──────────────────────────────────────────────┐
              │ Query Rewriting & Conversation Memory         │
              │ Standalone Query Generation                   │
              └────────────────┬──────────────────────────────┘
                               │
                               ▼
           ┌────────────────────────────────────────────────────┐
           │              Hybrid Retrieval Engine               │
           │ Dense Search + BM25 → Ensemble → Cross Encoder     │
           └────────────────┬───────────────────────────────────┘
                            │
                            ▼
          ┌─────────────────────────────────────────────────────┐
          │            Multi-Provider LLM Gateway               │
          │ Gemini → Groq → Cerebras → OpenRouter              │
          └────────────────┬────────────────────────────────────┘
                           │
                           ▼
            ┌───────────────────────────────────────────┐
            │     Output Validation & Redaction         │
            └────────────────┬──────────────────────────┘
                             │
                             ▼
                    Streamed Answer + Sources
```

---

# 🔄 End-to-End Query Lifecycle

Every user request follows a structured pipeline designed to maximize retrieval quality while minimizing latency and unnecessary LLM usage.

### Step 1 — Secure Input Validation

Incoming queries first pass through lightweight validation before any retrieval begins.

This stage immediately rejects excessively large requests and uses **NeMo Guardrails** to detect prompt injection attempts, jailbreaks, or unrelated conversations. Blocking invalid requests early avoids unnecessary embedding generation, retrieval, and LLM inference.

---

### Step 2 — Conversation Understanding

Not every user asks complete questions.

Follow-up prompts such as:

> *"Can you explain that?"*

lack sufficient context for retrieval.

Instead of directly searching the vector database, the system checks whether the query depends on previous conversation history. If ambiguity is detected, it combines the latest dialogue history and rolling summary to rewrite the request into a standalone query.

For example:

```
Original:
Can you explain that further?

↓

Rewritten:
Explain how the hybrid retrieval pipeline combines BM25
and semantic search in this system.
```

This significantly improves retrieval quality during multi-turn conversations.

---

### Step 3 — Hybrid Retrieval

The rewritten query is searched using **two independent retrieval strategies**.

| Retriever | Strength |
|-----------|----------|
| Dense Search | Captures semantic meaning and intent. |
| BM25 Search | Preserves exact keyword, identifier and error-code matching. |

Dense retrieval excels at understanding concepts, while lexical retrieval performs better for precise identifiers such as API names, class names, version numbers, and error messages.

Instead of choosing one over the other, the system combines both using LangChain's **EnsembleRetriever** with weighted retrieval:

- **0.7 Dense Retrieval**
- **0.3 BM25 Retrieval**

This balances semantic understanding with lexical precision.

---

### Step 4 — Cross-Encoder Reranking

Initial retrieval intentionally favors recall over precision.

The retrieved candidates are therefore passed through a **Cross-Encoder (MS MARCO MiniLM)** which evaluates each *(query, document)* pair together rather than independently.

Unlike embedding similarity, the reranker understands fine-grained relationships between the query and retrieved chunks, producing a much higher quality Top-K context before generation.

---

# 🧩 Core System Components

## 📄 Omni-Format Incremental Ingestion

The ingestion pipeline is completely separated from runtime inference.

Documents are processed offline, converted into normalized LangChain documents, enriched with metadata, embedded, and indexed before the application starts serving users.

Key design decisions include:

- Unified loader supporting **PDF, DOCX, PPTX and HTML**
- MD5 ledger preventing duplicate indexing
- Token-aware chunking using **RecursiveCharacterTextSplitter**
- Persistent ChromaDB storage
- Serialized BM25 index for instant startup
- Rich metadata stored alongside every chunk for citation and traceability

Because the BM25 index is serialized after ingestion, runtime startup avoids rebuilding lexical indexes, reducing initialization overhead.

---

## 🔍 Hybrid Retrieval Engine

Instead of relying entirely on vector similarity, retrieval is intentionally designed as a **hybrid search system**.

Semantic embeddings understand meaning but may overlook exact identifiers.

BM25 excels at matching:

- API endpoints
- Version numbers
- Stack traces
- Error codes
- Class names
- Configuration keys

Combining both retrieval strategies produces significantly more robust search behavior across diverse enterprise documentation.

---

## 🧠 Conversational Memory & Query Rewriting

Enterprise conversations are rarely isolated to a single question. Users often ask follow-up questions that depend on previous responses, making standalone retrieval insufficient.

To address this, the system maintains contextual awareness through a lightweight conversation manager.

### Rolling Conversation Memory

Rather than sending the entire chat history to the LLM every time, the system maintains:

- Recent conversation window
- Rolling conversation summary
- Previous user and assistant turns

This approach preserves long-term context while keeping token usage predictable and minimizing latency.

### Intelligent Query Rewriting

When a follow-up query contains ambiguous references such as:

- *it*
- *they*
- *this issue*
- *that process*

the rewriting pipeline transforms it into a standalone query using conversation history.

This improves retrieval accuracy without modifying the original user intent.

---

# 🌐 Multi-Provider LLM Gateway

Instead of tightly coupling the application to a single model provider, the system routes requests through **Portkey AI**, providing a unified interface for multiple LLMs.

## Why use an LLM Gateway?

Production systems should tolerate provider outages, rate limits, and model availability changes without requiring application-level changes.

Portkey enables:

- Centralized routing
- Provider abstraction
- Retry handling
- Failover support
- Unified request logging
- Simplified API management

### Provider Fallback Chain

```text
Gemini 2.5 Flash
        │
        ▼
Groq Llama 3.3
        │
        ▼
Cerebras Llama 3.3
        │
        ▼
OpenRouter Models
```

If the preferred provider becomes unavailable, requests automatically continue through the configured fallback chain without interrupting the user experience.

---

# 🛡️ Two-Tier Security Guardrails

Security is integrated into both ends of the generation pipeline rather than being treated as a post-processing step.

## Layer 1 — Input Protection

Before retrieval begins, every incoming request passes through two validation stages.

### Character Cap

Large malicious prompts can unnecessarily increase computation and cost.

Requests exceeding the configured character threshold are rejected immediately.

### NeMo Guardrails

NVIDIA NeMo Guardrails validates user intent before retrieval.

It helps detect:

- Prompt injection attempts
- Jailbreak prompts
- Off-topic conversations
- Unsafe instructions

Blocking these requests before vector retrieval prevents wasted retrieval operations and LLM inference.

---

## Layer 2 — Output Protection

After generation, responses are validated before reaching the user.

Output validation performs:

- API key masking
- Email redaction
- JWT detection
- Credential scrubbing
- Prompt leakage detection
- Groundedness verification

This additional layer reduces the chance of exposing sensitive information or hallucinated responses.

---

# 📊 Evaluation Dashboard

The project includes a dedicated developer dashboard for evaluating both retrieval quality and generation quality.

Instead of relying solely on subjective testing, the system provides measurable performance metrics.

## Retrieval Metrics

The retrieval pipeline can be evaluated using benchmark datasets to calculate:

| Metric | Purpose |
|---------|----------|
| Recall@K | Measures how many relevant documents are retrieved. |
| Precision@K | Measures retrieval precision within the Top-K results. |
| Mean Reciprocal Rank (MRR) | Evaluates how early the correct document appears. |

These metrics help validate retrieval improvements before modifying generation prompts.

---

## LLM-as-a-Judge

Generated answers can also be evaluated automatically.

The evaluation pipeline scores responses across dimensions such as:

- Groundedness
- Relevance
- Hallucination Risk

This provides a repeatable framework for comparing prompt changes, retrieval strategies, or different LLM providers.

---

## Latency Analytics

Application logs are parsed to visualize:

- Retrieval latency
- Generation latency
- Historical response trends

These insights help identify bottlenecks during optimization.

---

# 🛠️ Technology Stack

| Layer | Technologies |
|--------|--------------|
| **Frontend** | Streamlit |
| **Language** | Python 3.11 |
| **Framework** | LangChain Core, LangChain Community, LCEL |
| **LLM Gateway** | Portkey AI |
| **LLM Providers** | Google Gemini, Groq, Cerebras, OpenRouter |
| **Embeddings** | BAAI BGE Models |
| **Vector Database** | ChromaDB |
| **Sparse Retrieval** | Rank-BM25 |
| **Reranker** | Cross Encoder (MS MARCO MiniLM) |
| **Security** | NVIDIA NeMo Guardrails, Colang |
| **Evaluation** | Ragas, DeepEval, Pandas, PyTest |

---

# 📂 Project Structure

```text
rag-2/
│
├── app/
│   ├── config/              # Application settings
│   ├── gateways/            # Portkey gateway configuration
│   ├── guardrails/          # Input & output security
│   ├── ingestion/           # Document loading & indexing
│   ├── llm/                 # RAG chains & LLM factory
│   ├── memory/              # Conversation manager
│   ├── query_rewriting/     # Standalone query generation
│   ├── reranking/           # Cross-encoder reranker
│   ├── retrieval/           # Hybrid retrieval engine
│   └── utils/               # Utility modules
│
├── chroma_db/               # Persistent vector database
├── evaluation/              # Evaluation scripts
├── pages/                   # Streamlit dashboard pages
├── scripts/                 # Offline ingestion scripts
├── main.py                  # Streamlit entry point
└── requirements.txt
```

---

# 🚀 Quick Start

## 1. Clone the Repository

```bash
git clone https://github.com/your-username/enterprise-rag.git
cd enterprise-rag
```

## 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS

```bash
source .venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Run Offline Ingestion

Build the vector database and BM25 index before launching the application.

```bash
python -m scripts.ingest
```

---

## 5. Launch the Application

Windows

```powershell
$env:PYTHONPATH="."
streamlit run main.py
```

Linux / macOS

```bash
PYTHONPATH=. streamlit run main.py
```

---

# 🧪 Running Evaluations

The evaluation dashboard is available directly within the Streamlit interface.

It provides two evaluation modes:

### Retrieval Evaluation

Computes retrieval-only metrics without invoking an LLM.

- Recall@K
- Precision@K
- Mean Reciprocal Rank

### Full Generative Evaluation

Runs the complete RAG pipeline and evaluates generated responses using LLM-as-a-Judge scoring.

This enables systematic comparison of retrieval strategies, prompt updates, reranking improvements, and model configurations.

---

# 💡 Design Principles

The architecture emphasizes practical engineering decisions over unnecessary complexity.

- Modular components with clear responsibilities
- Offline indexing for faster runtime performance
- Hybrid retrieval to improve search robustness
- Provider-agnostic LLM integration
- Layered security before and after generation
- Persistent storage to minimize startup cost
- Evaluation-driven iteration rather than subjective testing

Together, these components form a production-inspired RAG system that demonstrates how modern enterprise assistants can balance **retrieval quality**, **security**, **scalability**, and **maintainability** within a modular architecture.
