# Enterprise Knowledge Assistant (RAG Pipeline)

A production-grade Retrieval-Augmented Generation (RAG) assistant designed for enterprise technical teams. This system ingests complex architectural manuals, API references, and SOPs to provide cited, highly accurate technical answers.

## Architecture & Engineering Focus
Unlike basic single-PDF wrappers, this project implements a decoupled enterprise architecture:
* **Strict Offline Ingestion:** Document parsing, embedding, and BM25 indexing are handled in a dedicated offline pipeline to ensure sub-second UI boot times.
* **Hybrid Retrieval:** Combines dense semantic search (HuggingFace BGE) with sparse keyword matching (BM25) to accurately capture exact technical terms and error codes.
* **Cross-Encoder Re-ranking:** Maximizes contextual precision by dynamically re-scoring the retrieved chunks before prompt injection.
* **Dependency Injection:** Core services are cached as singletons and injected into the LLM chains to prevent memory leaks and database locking.
* **Multimodal-Safe Parsing:** Built-in output parsers safely handle multimodal payload blocks from modern LLMs (Gemini 1.5/3.5).
* **Stateful Memory:** Manages continuous conversational context using a rolling window summary manager.

## Tech Stack
* **Framework:** LangChain (LCEL) & Streamlit
* **LLM:** Google Gemini (3.5 Flash)
* **Embeddings:** HuggingFace BGE Large
* **Vector Store:** ChromaDB
* **Keyword Index:** BM25 (Pickle serialized)

## Local Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Add your credentials to a `.env` file:
   `GOOGLE_API_KEY=your_key`
   `LLM_MODEL_NAME=gemini-3.5-flash`
4. Run the offline indexing pipeline: `python -m scripts.ingest`
5. Boot the application: `streamlit run main.py`