import time

from app.utils.logger import logger

from app.reranking.reranker import (
    rerank_documents
)
from app.prompts.rag_prompt import (
    RAG_PROMPT
)
from app.llm.gemini import (
    get_llm
)
from app.query_rewriting.query_classifier import (
    needs_query_rewrite
)
from app.query_rewriting.rewrite import (
    rewrite_query
)

def format_context(documents):
    formatted_chunks = []
    for doc in documents:
        source = doc.metadata.get("source_file", "unknown")
        page = doc.metadata.get("page", "N/A")
        chunk_text = f"\nSource: {source}\nPage: {page}\nContent:\n{doc.page_content}\n"
        formatted_chunks.append(chunk_text)
    return "\n\n".join(formatted_chunks)


def ask_question(query, conversation, retrieval_service):
    logger.info(f"New query received: {query}")

    # ==========================================
    # MEMORY CONTEXT
    # ==========================================
    history = conversation.get_recent_context()
    summary = conversation.get_summary()

    # ==========================================
    # CONDITIONAL QUERY REWRITING
    # ==========================================
    final_query = query

    if needs_query_rewrite(query):
        # 1. Instantiate the LLM to pass to the rewriter
        rewrite_llm = get_llm()
        
        # 2. Call rewrite_query with the EXACT parameters it expects in rewrite.py
        rewritten_query = rewrite_query(
            question=query,
            conversation=conversation, 
            llm=rewrite_llm             
        )

        logger.info(f"Query rewritten | Original: {query} | Rewritten: {rewritten_query}")
        final_query = rewritten_query

    # ==========================================
    # HYBRID RETRIEVAL
    # ==========================================
    retrieval_start = time.time()
    retrieved_docs = retrieval_service.hybrid_retriever.invoke(final_query)
    retrieval_time = time.time() - retrieval_start

    logger.info(f"Retrieval completed in {retrieval_time:.2f} sec")
    logger.info(f"Retrieved {len(retrieved_docs)} documents from hybrid retriever")

    # ==========================================
    # RERANKING
    # ==========================================
    reranked_docs = rerank_documents(
        query=final_query,
        documents=retrieved_docs,
        top_k=5
    )
    logger.info(f"Reranked to {len(reranked_docs)} documents")

    # ==========================================
    # CONTEXT FORMATTING
    # ==========================================
    context = format_context(reranked_docs)

    # ==========================================
    # PROMPT CREATION
    # ==========================================
    prompt = RAG_PROMPT.format(
        context=context,
        question=query,
        history=history,
        summary=summary
    )

    # ==========================================
    # LLM RESPONSE
    # ==========================================
    llm = get_llm()

    try:
        response = llm.invoke(prompt)
    except Exception as e:
        logger.error(f"LLM generation failed: {str(e)}")
        return {
            "answer": "An error occurred while generating the response.",
            "sources": []
        }

    # ==========================================
    # SOURCE EXTRACTION
    # ==========================================
    sources = []
    for doc in reranked_docs:
        source_info = {
            "source_file": doc.metadata.get("source_file", "unknown"),
            "page": doc.metadata.get("page", "N/A")
        }
        if source_info not in sources:
            sources.append(source_info)

    logger.info(f"Sources used: {sources}")

    # ==========================================
    # FINAL RESPONSE PARSING (Multimodal Safe)
    # ==========================================
    raw_content = response.content
    final_text = ""

    if isinstance(raw_content, str):
        final_text = raw_content
    elif isinstance(raw_content, list):
        for block in raw_content:
            if isinstance(block, dict) and "text" in block:
                final_text += block["text"]
    else:
        final_text = str(raw_content)

    return {
        "answer": final_text,
        "sources": sources
    }