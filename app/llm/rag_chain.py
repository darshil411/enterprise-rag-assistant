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
    total_start = time.time()

    # ==========================================
    # MEMORY CONTEXT
    # ==========================================
    history = conversation.get_recent_context()
    summary = conversation.get_summary()

    # ==========================================
    # CONDITIONAL QUERY REWRITING
    # ==========================================
    final_query = query
    rewrite_start = time.time()

    if needs_query_rewrite(query):
        rewrite_llm = get_llm()
        rewritten_query = rewrite_query(
            question=query,
            conversation=conversation, 
            llm=rewrite_llm             
        )
        logger.info(f"Query rewritten | Original: {query} | Rewritten: {rewritten_query}")
        final_query = rewritten_query
        
    rewrite_time = time.time() - rewrite_start
    logger.info(f"Query rewriting step took {rewrite_time:.3f} sec")

    # ==========================================
    # HYBRID RETRIEVAL
    # ==========================================
    retrieval_start = time.time()
    retrieved_docs = retrieval_service.hybrid_retriever.invoke(final_query)
    retrieval_time = time.time() - retrieval_start

    logger.info(f"Retrieval completed in {retrieval_time:.3f} sec. Retrieved {len(retrieved_docs)} docs.")

    # ==========================================
    # RERANKING
    # ==========================================
    rerank_start = time.time()
    reranked_docs = rerank_documents(
        query=final_query,
        documents=retrieved_docs,
        top_k=5
    )
    rerank_time = time.time() - rerank_start
    logger.info(f"Reranking completed in {rerank_time:.3f} sec. Reranked to {len(reranked_docs)} docs.")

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
    
    total_prep_time = time.time() - total_start
    logger.info(f"Total RAG preparation time: {total_prep_time:.3f} sec")

    return {
        "prompt": prompt,
        "sources": sources
    }