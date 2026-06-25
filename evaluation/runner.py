import json
import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type
from httpx import HTTPStatusError

load_dotenv()

from app.retrieval.retrieval_service import RetrievalService
from app.reranking.reranker import rerank_documents
from app.prompts.rag_prompt import RAG_PROMPT
from app.llm.rag_chain import format_context
from app.llm.gemini import get_llm
from langchain_groq import ChatGroq
from evaluation.retrieval_eval import calculate_mrr, calculate_precision_at_k, calculate_recall_at_k
from evaluation.judge import aevaluate_answer

DATASET_PATH = Path(__file__).parent / "benchmark_dataset.json"
CACHE_PATH = Path(__file__).parent / "evaluation_results.json"

def load_cache():
    if CACHE_PATH.exists() and os.path.getsize(CACHE_PATH) > 0:
        try:
            with open(CACHE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            return {}
    return {}

def save_cache(cache):
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=4)

def run_retrieval_evaluation():
    """Fast, zero-cost pipeline evaluating only retrieval metrics."""
    with open(DATASET_PATH, "r") as f:
        dataset = json.load(f)
        
    retrieval_service = RetrievalService()
    total_items = len(dataset)
    
    for i, item in enumerate(dataset):
        query = item["query"]
        expected_source = item["expected_source_file"]
        
        try:
            retrieved_docs = retrieval_service.hybrid_retriever.invoke(query)
            retrieved_sources = [doc.metadata.get("source_file", "unknown") for doc in retrieved_docs]
            
            mrr = calculate_mrr(retrieved_sources, expected_source)
            precision = calculate_precision_at_k(retrieved_sources, expected_source, k=5)
            recall = calculate_recall_at_k(retrieved_sources, expected_source, k=5)
            
            result_dict = {
                "query": query,
                "expected_source": expected_source,
                "mrr": mrr,
                "precision_at_5": precision,
                "recall_at_5": recall,
            }
        except Exception as e:
            result_dict = {
                "query": query,
                "expected_source": expected_source,
                "mrr": 0,
                "precision_at_5": 0,
                "recall_at_5": 0,
                "error": str(e)
            }
        yield (i + 1, total_items, result_dict)

@retry(
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((HTTPStatusError, Exception)),
    reraise=True
)
async def async_llm_generation(llm, prompt):
    return await llm.ainvoke(prompt)

@retry(
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((HTTPStatusError, Exception)),
    reraise=True
)
async def async_evaluate_answer(query, context, answer):
    return await aevaluate_answer(query, context, answer)

def get_resilient_llm():
    primary_llm = get_llm()
    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        fallback_llm = ChatGroq(model="llama3-70b-8192", api_key=groq_api_key, temperature=0)
        return primary_llm.with_fallbacks([fallback_llm])
    return primary_llm

async def evaluate_single_query(item, retrieval_service, llm, cache):
    query = item["query"]
    expected_source = item["expected_source_file"]
    
    # 1. Safely check cache
    if query in cache and cache[query].get("judge_hallucination_risk") not in [None, "ERROR"]:
        return query, cache[query]
    
    try:
        # Retrieval
        retrieved_docs = retrieval_service.hybrid_retriever.invoke(query)
        retrieved_sources = [doc.metadata.get("source_file", "unknown") for doc in retrieved_docs]
        
        mrr = calculate_mrr(retrieved_sources, expected_source)
        precision = calculate_precision_at_k(retrieved_sources, expected_source, k=5)
        recall = calculate_recall_at_k(retrieved_sources, expected_source, k=5)
        
        # Reranking & Context Formatting
        reranked_docs = rerank_documents(query, retrieved_docs, top_k=5)
        context = format_context(reranked_docs)
        
        # Async Generation
        prompt = RAG_PROMPT.format(context=context, question=query, history="", summary="")
        response = await async_llm_generation(llm, prompt)
        
        raw_content = response.content
        answer = ""
        if isinstance(raw_content, str):
            answer = raw_content
        elif isinstance(raw_content, list):
            for block in raw_content:
                if isinstance(block, dict) and "text" in block:
                    answer += block["text"]
        else:
            answer = str(raw_content)
            
        # Async Judge
        judge_result = await async_evaluate_answer(query, context, answer)
        
        result_dict = {
            "query": query,
            "expected_source": expected_source,
            "mrr": mrr,
            "precision_at_5": precision,
            "recall_at_5": recall,
            "answer": answer,
            "judge_groundedness": judge_result.get("groundedness"),
            "judge_relevance": judge_result.get("relevance"),
            "judge_hallucination_risk": judge_result.get("hallucination_risk"),
            "judge_reasoning": judge_result.get("reasoning")
        }
        return query, result_dict
        
    except Exception as e:
        result_dict = {
            "query": query,
            "expected_source": expected_source,
            "mrr": 0,
            "precision_at_5": 0,
            "recall_at_5": 0,
            "answer": f"Error: {str(e)}",
            "judge_groundedness": None,
            "judge_relevance": None,
            "judge_hallucination_risk": "ERROR",
            "judge_reasoning": "Failed due to API or processing error."
        }
        return query, result_dict

def run_full_evaluation():
    """Async batch execution wrapped in a synchronous generator for UI streaming."""
    with open(DATASET_PATH, "r") as f:
        dataset = json.load(f)
        
    retrieval_service = RetrievalService()
    llm = get_resilient_llm()
    cache = load_cache()
    
    total_items = len(dataset)
    batch_size = 5
    current_idx = 0
    
    for start_idx in range(0, total_items, batch_size):
        batch = dataset[start_idx:start_idx + batch_size]
        
        async def process_batch():
            tasks = [evaluate_single_query(item, retrieval_service, llm, cache) for item in batch]
            return await asyncio.gather(*tasks)
            
        try:
            results = asyncio.run(process_batch())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            results = loop.run_until_complete(process_batch())
            
        for query, result_dict in results:
            cache[query] = result_dict
            current_idx += 1
            yield (current_idx, total_items, result_dict)
            
        save_cache(cache)
