import json
import time
from pathlib import Path

from app.retrieval.retrieval_service import RetrievalService
from app.reranking.reranker import rerank_documents
from app.llm.rag_chain import format_context, RAG_PROMPT
from app.llm.gemini import get_llm
from evaluation.retrieval_eval import calculate_mrr, calculate_precision_at_k, calculate_recall_at_k
from evaluation.judge import evaluate_answer

DATASET_PATH = Path(__file__).parent / "benchmark_dataset.json"

def run_evaluation():
    print("Loading benchmark dataset...")
    with open(DATASET_PATH, "r") as f:
        dataset = json.load(f)
        
    print("Initializing RetrievalService...")
    retrieval_service = RetrievalService()
    llm = get_llm()
    
    total_items = len(dataset)
    for i, item in enumerate(dataset):
        query = item["query"]
        expected_source = item["expected_source_file"]
        print(f"Evaluating ({i+1}/{total_items}): {query}")
        
        try:
            # 1. Retrieval
            retrieved_docs = retrieval_service.hybrid_retriever.invoke(query)
            
            # Calculate retrieval metrics based on top 5 retrieved
            retrieved_sources = [doc.metadata.get("source_file", "unknown") for doc in retrieved_docs]
            
            mrr = calculate_mrr(retrieved_sources, expected_source)
            precision = calculate_precision_at_k(retrieved_sources, expected_source, k=5)
            recall = calculate_recall_at_k(retrieved_sources, expected_source, k=5)
            
            # 2. Reranking & Context Formatting (simulating the chat loop)
            reranked_docs = rerank_documents(query, retrieved_docs, top_k=5)
            context = format_context(reranked_docs)
            
            # 3. Generation
            prompt = RAG_PROMPT.format(
                context=context,
                question=query,
                history="",
                summary=""
            )
            response = llm.invoke(prompt)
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
                
            # 4. LLM-as-a-Judge
            judge_result = evaluate_answer(query, context, answer)
            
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
            
        except Exception as e:
            print(f"Error evaluating '{query}': {str(e)}")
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
                "judge_reasoning": "Failed to evaluate due to API or processing error."
            }
            
        yield (i + 1, total_items, result_dict)
        
        # Rate limit safeguard
        if i < total_items - 1:
            time.sleep(2.0)
