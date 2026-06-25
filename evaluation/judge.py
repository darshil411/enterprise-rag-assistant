import os
from typing import Literal
from pydantic import BaseModel, Field
from app.llm.gemini import get_llm
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

class JudgeScore(BaseModel):
    groundedness: int = Field(description="Score 1-5: Is the answer fully supported by the retrieved context?", ge=1, le=5)
    relevance: int = Field(description="Score 1-5: Does the answer directly and fully address the user's question?", ge=1, le=5)
    hallucination_risk: Literal["LOW", "MEDIUM", "HIGH"] = Field(description="Risk level of hallucinated information not present in the context.")
    reasoning: str = Field(description="Brief, one-sentence explanation for the assigned scores.")

JUDGE_PROMPT = PromptTemplate.from_template("""
You are an expert AI evaluator assessing an enterprise RAG system.
Evaluate the following Assistant Answer based on the User Query and Retrieved Context.

User Query: {query}
Retrieved Context: {context}
Assistant Answer: {answer}

Provide your structured evaluation:
""")

def get_resilient_judge():
    primary_llm = get_llm()
    primary_judge = JUDGE_PROMPT | primary_llm.with_structured_output(JudgeScore)

    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        fallback_llm = ChatGroq(model="llama3-70b-8192", api_key=groq_api_key, temperature=0)
        fallback_judge = JUDGE_PROMPT | fallback_llm.with_structured_output(JudgeScore)
        return primary_judge.with_fallbacks([fallback_judge])
    
    return primary_judge

def evaluate_answer(query: str, context: str, answer: str) -> dict:
    """
    Synchronous LLM-as-a-Judge evaluation.
    """
    judge = get_resilient_judge()
    result = judge.invoke({"query": query, "context": context, "answer": answer})
    return result.model_dump()

async def aevaluate_answer(query: str, context: str, answer: str) -> dict:
    """
    Asynchronous LLM-as-a-Judge evaluation with automatic fallback.
    """
    judge = get_resilient_judge()
    result = await judge.ainvoke({"query": query, "context": context, "answer": answer})
    return result.model_dump()
