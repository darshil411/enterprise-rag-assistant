from typing import Literal
from pydantic import BaseModel, Field
from app.llm.gemini import get_llm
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

def evaluate_answer(query: str, context: str, answer: str) -> dict:
    """
    Runs the LLM-as-a-Judge and returns a dictionary of the structured output.
    """
    llm = get_llm()
    structured_llm = llm.with_structured_output(JudgeScore)
    
    prompt = JUDGE_PROMPT.format(query=query, context=context, answer=answer)
    result = structured_llm.invoke(prompt)
    
    return result.model_dump()
