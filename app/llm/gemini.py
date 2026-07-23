from app.gateways.client import get_gateway_llm

def get_llm():
    """
    Returns Portkey-proxied ChatOpenAI model instance.
    Replaces direct LLM calls with the central resilient gateway.
    """
    return get_gateway_llm(feature="rag-chat")