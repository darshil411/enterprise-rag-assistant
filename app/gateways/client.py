import os
from portkey_ai import createHeaders, PORTKEY_GATEWAY_URL
from langchain_openai import ChatOpenAI
from app.config import settings
from app.utils.logger import logger

def get_gateway_llm(feature: str = "rag") -> ChatOpenAI:
    """
    Returns a Portkey-backed OpenAI-compatible client.
    Uses the saved Portkey Config Slug (pc-...) to manage multi-provider fallbacks.
    """
    headers = createHeaders(
        api_key=settings.PORTKEY_API_KEY,
        config=settings.PORTKEY_CONFIG_SLUG,
        metadata={
            "feature": feature,
            "_user": "enterprise-rag",
            "environment": "production"
        }
    )

    return ChatOpenAI(
        api_key=settings.PORTKEY_API_KEY or "dummy_key",
        base_url=PORTKEY_GATEWAY_URL,
        temperature=0,
        default_headers=headers
    )