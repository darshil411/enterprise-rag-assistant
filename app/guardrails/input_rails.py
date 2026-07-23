import streamlit as st
from langchain_groq import ChatGroq
from nemoguardrails import RailsConfig, LLMRails
from app.config import settings
from app.guardrails.colang_rules import COLANG_CONTENT, YAML_CONTENT, RAIL_INDICATORS
from app.utils.logger import logger

def check_input_length(query: str) -> tuple[bool, str | None]:
    if len(query) > settings.MAX_QUERY_CHAR_LIMIT:
        logger.warning(f"Input Rail Fired: Query Capper Triggered ({len(query)} chars)")
        return True, f"⚠️ **Security Warning**: Your query is too long ({len(query)} chars). Please shorten your message."
    return False, None

@st.cache_resource(show_spinner="Bootstrapping Security Guardrails...")
def get_cached_rails() -> LLMRails | None:
    """
    Build and cache the NeMo LLMRails singleton.
    Loads ONNX embedding models and Guardrail configs ONCE at startup.
    """
    try:
        if not settings.GROQ_API_KEY:
            logger.error("GROQ_API_KEY is missing in settings / .env. Guardrails cannot initialize.")
            return None

        guard_llm = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model="llama-3.1-8b-instant",
            temperature=0
        )
        config = RailsConfig.from_content(
            colang_content=COLANG_CONTENT,
            yaml_content=YAML_CONTENT
        )
        rails = LLMRails(config, llm=guard_llm)
        logger.info("Input Guardrails (NeMo) initialized and cached successfully.")
        return rails
    except Exception as e:
        logger.error(f"Failed to initialize NeMo Input Guardrails: {e}")
        return None

def initialize_input_rails() -> None:
    """
    Startup initializer function called by main.py.
    Pre-warms the cached NeMo Guardrails instance.
    """
    get_cached_rails()

def run_input_guardrails(query: str) -> tuple[bool, str | None]:
    # 1. Length Check (Instant)
    is_capped, cap_response = check_input_length(query)
    if is_capped:
        return True, cap_response

    # 2. Get Pre-Loaded Rails Singleton
    rails = get_cached_rails()

    if rails is None:
        logger.warning("NeMo Guardrails not initialized — skipping input gate.")
        return False, None

    try:
        result = rails.generate(messages=[{"role": "user", "content": query}])
        content = result.get("content", "") if isinstance(result, dict) else str(result)

        fired = any(indicator in content for indicator in RAIL_INDICATORS)
        if fired:
            logger.info(f"Input Guardrail Fired | Query: '{query[:60]}...'")
            return True, content

        logger.info("Input Guardrails Passed.")
        return False, None
    except Exception as e:
        logger.error(f"Error executing input guardrails: {e}")
        return False, None