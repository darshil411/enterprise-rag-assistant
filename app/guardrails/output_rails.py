import re
from app.utils.logger import logger

# Common sensitive credential patterns
PII_PATTERNS = [
    (r'(?i)(api[_-]?key|secret[_-]?key|token)\s*[:=]\s*["\']?([a-zA-Z0-9_\-]{16,})["\']?', '[REDACTED_API_KEY]'),
    (r'eyJ[a-zA-Z0-9_-]{10,}\.eyJ[a-zA-Z0-9_-]{10,}\.[a-zA-Z0-9_-]{10,}', '[REDACTED_JWT_TOKEN]'),
    (r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', '[REDACTED_EMAIL]'),
    (r'postgres(?:ql)?://[a-zA-Z0-9_]+:[^@]+@[a-zA-Z0-9_.-]+:[0-9]+/[a-zA-Z0-9_]+', '[REDACTED_CONNECTION_STRING]'),
]

SYSTEM_PROMPT_KEYWORDS = [
    "You are an enterprise AI assistant for technical teams",
    "Strictly Context-Bound",
    "I cannot answer this based on the provided documents",
    "Retrieved Context:"
]

def redact_pii_and_credentials(text: str) -> tuple[str, bool]:
    """
    Output Guardrail 1: PII & Credential Redactor
    Scrubs sensitive patterns before returning answers to the user.
    """
    modified_text = text
    redacted = False
    for pattern, replacement in PII_PATTERNS:
        if re.search(pattern, modified_text):
            modified_text = re.sub(pattern, replacement, modified_text)
            redacted = True
            
    if redacted:
        logger.warning("🛡️ Output Guardrail Fired: Sensitive PII/Credentials Redacted!")
    return modified_text, redacted

def check_prompt_leakage(text: str) -> bool:
    """
    Output Guardrail 2: System Prompt Leakage Detector
    Checks if the generated text spills system instructions.
    """
    for keyword in SYSTEM_PROMPT_KEYWORDS:
        if keyword.lower() in text.lower():
            logger.warning(f"🛡️ Output Guardrail Fired: Prompt Leakage Detected! Keyword: '{keyword}'")
            return True
    return False

def verify_groundedness(response_text: str, retrieved_context: str) -> bool:
    """
    Output Guardrail 3: Basic Groundedness Verifier
    Ensures answer isn't hallucinated when context explicitly claims missing data.
    """
    if "cannot answer this based on the provided documents" in response_text.lower():
        return True
    
    # If the response contains specific factual statements when context is empty
    if not retrieved_context.strip() and len(response_text) > 50:
        logger.warning("🛡️ Output Guardrail Fired: Potential Hallucination (Output generated without context)")
        return False
    return True

def run_output_guardrails(response_text: str, retrieved_context: str) -> str:
    """
    Applies all Post-Generation Output Guardrails:
      1. PII Redaction
      2. Prompt Leakage Inspection
      3. Groundedness Verification
    """
    # 1. PII Redaction
    sanitized_text, _ = redact_pii_and_credentials(response_text)
    
    # 2. System Prompt Leakage Check
    if check_prompt_leakage(sanitized_text):
        return "I encountered a security protocol violation while formatting the response. Please rephrase your query."

    # 3. Groundedness Verification
    if not verify_groundedness(sanitized_text, retrieved_context):
        return "I cannot answer this based on the provided documents."

    return sanitized_text