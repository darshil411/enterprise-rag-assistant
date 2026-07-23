import sys
import os
import warnings
from pathlib import Path

# Fix Windows Terminal Encoding for Emojis
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass
    
# ==========================================
# 1. SET PROJECT ROOT & SYSTEM PATH FIRST
# ==========================================
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ==========================================
# 2. ENVIRONMENT & WARNINGS SETUP
# ==========================================
warnings.filterwarnings("ignore", message=".*__path__.*", category=UserWarning)
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dotenv import load_dotenv
load_dotenv()

# ==========================================
# 3. STREAMLIT & APP IMPORTS
# ==========================================
import streamlit as st
import time

from app.guardrails.input_rails import initialize_input_rails
from app.guardrails.output_rails import run_output_guardrails
from app.llm.rag_chain import ask_question
from app.llm.gemini import get_llm
from app.memory.conversation_manager import ConversationManager
from app.config.settings import RAW_DATA_DIR
from app.ingestion.pipeline import run_incremental_ingestion

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="wide", page_icon="🤖")

# Custom CSS for styling expander and chat to look professional
st.markdown("""
<style>
    .stChatInput {
        padding-bottom: 20px;
    }
    .stExpander {
        border-color: #3b82f6 !important;
        border-radius: 8px !important;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD CORE SERVICES (CACHED)
# ==========================================
@st.cache_resource
def get_retrieval_service():
    # We import inside the function to avoid circular imports during boot
    from app.retrieval.retrieval_service import RetrievalService 
    return RetrievalService()

retrieval_service = get_retrieval_service()

# ==========================================
# SESSION MEMORY
# ==========================================

if "conversation" not in st.session_state:
    st.session_state.conversation = ConversationManager(
        window_size=5
    )

# ==========================================
# SIDEBAR: KNOWLEDGE BASE MANAGEMENT
# ==========================================
with st.sidebar:
    st.header("📚 Knowledge Base Management")
    st.markdown("---")
    st.write("Upload new documents to ingest into the vector database.")
    
    uploaded_files = st.file_uploader(
        "Upload Documents", type=["pdf", "docx", "doc", "pptx", "ppt", "html"], accept_multiple_files=True
    )
    
    if st.button("Process Documents", type="primary", use_container_width=True) and uploaded_files:
        
        saved_paths = []
        os.makedirs(RAW_DATA_DIR, exist_ok=True)
        
        # Save files safely
        for uploaded_file in uploaded_files:
            file_path = RAW_DATA_DIR / uploaded_file.name
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            saved_paths.append(file_path)
        
        # Ingestion Flow
        with st.status("Ingesting documents...", expanded=True) as status:
            st.write("Checking for existing files (MD5 Deduplication)...")
            st.write("Parsing and Chunking new documents...")
            st.write("Embedding into Vector Database...")
            st.write("Rebuilding Sparse Index (BM25)...")
            
            success, message = run_incremental_ingestion(saved_paths, retrieval_service)
            
            if success:
                st.write("Invalidating cache to hot-reload retriever...")
                get_retrieval_service.clear()
                status.update(label="Ingestion Complete!", state="complete", expanded=False)
                st.success(message)
            else:
                status.update(label="No changes made.", state="complete", expanded=False)
                st.info(message)
                
    st.markdown("---")
    st.subheader("System Status")
    st.info("🟢 Vector Database: Connected")
    st.info("🟢 LLM Endpoint: Active")
    st.info("🟢 Hybrid Retrieval: Ready")


# ==========================================
# TITLE
# ==========================================

st.title("Enterprise Knowledge Assistant")

st.markdown(
"""
**AI-powered enterprise RAG assistant** for technical documentation, SOPs, onboarding, troubleshooting, and architecture knowledge.
"""
)
st.divider()

# ==========================================
# DISPLAY CHAT HISTORY
# ==========================================

for message in st.session_state.conversation.get_messages():
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# USER INPUT
# ==========================================

user_query = st.chat_input(
    "Ask your technical question..."
)

# ==========================================
# HANDLE USER QUERY
# ==========================================

if user_query:
    st.session_state.conversation.add_message("user", user_query)
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        current_retrieval_service = get_retrieval_service()
        
        with st.status("Evaluating security & retrieving context...", expanded=True) as status:
            result = ask_question(
                query=user_query,
                conversation=st.session_state.conversation,
                retrieval_service=current_retrieval_service
            )
            status.update(label="Processing Complete", state="complete", expanded=False)

        # Handle Guardrail Interception
        if result.get("blocked", False):
            response = result["answer"]
            st.markdown(response)
        else:
            prompt = result["prompt"]
            context = result.get("context", "")
            sources = result["sources"]

            llm = get_llm()
            
            # Generate response from Gateway LLM
            raw_response = ""
            # Generate response from Gateway LLM
            def stream_generator():
                try:
                    response_stream = llm.stream(prompt)
                    for chunk in response_stream:
                        if chunk.content:
                            yield chunk.content
                except Exception as e:
                    import logging
                    logging.getLogger("enterprise_rag").error(f"LLM generation failed: {str(e)}")
                    yield "An error occurred while generating the response."

            # st.write_stream automatically returns the fully concatenated string!
            raw_response = st.write_stream(stream_generator())
            
            # Apply Output Guardrails (PII scrubbing, leakage, groundedness)
            response = run_output_guardrails(raw_response, context)

            if sources:
                with st.expander("Sources Used", expanded=False):
                    for source in sources:
                        st.markdown(
                            f"- **{source.get('source_file', 'unknown')}** "
                            f"(Page: {source.get('page', 'N/A')})"
                        )

    st.session_state.conversation.add_message("assistant", response)