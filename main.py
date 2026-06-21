import os
from pathlib import Path
from dotenv import load_dotenv # pyright: ignore[reportMissingImports]

# Load environment variables FIRST
load_dotenv()


import streamlit as st

from app.llm.rag_chain import ask_question
from app.memory.conversation_manager import ConversationManager # pyright: ignore[reportMissingImports]

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(page_title="Enterprise Knowledge Assistant", layout="wide")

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
# TITLE
# ==========================================

st.title("Enterprise Knowledge Assistant")

st.markdown(
"""
AI-powered enterprise RAG assistant for
technical documentation, SOPs, onboarding,
troubleshooting, and architecture knowledge.
"""
)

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

    # --------------------------------------
    # SHOW USER MESSAGE
    # --------------------------------------

    st.session_state.conversation.add_message(
        "user",
        user_query
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    # --------------------------------------
    # GENERATE RESPONSE
    # --------------------------------------

    with st.chat_message("assistant"):
        
        # Show a built-in loading spinner while the RAG pipeline runs
        with st.spinner("Searching enterprise knowledge..."):
            result = ask_question(
                query=user_query,
                conversation=st.session_state.conversation,
                retrieval_service=retrieval_service
            )

        response = result["answer"]
        sources = result["sources"]

        # ----------------------------------
        # DIRECT RENDER (NO STREAMING)
        # ----------------------------------
        st.markdown(response)

        # ======================================
        # SOURCES PANEL
        # ======================================

        if sources:
            with st.expander("Sources Used"):
                for source in sources:
                    st.markdown(
                        f"- **{source.get('source_file', 'unknown')}** "
                        f"(Page: {source.get('page', 'N/A')})"
                    )

    # --------------------------------------
    # STORE ASSISTANT RESPONSE
    # --------------------------------------
    st.session_state.conversation.add_message(
        "assistant",
        response
    )