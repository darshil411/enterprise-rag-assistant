import os
import re
import warnings

# Suppress noisy transformers __path__ alias warnings and HF Hub progress bars
warnings.filterwarnings("ignore", message=".*__path__.*", category=UserWarning)
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import streamlit as st
import pandas as pd
from pathlib import Path

from evaluation.runner import run_retrieval_evaluation, run_full_evaluation

st.set_page_config(page_title="Evaluation Dashboard", layout="wide", page_icon="📊")

st.title("📊 Evaluation Pipeline & Developer Dashboard")
st.markdown("Practice **Evals-Driven Development** by tracking Retrieval KPIs and LLM-as-a-Judge outputs.")

# ==========================================
# STATE MANAGEMENT
# ==========================================
if "eval_results" not in st.session_state:
    st.session_state.eval_results = None

# ==========================================
# HEADER: RUN EVALS
# ==========================================
col1, col2 = st.columns(2)
with col1:
    run_retrieval = st.button("🔍 Run Retrieval Evals Only", type="secondary", use_container_width=True)
with col2:
    run_full = st.button("🚀 Run Full Generative Evals", type="primary", use_container_width=True)

if run_retrieval or run_full:
    st.session_state.eval_results = []
    
    pipeline_name = "Retrieval Only" if run_retrieval else "Full Generative"
    progress_bar = st.progress(0, text=f"Starting {pipeline_name} evaluation...")
    results_placeholder = st.empty()
    
    eval_generator = run_retrieval_evaluation() if run_retrieval else run_full_evaluation()
    
    for current_idx, total_items, result_dict in eval_generator:
        st.session_state.eval_results.append(result_dict)
        
        progress_fraction = current_idx / total_items
        progress_bar.progress(progress_fraction, text=f"Evaluating question {current_idx} of {total_items}...")
        
        current_df = pd.DataFrame(st.session_state.eval_results)
        with results_placeholder.container():
            st.markdown("### Live Preview")
            if run_retrieval:
                preview_cols = ["query", "mrr", "precision_at_5", "recall_at_5"]
            else:
                preview_cols = ["query", "judge_relevance", "judge_groundedness", "judge_hallucination_risk"]
                
            preview_cols = [c for c in preview_cols if c in current_df.columns]
            st.dataframe(current_df[preview_cols], use_container_width=True)
            
    progress_bar.progress(1.0, text=f"{pipeline_name} Evaluation Complete!")
    st.success("All queries evaluated successfully!")
# ==========================================
# RENDER METRICS & TABLES IF AVAILABLE
# ==========================================
if st.session_state.eval_results:
    results = st.session_state.eval_results
    df = pd.DataFrame(results)
    
    st.divider()
    
    # --------------------------------------
    # SECTION 1: RETRIEVAL METRICS
    # --------------------------------------
    st.header("1. Overall Retrieval Metrics")
    avg_mrr = df["mrr"].mean()
    avg_precision = df["precision_at_5"].mean()
    avg_recall = df["recall_at_5"].mean()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Mean Reciprocal Rank (MRR)", f"{avg_mrr:.2f}")
    col2.metric("Average Precision@5", f"{avg_precision:.2f}")
    col3.metric("Average Recall@5", f"{avg_recall:.2f}")
    
    st.divider()
    
    # --------------------------------------
    # SECTION 2: QUERY-LEVEL ANALYSIS
    # --------------------------------------
    st.header("2. Query-Level Retrieval Performance")
    retrieval_df = df[["query", "expected_source", "mrr", "precision_at_5", "recall_at_5"]]
    st.dataframe(retrieval_df, use_container_width=True)
    
    st.divider()
    
    # --------------------------------------
    # SECTION 3: JUDGE RESULTS
    # --------------------------------------
    judge_cols = ["judge_groundedness", "judge_relevance", "judge_hallucination_risk", "judge_reasoning"]
    has_judge_results = all(c in df.columns for c in judge_cols)
    
    st.header("3. LLM-as-a-Judge Results")
    if has_judge_results:
        judge_df = df[["query"] + judge_cols]
        st.dataframe(judge_df, use_container_width=True)
    else:
        st.info("ℹ️ Judge scores not available. Run **Full Generative Evals** to generate LLM-as-a-Judge metrics.")

st.divider()

# ==========================================
# SECTION 4: LATENCY ANALYTICS
# ==========================================
st.header("4. System Latency Analytics")

LOG_FILE = Path(__file__).parent.parent / "logs" / "app.log"

def extract_latencies():
    if not LOG_FILE.exists():
        return []
    
    latencies = []
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        log_content = f.read()
        # Find all occurrences of "Retrieval completed in X.XX sec"
        matches = re.findall(r"Retrieval completed in (\d+\.\d+) sec", log_content)
        latencies = [float(match) for match in matches]
        
    return latencies

latency_data = extract_latencies()

if latency_data:
    st.markdown("**Historical Retrieval Latency (Seconds)**")
    chart_df = pd.DataFrame(latency_data, columns=["Retrieval Latency"])
    st.line_chart(chart_df)
else:
    st.info("No latency data found in logs/app.log yet. Run some queries in the main app to generate logs.")
