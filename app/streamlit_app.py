from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from research_assistant.orchestrator import ResearchAssistantOrchestrator


st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon=":books:",
    layout="wide",
)

st.title("Multi-Agent Research Assistant")
st.caption("ArXiv retrieval, semantic search, and Gemini-powered research synthesis.")

with st.sidebar:
    st.header("Query")
    topic = st.text_input(
        "Research topic",
        placeholder="e.g. vision-language models for robotics",
    )
    max_results = st.slider("Number of recent papers", min_value=5, max_value=20, value=10)
    run_button = st.button("Analyze Papers", use_container_width=True)

st.markdown(
    """
    This app retrieves recent ArXiv papers for a topic, indexes them with FAISS,
    critiques research quality, finds trends, and proposes future directions.
    """
)

if run_button:
    if not topic.strip():
        st.warning("Enter a research topic to begin.")
    else:
        try:
            orchestrator = ResearchAssistantOrchestrator()
            with st.spinner("Retrieving papers, building embeddings, and running agents..."):
                result = orchestrator.run(topic=topic.strip(), max_results=max_results)

            papers_df = pd.DataFrame(
                [
                    {
                        "Title": paper.title,
                        "Authors": paper.display_authors,
                        "Published": paper.published[:10],
                        "Category": paper.primary_category,
                        "PDF": paper.pdf_url,
                    }
                    for paper in result.retrieval.papers
                ]
            )

            st.subheader("Retrieved Papers")
            st.dataframe(papers_df, use_container_width=True)

            st.subheader("Related Papers From Semantic Search")
            for doc in result.retrieval.related_documents:
                with st.expander(doc["title"]):
                    st.write(doc["summary"])
                    if doc["pdf_url"]:
                        st.markdown(f"[Open PDF]({doc['pdf_url']})")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Critic Report")
                st.markdown(result.critic_report)
            with col2:
                st.subheader("Trend Analysis")
                st.markdown(result.trend_report)

            st.subheader("Research Summary and Future Directions")
            st.markdown(result.summary_report)
        except Exception as exc:
            st.error(f"Unable to complete the analysis: {exc}")
            st.info(
                "Check that `.env` exists, `GOOGLE_API_KEY` is set, and dependencies are installed."
            )
