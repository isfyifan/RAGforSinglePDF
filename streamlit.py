import streamlit as st
import requests
from typing import Optional


st.title("Simple LEED chatbot")
st.caption("Ask questions about how to design your site under LEED v4.1 BDC criteria")

st.set_page_config(page_title="RAG PDF Query", page_icon="📄", layout="centered")

# FastAPI backend URL
API_BASE_URL = "http://127.0.0.1:8080"

def query_rag(question: str, top_k: int) -> Optional[dict]:
    """Send query to FastAPI backend and return response"""
    response = requests.post(
        f"{API_BASE_URL}/query",
        json={"question": question, "top_k": top_k},
        timeout=30
    )
    response.raise_for_status()
    return response.json()

st.divider()

# Query form
with st.form("query_form"):
    question = st.text_area(
        "Your Question",
        placeholder="e.g., What are the requirements for Heat Island Reduction?",
        height=200
    )
    
    submitted = st.form_submit_button("🔍 Search", use_container_width=True)

# Handle form submission
if submitted:
    with st.spinner("Searching and generating answer..."):
        result = query_rag(question.strip(), top_k=5)
    
    if result:
        # Display answer
        st.subheader("Answer")
        st.markdown(result.get("answer", "No answer generated"))
        
        # Display metadata in columns
        col1, col2 = st.columns(2)
        
        with col1:
            chapters = result.get("chapters", [])
            if chapters:
                st.caption("📚 Relevant Chapters")
                for chapter in chapters:
                    st.write(f"- {chapter}")
        
        with col2:
            pages = result.get("pages", [])
            if pages:
                st.caption("📄 Page References")
                for page in pages:
                    st.write(f"- Page {page}")
        
        # Show context snippets in expander
        contexts = result.get("contexts", [])
        if contexts:
            with st.expander("📖 View Retrieved Context Chunks"):
                for i, context in enumerate(contexts, 1):
                    st.markdown(f"**Excerpt {i}:**")
                    st.text(context[:500] + ("..." if len(context) > 500 else ""))
                    st.divider()


st.divider()
st.caption("Powered by FastAPI + Qdrant + OpenAI")