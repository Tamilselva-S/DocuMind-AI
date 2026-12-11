import streamlit as st
from pathlib import Path
from rag_engine import (
    load_pdf_bytes, build_index, load_index, answer_question,
    list_indexed_documents, delete_index
)

DATA_DIR = Path("data")
INDEX_DIR = DATA_DIR / "index"
DOC_DIR = DATA_DIR / "documents"

st.set_page_config(page_title="DocuMind AI", page_icon="📚", layout="wide")
st.title("📚 DocuMind AI")
st.caption("Ask questions across your documents — powered by local embeddings and an optional Ollama LLM.")

with st.sidebar:
    st.header("⚙️ Settings")
    model_name = st.text_input("Ollama model", value="llama3.2:3b")
    top_k = st.slider("Retrieved chunks", min_value=1, max_value=8, value=4)
    st.markdown("---")
    st.subheader("Indexed documents")
    docs = list_indexed_documents(INDEX_DIR)
    if docs:
        for name in docs:
            st.write("📄", name)
    else:
        st.caption("No documents indexed yet.")
    if st.button("Delete knowledge base", use_container_width=True):
        delete_index(INDEX_DIR)
        st.session_state.pop("messages", None)
        st.success("Knowledge base deleted.")
        st.rerun()

tab_chat, tab_upload, tab_eval = st.tabs(["💬 Ask documents", "📥 Upload documents", "🧪 Evaluation"])

with tab_upload:
    st.subheader("Add PDF documents")
    uploaded = st.file_uploader("Choose one or more PDF files", type=["pdf"], accept_multiple_files=True)
    chunk_size = st.slider("Chunk size (characters)", 300, 1500, 800, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 300, 120, 20)
    if st.button("Process and index documents", type="primary", disabled=not uploaded):
        all_chunks = []
        progress = st.progress(0)
        status = st.empty()
        for i, file in enumerate(uploaded):
            status.write(f"Reading {file.name}...")
            try:
                extracted = load_pdf_bytes(file.getvalue(), file.name)
                all_chunks.extend(extracted)
                DOC_DIR.mkdir(parents=True, exist_ok=True)
                (DOC_DIR / file.name).write_bytes(file.getvalue())
            except Exception as exc:
                st.error(f"Could not process {file.name}: {exc}")
            progress.progress((i + 1) / len(uploaded))
        if all_chunks:
            with st.spinner("Creating embeddings and saving the search index..."):
                count = build_index(all_chunks, INDEX_DIR, chunk_size, overlap)
            st.success(f"Indexed {count} text chunks from {len(uploaded)} uploaded file(s).")
        else:
            st.warning("No readable text was found. Check that the PDFs contain selectable text.")

with tab_chat:
    st.subheader("Chat with your knowledge base")
    if not INDEX_DIR.exists() or not (INDEX_DIR / "vectors.npy").exists():
        st.info("Upload and index at least one PDF in the Upload documents tab to begin.")
    else:
        if "messages" not in st.session_state:
            st.session_state.messages = []
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message.get("sources"):
                    with st.expander("Sources used"):
                        for src in message["sources"]:
                            st.markdown(f"**{src['source']} — page {src['page']}** (similarity: {src['score']:.3f})")
                            st.write(src["text"])
        question = st.chat_input("Ask something about your uploaded documents...")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Searching documents and preparing an answer..."):
                    try:
                        index = load_index(INDEX_DIR)
                        result = answer_question(question, index, model_name=model_name, top_k=top_k)
                    except Exception as exc:
                        result = {"answer": f"An error occurred: {exc}", "sources": []}
                    st.markdown(result["answer"])
                    if result["sources"]:
                        with st.expander("Sources used"):
                            for src in result["sources"]:
                                st.markdown(f"**{src['source']} — page {src['page']}** (similarity: {src['score']:.3f})")
                                st.write(src["text"])
            st.session_state.messages.append({
                "role": "assistant", "content": result["answer"], "sources": result["sources"]
            })

with tab_eval:
    st.subheader("Evaluate retrieval and answer quality")
    st.write("A starter test set is available at `tests/evaluation_questions.csv`. Update expected answers to match your own documents.")
    st.markdown("""
    **Suggested evaluation procedure**
    1. Ask each test question in the chat.
    2. Check whether the correct source page appears.
    3. Mark whether the answer is supported by the source.
    4. Calculate retrieval Precision@K and manually assess faithfulness.

    **Precision@K** = relevant retrieved chunks / K

    **Faithfulness** = claims supported by retrieved source text / total factual claims
    """)
    st.caption("The project intentionally does not claim a score automatically: relevance labels must be reviewed for your chosen document set.")
