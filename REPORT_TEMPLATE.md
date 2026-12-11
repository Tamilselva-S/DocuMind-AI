# DocuMind AI — Capstone Report

## 1. Problem statement
Describe the document-search problem and why manual searching is inefficient.

## 2. Objectives
- Load multiple PDF documents.
- Extract page-level text and split it into overlapping chunks.
- Generate sentence embeddings.
- Retrieve relevant chunks using cosine similarity.
- Generate grounded answers with a local LLM.
- Display source documents and page numbers.

## 3. System design
Insert the architecture diagram and explain ingestion, chunking, embedding, retrieval, generation, and citation.

## 4. Technology choices
Explain Python, Streamlit, PyPDF, Sentence Transformers, NumPy/FAISS, and Ollama.

## 5. Chunking strategy
Record chunk size, overlap, and why you selected them. Compare at least two settings if time permits.

## 6. Evaluation
Use 10–15 questions. Report retrieval Precision@K, answer correctness, citation accuracy, and no-answer behaviour.

| Metric | Result |
|---|---|
| Number of documents | |
| Number of chunks | |
| Precision@3 | |
| Answer correctness | |
| Citation accuracy | |

## 7. Limitations
Discuss scanned PDFs, model latency, context limits, and retrieval errors.

## 8. Conclusion and future work
Summarize results and propose reranking, hybrid search, OCR, and broader file support.
