# DocuMind AI — Multi-Document RAG Assistant

A local Retrieval-Augmented Generation (RAG) application that lets users upload PDFs, retrieve relevant passages with semantic search, and generate grounded answers using Ollama.

## Features

- Upload and index multiple PDF documents.
- Page-aware text extraction and overlapping chunking.
- Local sentence-transformer embeddings (`all-MiniLM-L6-v2`).
- Persistent local vector storage using normalized NumPy vectors.
- Semantic retrieval with cosine similarity.
- Optional local LLM generation through Ollama.
- Source filename, page number, and similarity score shown with every answer.
- Extractive evidence fallback if Ollama is unavailable.
- Starter evaluation workflow and test-question template.

> This starter intentionally uses NumPy for the local vector store to keep installation reliable on Windows. `requirements-faiss.txt` is provided as an optional FAISS extension point. You can replace the NumPy retrieval function with FAISS for larger datasets.

## 1. Requirements

- Windows 10/11, macOS, or Linux
- Python 3.10–3.12
- 8 GB RAM minimum; 16 GB recommended
- Internet connection for the first-time embedding model download
- Ollama is optional for retrieval-only mode; recommended for generated answers

## 2. Setup on Windows

Open Command Prompt or PowerShell in this project folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Install and run the local LLM (recommended)

Install Ollama from https://ollama.com/download/windows, then open a new terminal:

```powershell
ollama pull llama3.2:3b
ollama run llama3.2:3b
```

Keep Ollama running. The app calls its local API at `http://localhost:11434`.

If Ollama is not installed or running, the application still retrieves relevant passages and displays them as evidence; it will not generate a full LLM answer.

## 4. Run the application

```powershell
streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501).

## 5. Use the application

1. Open **Upload documents**.
2. Upload one or more text-based PDF files.
3. Choose chunk size and overlap. A good starting point is 800 characters with 120 overlap.
4. Click **Process and index documents**. The first run downloads the embedding model.
5. Open **Ask documents** and ask a question whose answer is contained in the PDFs.
6. Expand **Sources used** to inspect the retrieved evidence and page numbers.

Scanned PDFs may not contain selectable text. Apply OCR to them before uploading.

## 6. Project architecture

```text
PDF files
   |
   v
PyPDF page extraction
   |
   v
Overlapping text chunks + page metadata
   |
   v
all-MiniLM-L6-v2 embeddings
   |
   v
Local vector index (NumPy; FAISS extension possible)
   |
User question -> query embedding -> cosine similarity top-k
   |
   v
Retrieved passages + source metadata
   |
   v
Ollama local LLM (Llama 3.2 3B)
   |
   v
Grounded answer + source citations
```

## 7. Folder structure

```text
DocuMind_AI/
├── app.py
├── rag_engine.py
├── requirements.txt
├── requirements-faiss.txt
├── README.md
├── data/
│   ├── documents/       # Original PDFs (ignored by Git)
│   └── index/           # Saved vectors and metadata (ignored by Git)
└── tests/
    └── evaluation_questions.csv
```

## 8. Evaluation

Use `tests/evaluation_questions.csv` as a template. Replace the sample rows with questions answerable from your own PDFs and write expected answers.

Evaluate:
- **Retrieval Precision@K:** relevant retrieved chunks divided by K.
- **Answer correctness:** whether the response matches the expected answer.
- **Faithfulness:** whether factual claims are supported by retrieved passages.
- **Citation accuracy:** whether cited filenames and page numbers are correct.
- **No-answer behaviour:** ask questions absent from the PDFs and check that the system does not invent an answer.

For a small capstone, manually label the relevant source chunks for 10–15 questions and report Precision@3 or Precision@5.

## 9. Important limitations and future improvements

- Current PDF extraction is text-based; OCR is needed for scanned pages.
- NumPy similarity search is suitable for a small capstone corpus. FAISS/Chroma can be added for larger collections.
- The first embedding-model run downloads model files from Hugging Face.
- Ollama model quality and speed depend on laptop memory and CPU.
- Similarity scores are retrieval signals, not calibrated confidence probabilities.
- Conversation history is displayed in the UI but is not yet used to rewrite follow-up questions.

Possible extensions: hybrid BM25 + vector search, reranking, query rewriting, chat memory, DOCX/TXT support, user authentication, answer evaluation with RAGAS, and deployment.

## 10. Viva explanation

**What is RAG?** Retrieval-Augmented Generation first retrieves relevant external information and then supplies it to a language model to generate an answer grounded in that information.

**Why chunking?** Embedding and retrieving smaller passages is more focused than embedding an entire long document. Overlap reduces the chance of splitting a useful idea across chunk boundaries.

**What is an embedding?** A numerical vector representing semantic meaning. Similar meanings are generally closer in vector space.

**Why cosine similarity?** It compares the direction of normalized vectors. With normalized vectors, the dot product is cosine similarity.

**Why a vector store?** It stores embeddings and makes it possible to retrieve passages semantically related to a question.

**How do you reduce hallucination?** Restrict the model to retrieved context, explicitly instruct it to abstain when evidence is missing, and show source passages so users can verify the answer.

**What is top-k?** The number of highest-scoring passages returned for a question.

**What is the difference between RAG and fine-tuning?** RAG supplies relevant external information at inference time; fine-tuning changes model parameters through additional training.
