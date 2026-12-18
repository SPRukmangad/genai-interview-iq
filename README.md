# GenAI Interview IQ

An open-source AI-powered interview preparation platform designed to help candidates practice and improve for AI, Machine Learning, and Generative AI engineering interviews.

The project is being built incrementally to understand and implement production-style Generative AI systems. It starts with a custom Retrieval-Augmented Generation (RAG) pipeline and will evolve into an adaptive interview agent capable of asking questions, evaluating answers, tracking weaknesses, and eventually conducting voice-based interviews.

The project combines a custom Retrieval-Augmented Generation (RAG) pipeline with LLM-powered answer generation to provide context-aware interview assistance.

## What works today

- **Custom RAG pipeline**: loaders (PDF, HTML, Markdown, text) → chunking → embeddings → in-memory vector store → retrieval → cross-encoder reranking → context building → grounded answer generation.
- **Adaptive interview loop** (`src/interview_session.py`):
  - an **Interviewer agent** asks one question at a time and adapts difficulty to your running score and weak areas,
  - an **Evaluator agent** scores each answer (technical accuracy, concept coverage, depth, communication) using the LLM *plus* deterministic tools,
  - **session memory** and a **performance analyzer** track scores, repeated weaknesses and missed concepts across the session.
- **Deterministic answer-quality tools**: STAR-structure checker, concept relevance scorer, filler-word detector.
- **Pluggable LLM layer**: Groq or local Ollama, selected with `LLM_PROVIDER` in `.env`.
- **Unit tests** for the RAG components, agents, tools, memory and providers (LLMs are replaced with fakes, so tests run offline).

## Voice interview coach (browser)

**Also includes:** animated, narrated diagram explainers for any concept (generated from your notes, laid out automatically, with a 3D tilt view), concept cards with quizzes, and an interview-readiness tracker that combines quiz and interview scores per topic.


A realistic, hands-free spoken mock interview, grounded in your resume and your own study notes.

```text
Browser mic ─► voice activity detection ─► record ─► Groq Whisper (speech-to-text)
                                                         │
                     Interviewer agent (gpt-oss-20b, fast) ◄─ resume + RAG over study notes
                                                         │
Browser speaker ◄─ sentence-by-sentence TTS ◄────────────┘   (Groq Orpheus, or local Kokoro)

Every answer ─► background grader (gpt-oss-120b) ─► corrections, model answer, cited notes
```

- **Hands-free turn-taking**: the browser detects when you start and stop speaking (adjustable pause tolerance), and you can **interrupt** the interviewer mid-sentence.
- **Real interview structure**: warm-up → background → project deep dive → concepts → system design → behavioural → your questions, scaled to 20/30/45 minutes.
- **Grounded**: concept and design questions are generated from retrieved chunks of your own notes (two-stage retrieval with cross-encoder reranking over a persistent index).
- **Stays in character**: no hints during the interview; it probes vague or wrong answers like a real interviewer and cuts in if you ramble for over 2.5 minutes.
- **Debrief**: score per answer and stage, hire signal, what was wrong, what was missing, a strong model answer you can listen to, and which of your notes cover it.
- **Spaced retesting**: weak concept topics are stored and asked again in the next interview.
- **Free-tier friendly**: fast model for conversation, strong model for grading in a single background worker, automatic model fallback on rate limits.

Setup (add to `.env`):

```text
KNOWLEDGE_DIRS=["path/to/your/notes", "path/to/more/notes"]   # HTML, Markdown, PDF, TXT
RESUME_PATH=path/to/resume.pdf
```

Download the local Kokoro voice into `models/` (fallback when Groq Orpheus is unavailable):

```bash
curl -L -o models/kokoro-v1.0.onnx https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -L -o models/voices-v1.0.bin https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

Run, then open http://127.0.0.1:8765 in Chrome or Edge:

```bash
uv run python src/coach/server.py
```

The first start builds the notes index (a few minutes on CPU); later starts load it from `.cache/`.

## Run a text interview

```bash
uv sync
uv run python src/interview_session.py
```

Pick a topic (e.g. `RAG`, `Agents`), answer each question, type `exit` to see the session summary.

## Project Goals

The project is being built incrementally to understand and implement production-style Generative AI concepts.

Current focus:

- Retrieval-Augmented Generation
- Document ingestion
- Text chunking
- Embeddings
- Vector similarity search
- Retrieval
- Reranking
- Context construction
- LLM answer generation

Next capabilities:

- Grounding interview questions and expected concepts in the RAG knowledge base
- RAG evaluation (retrieval precision/recall, faithfulness)
- Persistent interview history across sessions
- API deployment
- Production vector databases

---

## Project Roadmap

Phase 1: RAG Foundation
    ├── Document ingestion
    ├── Chunking
    ├── Embeddings
    ├── Vector search
    ├── Retrieval
    ├── Reranking
    ├── Context building
    └── Answer generation

Phase 2: Interview Intelligence
    ├── Question generation
    ├── Answer evaluation
    ├── Feedback generation
    ├── Difficulty adaptation
    └── Interview state management

Phase 3: Memory and Progress Tracking
    ├── Interview history
    ├── Weak topic detection
    ├── Performance scoring
    └── Personalized practice recommendations

Phase 4: API and Application Layer
    ├── FastAPI backend
    ├── Database integration
    ├── Authentication
    └── Dashboard

Phase 5: Voice Interview Agent
    ├── Speech-to-text
    ├── Text-to-speech
    ├── Voice activity detection
    ├── Realtime conversations
    └── Interview interruptions

Phase 6: Production
    ├── Docker
    ├── CI/CD
    ├── Cloud deployment
    └── Open-source release


# Target RAG Architecture

The target end-to-end RAG pipeline follows this architecture:

```text
Documents
    ↓
Document Loader
    ↓
Text Chunking
    ↓
Embedding Generation
    ↓
Vector Store
    ↓
Retriever
    ↓
Cross-Encoder Reranker
    ↓
Context Builder
    ↓
LLM Generator
    ↓
Final Answer
```

---

# Current Project Structure

```text
genai-interview-iq/
├── src/
│   ├── interview_session.py      # CLI interview loop
│   ├── agents/                   # InterviewerAgent, EvaluatorAgent
│   ├── tools/                    # STAR checker, relevance scorer, filler detector
│   ├── memory/                   # session memory
│   ├── evaluation/               # performance analyzer, concept tracker
│   ├── llm/                      # BaseLLMProvider, Groq, Ollama, factory
│   ├── rag/                      # loaders, chunker, embeddings, vector store,
│   │                             # retriever, reranker, context builder, generator
│   ├── app/factory.py            # wires the RAG application together
│   ├── config/settings.py        # pydantic settings from .env
│   └── knowledge/documents/      # knowledge base
└── tests/
    ├── unit/
    ├── integration/
    └── manual/
```

---

# RAG Components

## 1. Document Loader

The document loader reads knowledge documents from a directory.

Currently supported document types include:

- Markdown
- HTML
- PDF
- Text files

Each loaded document contains metadata such as:

```python
{"source": "rag.md", "document_type": "markdown", "content": "..."}
```

Empty documents are filtered before indexing.

---

## 2. Text Chunking

Documents are divided into smaller chunks before embedding.

The project uses LangChain's:

```python
RecursiveCharacterTextSplitter
```

Chunking configuration:

```python
chunk_size = 500
chunk_overlap = 100
```

Chunk overlap helps preserve context between neighboring chunks.

Each chunk contains metadata:

```python
{
    "chunk_id": "rag.md_0",
    "source": "rag.md",
    "document_type": "markdown",
    "content": "...",
}
```

---

## 3. Embeddings

Text chunks are converted into numerical vector representations.

The project currently uses HuggingFace embeddings through LangChain.

Embeddings allow semantically similar text to be represented close together in vector space.

Example:

```text
"What is RAG?"
        ↓
Embedding Model
        ↓
[0.021, -0.034, 0.114, ...]
```

The same embedding model is used for:

- Document chunks
- User queries

This ensures that query vectors and document vectors exist in the same embedding space.

---

## 4. Vector Store

The project currently implements a custom in-memory vector store.

The vector store stores:

- Document chunks
- Their corresponding embeddings

Example:

```text
Document Chunk
      ↓
Embedding
      ↓
Stored in Vector Store
```

Similarity search currently uses cosine similarity.

The formula is:

```text
cosine_similarity =
    dot(A, B)
    ----------------
    ||A|| × ||B||
```

The system returns the chunks with the highest similarity scores.

---

## 5. Retriever

The retriever is responsible for finding relevant document chunks.

Pipeline:

```text
User Query
    ↓
Query Embedding
    ↓
Vector Similarity Search
    ↓
Top-K Relevant Chunks
```

The retriever uses a bi-encoder approach.

The query and document chunks are embedded independently.

This makes retrieval fast and scalable.

---

## 6. Reranker

Initial vector search may retrieve semantically similar chunks that are not the most relevant to the user's exact question.

The project uses a cross-encoder reranker:

```text
cross-encoder/ms-marco-MiniLM-L-6-v2
```

Pipeline:

```text
Query
    ↓
Retriever
    ↓
Top 5 Documents
    ↓
Cross-Encoder Reranker
    ↓
Best 3 Documents
```

The reranker processes the query and document together to produce a more accurate relevance score.

---

## 7. RAG Pipeline

The RAG pipeline coordinates retrieval and reranking.

Current flow:

```text
Query
    ↓
Retriever
    ↓
Top-K Vector Search Results
    ↓
Reranker
    ↓
Top-K Final Results
    ↓
Context Builder
    ↓
Formatted Context
```

This separates retrieval logic from reranking logic.

---

## 8. Context Builder

The context builder prepares retrieved document chunks for the language model.

Example:

```text
[Source 1: rag.md]

Relevant document content...


[Source 2: rag.md]

Relevant document content...
```

The final context is passed to the language model along with the user's question.

---

## 9. Answer Generator

Takes question and grounded context and calls the llm, returns the answer.


---

# Retrieval Architecture

The complete retrieval architecture is:

```text
                 ┌─────────────────┐
                 │ User Question   │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Query Embedding │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Vector Search   │
                 │ Top K = 5       │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Cross Encoder   │
                 │ Reranking       │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Best K = 3      │
                 └────────┬────────┘
                          │
                          ▼
                 ┌─────────────────┐
                 │ Context Builder │
                 └─────────────────┘
```

---

# Current Limitations

The current implementation is designed for learning and experimentation.

Known limitations include:

In-memory vector storage
No persistent indexing
No hybrid search
No metadata filtering
No automated RAG evaluation
Limited document corpus
Session memory is in-process only (lost when the app stops)
Interview questions are not yet grounded in the RAG knowledge base
No answer citation validation
No production observability
---



# Technologies

Current technologies used in the project:

- Python
- UV
- LangChain
- HuggingFace
- Sentence Transformers
- NumPy
- Groq
- Cross-Encoder Models

---

# Installation

Clone the repository:

```bash
git clone <repository-url>

cd genai-interview-iq
```

Install dependencies:

```bash
uv sync
```

---

# Environment Variables

Create a `.env` file (see `.env.example`):

```text
LLM_PROVIDER=groq            # or: ollama
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
OLLAMA_MODEL=llama3.2        # only for LLM_PROVIDER=ollama
```

Do not commit your `.env` file to GitHub.

Add this to `.gitignore`:

```text
.env
```

---

# Running Tests

Unit tests (fast, no API key needed):

```bash
uv run pytest tests/unit
```

Integration tests (download the embedding and reranker models):

```bash
uv run pytest tests/integration
```

`tests/manual/` contains scripts I used to try each component by hand against a real LLM.

---

# Current RAG Flow

The current working pipeline is:

```text
Documents
    ↓
DocumentLoader
    ↓
TextChunker
    ↓
EmbeddingModel
    ↓
InMemoryVectorStore
    ↓
Retriever
    ↓
Reranker
    ↓
ContextBuilder
```

RAG complete. 

---

# Important GenAI Concepts

## Bi-Encoder vs Cross-Encoder

A bi-encoder generates embeddings independently for queries and documents.

Advantages:

- Fast
- Scalable
- Suitable for vector search

A cross-encoder processes the query and document together.

Advantages:

- More accurate relevance scoring

Disadvantages:

- Computationally expensive

A common production RAG architecture is:

```text
Bi-Encoder Retrieval
        ↓
Top-K Documents
        ↓
Cross-Encoder Reranking
        ↓
Best Documents
```

---

## Why Reranking?

Vector similarity does not always mean relevance.

For example, a document may be semantically related to the query but not directly answer it.

Reranking improves the quality of the retrieved context before it is passed to the LLM.

---

## Why Chunking Matters

Chunk size directly affects RAG performance.

Very large chunks:

- May contain irrelevant information
- Reduce retrieval precision

Very small chunks:

- May lose important context
- Reduce answer completeness

Chunk overlap helps preserve context between neighboring chunks.

---

# Future Improvements

Potential improvements to the RAG system:

- Hybrid search
- BM25 keyword search
- Metadata filtering
- Query rewriting
- Parent document retrieval
- Context compression
- RAG evaluation
- FAISS vector store
- Chroma vector database
- Qdrant vector database
- Persistent vector storage
- Streaming responses
- Conversation memory
- Agent-based interview workflows

---

# Learning Goals

This project is intentionally being built component by component.

The goal is not just to use a RAG framework.

The goal is to understand:

- What each component does
- Why each component exists
- How the components interact
- How to debug a RAG pipeline
- How to evaluate retrieval quality
- When frameworks help
- When custom implementations provide better control

This approach helps build practical understanding of production GenAI systems.