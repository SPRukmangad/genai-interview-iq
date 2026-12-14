# Retrieval-Augmented Generation

Retrieval-Augmented Generation, or RAG, is an architecture that combines information retrieval with a generative language model.

The purpose of RAG is to provide relevant external knowledge to an LLM at inference time.

## RAG Pipeline

A typical RAG pipeline contains the following stages:

1. Document ingestion
2. Text extraction
3. Document cleaning
4. Chunking
5. Embedding generation
6. Vector indexing
7. Query embedding
8. Similarity search
9. Retrieval
10. Optional reranking
11. Context construction
12. LLM generation

## Document Ingestion

Document ingestion is the process of collecting knowledge from different sources.

Common document formats include:

- PDF
- Markdown
- HTML
- Text files
- Databases
- APIs

The ingestion pipeline extracts text and metadata from these sources.

## Chunking

Large documents are divided into smaller chunks.

Common chunking strategies include:

- Fixed-size chunking
- Recursive chunking
- Semantic chunking
- Sentence-based chunking

Chunk size affects retrieval quality.

Very large chunks may contain irrelevant information.

Very small chunks may lose important context.

Chunk overlap can preserve context between neighboring chunks.

## Embeddings

Embeddings convert text into numerical vector representations.

Semantically similar text should produce vectors that are close together in vector space.

An embedding model is used for both:

- Document chunks
- User queries

Using compatible embeddings is important because retrieval compares query vectors with document vectors.

## Vector Database

Embeddings are stored in a vector database.

Common vector databases include:

- FAISS
- Chroma
- Qdrant
- Pinecone
- Weaviate
- Milvus

The vector database performs similarity search.

## Retrieval

When a user asks a question:

1. The query is converted into an embedding.
2. The embedding is compared with stored document embeddings.
3. The most relevant chunks are retrieved.
4. The retrieved chunks are passed to the language model.

Common similarity metrics include:

- Cosine similarity
- Dot product
- Euclidean distance

## Reranking

Initial vector search may return documents that are semantically similar but not the most relevant.

A reranker can reorder the retrieved documents.

The typical architecture becomes:

Query
→ Retriever
→ Top K documents
→ Reranker
→ Best documents
→ LLM

## Context Augmentation

Retrieved documents are inserted into the LLM prompt.

Example:

Context:
{retrieved_documents}

Question:
{user_question}

Answer using only the provided context.

## Generation

The LLM receives:

- User question
- Retrieved context
- System instructions

The model generates an answer grounded in the retrieved information.

## Advantages of RAG

- Provides external knowledge
- Reduces hallucinations
- Supports knowledge updates
- Avoids frequent model retraining
- Allows domain-specific knowledge

## Challenges

- Poor chunking
- Poor retrieval
- Irrelevant context
- Context window limitations
- Latency
- Embedding quality
- Hallucination
- Retrieval failure

## Evaluation

RAG systems should evaluate:

- Retrieval relevance
- Context precision
- Context recall
- Answer correctness
- Faithfulness
- Hallucination rate
- Latency