# 🧠 RepoMind — GitHub RAG Assistant

<p align="center">

<img src="https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python">
<img src="https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit">
<img src="https://img.shields.io/badge/FAISS-Vector%20Search-00A67E?style=for-the-badge">
<img src="https://img.shields.io/badge/BM25-Hybrid%20Search-purple?style=for-the-badge">
<img src="https://img.shields.io/badge/FlashRank-Reranking-orange?style=for-the-badge">
<img src="https://img.shields.io/badge/Groq-LLM-black?style=for-the-badge">

</p>

<p align="center">

### 🚀 Ask Questions. Understand Code. Explore Repositories.

**RepoMind is an advanced Retrieval-Augmented Generation (RAG) assistant that analyzes GitHub repositories and answers questions about their source code using semantic search, keyword search, reranking, and LLM-powered generation.**

</p>

---

## 🌟 Overview

Understanding a large GitHub repository can be difficult.

Developers often need to search through multiple files to find:

- Where a particular model is used
- Which algorithms are implemented
- Where a function is defined
- How different components interact
- Which files contain relevant code

**RepoMind solves this problem by turning a GitHub repository into an intelligent, searchable knowledge base.**

Simply provide a GitHub repository URL and ask questions about the code.

```text
GitHub Repository
       ↓
File Filtering
       ↓
Code Chunking
       ↓
Embeddings
       ↓
FAISS Vector Search
       +
BM25 Keyword Search
       ↓
Hybrid Retrieval
       ↓
FlashRank Reranking
       ↓
Relevant Context
       ↓
Groq LLM
       ↓
🤖 AI Answer + Sources
