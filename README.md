# AI University Student Assistant Prototype

A beautiful, functional, and self-contained Streamlit prototype for an AI University Student Assistant web application. It features automated syllabus task scheduling, a context-aware RAG course notes chatbot, and an interactive quiz generator.

---

## 🛠️ Features

1. **Academic Planner (SQLite)**: Stores courses and scheduling tasks. Parsed syllabus timelines are inserted dynamically.
2. **Context-Aware Study Assistant (RAG)**: Indexes course materials (notes/summaries) into a vector store (ChromaDB with a pure-Python zero-dependency custom fallback) and queries them to answer user questions using the active Course ID.
3. **Structured Quiz Generator**: Generates 3-question multiple-choice quizzes from indexed course materials using LLM JSON Mode. Features interactive stateful progression, score evaluation, and explanations.
4. **Mock LLM Mode**: Includes a fully-functional local simulation engine allowing testing of the syllabus parser, RAG chat, and quiz generator offline **without any API Keys**.

---

## 📦 Setup & Installation

### 1. Prerequisites
Make sure you have **Python 3.9 - 3.12** installed on your system.

### 2. Install Dependencies
Navigate to the project folder and run:
```bash
pip install -r requirements.txt
```

> **Note on ChromaDB**:
> Standard ChromaDB requires C++ compiler build tools on Windows. If ChromaDB fails to install or load, the application will automatically fall back to `SimpleVectorStore`—a zero-dependency, pure-Python vector database that handles vector searches and cosine similarity out of the box!

---

## 🚀 Running the Application

Launch the Streamlit dashboard by running:
```bash
streamlit run app.py
```

Streamlit will automatically host the application locally and open a new tab in your web browser (typically at `http://localhost:8501`).

---

## ⚙️ How to Configure AI Providers

In the Streamlit sidebar, you can select from three orchestration options:
- **Mock (Local Offline)** *(Default)*: Runs completely offline with no configuration needed. Excellent for testing.
- **Google Gemini**: Uses `gemini-1.5-flash` or `gemini-1.5-pro`. Paste your API key in the password field.
- **OpenAI**: Uses `gpt-3.5-turbo` or `gpt-4o`. Paste your OpenAI key in the password field.

---

## 📁 File Structure

- `app.py`: Streamlit frontend application interface, styling, and session-state management.
- `database.py`: CRUD interfaces for SQLite managing courses, tasks, quizzes, and questions.
- `rag_engine.py`: Document semantic splitting and dual-engine Vector Database manager.
- `ai_orchestrator.py`: Orchestrates structured prompts, API integration, and mock response generators.
- `requirements.txt`: Package dependency list.
