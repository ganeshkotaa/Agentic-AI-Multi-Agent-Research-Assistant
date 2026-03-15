# Multi-Agent Research Assistant

An end-to-end LangChain + Gemini research assistant for discovering, analyzing, and summarizing recent ArXiv papers on a user-defined topic.

## Features

- ArXiv retrieval for recent papers
- Multi-agent workflow with Retriever, Critic, Trend Analyzer, and Summarizer
- FAISS-backed semantic search over Gemini embeddings
- Research gaps, open problems, and future direction generation
- Streamlit interface for interactive exploration

## Project Structure

- `app/streamlit_app.py`: Streamlit UI
- `src/research_assistant/orchestrator.py`: end-to-end workflow
- `src/research_assistant/agents/`: agent implementations
- `src/research_assistant/services/`: ArXiv, vector store, and LLM services
- `src/research_assistant/models/`: shared data models

## Setup

1. Create and activate the virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Configure environment variables:

```powershell
Copy-Item .env.example .env
```

Then set `GOOGLE_API_KEY` in `.env`.

## Run

```powershell
$env:PYTHONPATH="src"
streamlit run app/streamlit_app.py
```

## Notes

- The app requires a valid Gemini API key for both embeddings and analysis.
- The default embedding model is `models/gemini-embedding-001`.
- The default chat model is `gemini-2.5-flash`.
- FAISS indexes are stored locally under `data/vector_store`.
- If Gemini output is unavailable, the retrieval layer still works and the app will report the issue clearly.
