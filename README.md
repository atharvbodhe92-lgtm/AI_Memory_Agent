# Self-Learning AI Agent

A persistent, self-learning personal AI assistant built with **Google Gemini**, **Mem0**, **Qdrant**, and **Streamlit**.

## Features
- Automatic memory extraction and semantic recall across sessions
- Local persistent vector storage using Qdrant
- Interactive web interface with a live **Agent Memory** sidebar

## Tech Stack
- Python
- Google GenAI (`gemini-3.5-flash-lite` & `gemini-embedding-001`)
- Mem0
- Qdrant
- Streamlit

## Run Locally
1. Create and activate a virtual environment (`venv`).
2. Install dependencies:
   ```bash
   pip install mem0ai google-genai python-dotenv streamlit