# Smart AI Agent - Hero Xtreme 250R

A sophisticated RAG (Retrieval-Augmented Generation) chatbot designed to answer questions about the Hero Xtreme 250R bike using a PDF document. This agent utilizes Google's **Gemini 2.5 Flash** model and maintains conversational memory for a natural user experience.

## Features

- **🧠 Smart AI Agent**: Powered by `gemini-2.5-flash` for high-intelligence responses.
- **💬 Conversational Memory**: Remembers context from previous messages, allowing for follow-up questions.
- **📄 RAG Architecture**: Uses LangChain and FAISS for accurate information retrieval from the `xtreme_250r.pdf`.
- **💻 Streamlit Interface**: Clean and responsible web interface for easy interaction.

## Prerequisites

- Python 3.10+
- Google API Key (with access to Gemini models)

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd <repository-folder>
   ```

2. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   # Windows
   .\venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

1. Rename `.env.example` to `.env`:
   ```bash
   mv .env.example .env
   # or manually rename in file explorer
   ```
2. Open `.env` and add your Google API Key:
   ```env
   GOOGLE_API_KEY=your_actual_api_key_here
   ```

## Usage

Run the Streamlit application:
```bash
python -m streamlit run app.py
```

## Project Structure

- `app.py`: Main Streamlit application entry point.
- `rag_backend.py`: Logic for PDF processing, vector store creation, and RAG chain setup.
- `requirements.txt`: Python package dependencies.
- `xtreme_250r.pdf`: Source document for the chatbot.
