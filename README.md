# LangChain PDF RAG Example

This folder contains a small Python project that loads a PDF file and answers user questions from its content using LangChain, Hugging Face embeddings, and a Groq-powered chat model.

## Features
- Loads a local PDF file named `AI-details.pdf`
- Splits the PDF into chunks
- Creates embeddings with `sentence-transformers`
- Stores the chunks in an in-memory vector store
- Accepts a user question at runtime and answers it based on the PDF content

## Requirements
- Python 3.10+
- A virtual environment is recommended

## Setup
1. Create and activate a virtual environment
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add your Groq API key to the `.env` file:

```env
GROQ_API_KEY=your_api_key_here
```

## Run
```bash
python rag_1.py
```

When the script starts, it will prompt you to enter a question about the PDF.

## Files
- `rag_1.py` – main script
- `AI-details.pdf` – sample PDF used for retrieval
- `.env` – environment variables such as the Groq API key
- `requirements.txt` – Python dependencies
