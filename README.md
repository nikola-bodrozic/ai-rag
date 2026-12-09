# RAG for PDF docs using Gemini

A RAG (Retrieval-Augmented Generation) pipeline. 

## Prerequisites
- Docker and Docker Compose
- Google Gemini API Key
- Hugging Face key

## Install and run

Put PDF files in the `data/` folder.

Create `.env` from `.env.sample` and put your keys:

```
GOOGLE_API_KEY=
HF_TOKEN=
```

Bring up the Docker stack:

```sh
docker compose up -d --build
```

In the `pdf-bot` container:

```sh
python rag.py
```
This sends a question and relevant chunks from Qdrant to the Google Gemini model in the cloud and receives an answer.

Alternatively:

```sh
python rag_local_ai.py
```
This runs local RAG with a downloaded AI model. No data is sent over the internet.

Both process PDFs, create/update/delete collections in the Qdrant vector database, and start a shell so the AI can answer questions based on the processed PDFs. If `data/` contains no PDFs, the scripts exit without connecting to Qdrant or loading models.

