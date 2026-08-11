# Dr. Query — Conversational Medical RAG Assistant

Dr. Query is a production-ready, conversational Retrieval-Augmented Generation (RAG) assistant designed to answer medical questions using curated medical data. The application utilizes a Flask backend and a modern web frontend with dynamic, client-provided API key verification for complete privacy and cost control.

---

## Architecture & Workflow

Dr. Query uses a conversational RAG pipeline to ensure that medical answers are grounded in trusted data and can handle follow-up context smoothly:

1. **Query Input**: The user provides a question in the chat interface.
2. **Contextualization**: The user's query and the client-side conversation history are passed to LangChain's `create_history_aware_retriever`. The model re-formulates a standalone search query if the prompt references previous turns.
3. **Similarity Search**: The standalone query is embedded using Hugging Face embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and matched against the Pinecone vector index.
4. **Augmented Generation**: The retrieved text chunks are formatted into a prompt along with the conversation history and sent to the dynamic `ChatOpenAI` instance (using the user's secure API key) to generate a concise, accurate response.

---

## Tech Stack

- **Frontend**: Clean CSS, jQuery, and Bootstrap for a fully responsive, dark-mode glassmorphic chat interface.
- **Backend Framework**: Flask (Python)
- **RAG & Orchestration**: LangChain, `langchain-openai`, `langchain-pinecone`
- **Embeddings Model**: Hugging Face Hub (`sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Database**: Pinecone
- **Production Server**: Gunicorn

---

## Project Structure

```
├── app.py                # Flask main application & API routes
├── requirements.txt      # Python dependencies
├── setup.py              # Packaging configuration
├── store_index.py        # Script to index medical PDF data into Pinecone
├── template.sh           # Initial project creation helper script
├── src/
│   ├── __init__.py
│   ├── helper.py         # PDF processing and Hugging Face embedding loader
│   └── prompt.py         # System prompt definition
├── static/
│   └── style.css         # UI styles (glassmorphism/dark theme)
└── templates/
    └── chat.html         # Main chatbot user interface
```

---

## Setup & Local Development

### 1. Prerequisites
- Python 3.10+
- A Pinecone account and API key with a configured index named `medical-chatbot` containing your embedded medical data.

### 2. Installation
Clone the repository:
```bash
git clone <repository-url>
cd medical-chatbot
```

Create and activate a virtual environment:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate
```

Install the dependencies:
```bash
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the root directory and add your Pinecone API key. **Do not add your OpenAI API key here**, as the application requires users to supply their own key through the UI to run queries:

```env
PINECONE_API_KEY="your-pinecone-api-key-here"
```

> [!WARNING]
> Never commit your `.env` file to version control. The `.gitignore` in this repository is pre-configured to exclude it.

### 4. Indexing Data (Optional)
If you have new medical documents (PDFs) in the `data/` folder and need to index/update your Pinecone database:
```bash
python store_index.py
```

### 5. Running the Application Locally
Run the Flask development server:
```bash
python app.py
```
The application will be available at `http://localhost:8080`.

---

## OpenAI API-Key Security Policy

To prevent unauthorized or run-away API costs, Dr. Query requires end-users to supply their own OpenAI API key directly through the secure password input field at the top of the interface.
- **No Persistence**: The key is held strictly in browser memory and passed in the headers of each individual network request.
- **No Logging**: The server does not print, log, or persist user API keys anywhere. It uses the key dynamically to instantiate the `ChatOpenAI` client for the current request context only.

---

## Render Production Deployment

Dr. Query is pre-configured to deploy seamlessly on **Render** as a native **Python Web Service** (no Docker required).

### Render Configurations

1. **Build Command**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start Command**:
   ```bash
   gunicorn app:app
   ```

3. **Required Environment Variables**:
   In the Render environment settings, configure the following key:
   - `PINECONE_API_KEY` (with your secret Pinecone key)
