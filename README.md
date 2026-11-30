# PDF Question Answering with OpenRouter

This project is a Streamlit-based web application that allows users to upload a PDF file, create vector embeddings with **NVIDIA Nemotron 3.5 Embed 8B**, and ask questions about the document using **Baidu ERNIE 5.5 Flash**. Both models are called through **[OpenRouter](https://openrouter.ai)**'s OpenAI-compatible API. The app leverages **LangChain** for document processing, embeddings, and question-answering, and **FAISS** for similarity search.

---

## Features

- **PDF Upload**: Users can upload a PDF file for processing.
- **Vector Embeddings**: The app creates vector embeddings for the uploaded PDF using `nvidia/nemotron-3.5-embed-8b:free` via OpenRouter and stores them in an in-memory FAISS index.
- **Question Answering**: Users can ask questions about the document, and the app answers using `baidu/ernie-5.5-flash-preview:free` via OpenRouter.
- **Document Similarity Search**: The app displays the relevant parts of the document that were used to generate the answer.

---

## Technology Stack

- **Frontend**: Streamlit
- **Model gateway**: OpenRouter (via `langchain-openai`)
- **LLM**: Baidu ERNIE 5.5 Flash (`baidu/ernie-5.5-flash-preview:free`)
- **Embeddings**: NVIDIA Nemotron 3.5 Embed 8B (`nvidia/nemotron-3.5-embed-8b:free`)
- **Vector store**: FAISS
- **Framework**: LangChain 1.x (LCEL)

---

## Prerequisites

1. **Python 3.11 or higher** installed.
2. **OpenRouter API Key**: Create one at [openrouter.ai/keys](https://openrouter.ai/keys). The default models are free.

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/Kush-fanta/PDF-Reader.git
   cd PDF-Reader
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up your API key** (see [Secrets](#secrets) below), or enter it in the sidebar when the app starts.

---

## Secrets

The app reads these keys:

| Key | Used for |
| --- | --- |
| `OPENROUTER_API_KEY` | LLM and embeddings |
| `OPENROUTER_MODEL` *(optional)* | Override the chat model (default `baidu/ernie-5.5-flash-preview:free`) |
| `OPENROUTER_EMBED_MODEL` *(optional)* | Override the embedding model (default `nvidia/nemotron-3.5-embed-8b:free`) |

- **Locally:** copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your key (the file is git-ignored). Environment variables with the same names also work.
- **Streamlit Community Cloud:** paste the same `KEY = "value"` lines into *App settings → Secrets*.
- **Hugging Face Spaces:** add `OPENROUTER_API_KEY` under *Settings → Variables and secrets*; Spaces expose secrets as environment variables, which the app reads.
- If no key is configured, the app asks for it in the sidebar.

---

## Usage

1. **Run the Streamlit app**:
   ```bash
   streamlit run document_reader.py
   ```

2. **Enter your API key** in the sidebar if you haven't configured it as a secret.

3. **Upload a PDF**:
   - Use the file uploader to upload a PDF file.

4. **Create Vector Embeddings**:
   - Click the "Create Vector Embeddings" button to process the PDF and generate embeddings.

5. **Ask Questions**:
   - Enter your question in the text input field and press Enter. The app will provide an answer based on the content of the PDF.

6. **View Results**:
   - The app displays the answer and the relevant parts of the document that were used to generate the answer.

---

## Project Structure

```
PDF-Reader/
├── document_reader.py                 # Main Streamlit application
├── README.md                          # Project documentation
├── requirements.txt                   # List of dependencies
├── .streamlit/secrets.toml.example    # Template for .streamlit/secrets.toml
└── .github/workflows/main.yml         # Syncs main to the Hugging Face Space
```

---

## Customization

- **Change models**: set `OPENROUTER_MODEL` and/or `OPENROUTER_EMBED_MODEL` (in secrets or the environment) to any model ID listed on [OpenRouter](https://openrouter.ai/models). No code changes are needed.

---
## Acknowledgments

- **OpenRouter**: For a single OpenAI-compatible API in front of many models.
- **Baidu** and **NVIDIA**: For the ERNIE 5.5 Flash and Nemotron Embed models.
- **LangChain**: For simplifying document processing and question-answering workflows.

---
