# DocQuery – Multi-Provider AI RAG Chatbot

**An intelligent document and web-based question-answering system powered by Retrieval-Augmented Generation (RAG).**

DocQuery is an AI-powered chatbot that allows users to upload documents or provide webpage URLs and interact with their content using natural language. It retrieves relevant information from the provided sources and generates context-aware responses using configurable AI providers.

## Features

- **Multi-Provider AI Integration** – Supports configurable AI providers such as Groq, Google Gemini, Hugging Face, and Cloudflare, depending on API availability and configuration.
- **Document Upload** – Upload and process PDF and TXT files.
- **Webpage Processing** – Provide HTTP/HTTPS URLs to extract and analyze webpage content.
- **Retrieval-Augmented Generation (RAG)** – Retrieves relevant information before generating answers.
- **Vector Database** – Uses ChromaDB to store and retrieve document embeddings.
- **Semantic Search** – Uses FastEmbed to generate embeddings and find contextually relevant content.
- **Document Question Answering** – Ask questions and receive answers based on uploaded documents.
- **Document Summarization** – Generate summaries of uploaded documents and webpage content.
- **Chat Interface** – Interact with your documents through a Streamlit-based interface.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Frontend | Streamlit |
| AI Integration | Groq, Google Gemini, Hugging Face, Cloudflare |
| RAG Framework | Custom RAG Pipeline |
| Vector Database | ChromaDB |
| Embedding Model | FastEmbed |
| Document Processing | PyPDF |
| Configuration | Python dotenv |

## Project Structure

```text
rag updated/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/R-R-Anitha/DocQuery-Multi-Provider-RAG-Chatbot.git
```

### 2. Navigate to the Project Directory

```bash
cd DocQuery-Multi-Provider-RAG-Chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Environment Variables

Create a `.env` file in the project root directory using `.env.example` as a template.

Add the API keys for the providers you intend to use:

```env
GROQ_API_KEY=your_groq_api_key
GEMINI_API_KEY=your_gemini_api_key
HF_TOKEN=your_huggingface_token
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id
```

Configure only the providers supported by your application code.

**Security Note:** Never upload your `.env` file or expose API keys publicly.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## How It Works

```text
User Uploads PDF / TXT or Provides URL
                  |
                  v
          Content Extraction
                  |
                  v
             Text Chunking
                  |
                  v
          Embedding Generation
                  |
                  v
             ChromaDB
                  |
                  v
            User Question
                  |
                  v
          Semantic Retrieval
                  |
                  v
       Relevant Context Retrieval
                  |
                  v
          AI Language Model
                  |
                  v
          Context-Aware Answer
```

## Environment Variables

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Groq API authentication |
| `GEMINI_API_KEY` | Google Gemini API authentication |
| `HF_TOKEN` | Hugging Face API authentication |
| `CLOUDFLARE_API_TOKEN` | Cloudflare API authentication |
| `CLOUDFLARE_ACCOUNT_ID` | Cloudflare account identification |

API requirements depend on the selected provider and the features enabled in the application.

## Future Enhancements

- Persistent conversation history and chat management.
- Additional AI model integrations.
- Improved document retrieval and ranking.
- Image generation integration.
- Enhanced user interface and experience.
- Deployment for public access.

## Author

**Anitha Ramaraj**

- GitHub: [R-R-Anitha](https://github.com/R-R-Anitha)
- Project: [DocQuery – Multi-Provider AI RAG Chatbot](https://github.com/R-R-Anitha/DocQuery-Multi-Provider-RAG-Chatbot)

---

*DocQuery – Making information accessible through intelligent document interaction.*
