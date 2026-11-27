
# 📚 DocuMind AI

### Chat with your PDF documents using Retrieval-Augmented Generation (RAG).

DocuMind AI is an AI-powered document question-answering
application that allows users to upload PDF files and ask
questions about their content.

The application uses semantic search and Large Language
Models to retrieve relevant information and generate
context-based answers.

## 🚀 Features

- Upload PDF documents
- Extract text from PDF files
- Split documents into smaller chunks
- Generate vector embeddings
- Store embeddings in ChromaDB
- Perform semantic search
- Generate answers using Google Gemini
- Display source page references
- Maintain chat history during a session
- Handle questions not answered by the document

## 🛠️ Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini API
- ChromaDB
- PyPDF
- Google Generative AI Embeddings

## 🧠 RAG Architecture

1. Document Loading
2. Text Chunking
3. Embedding Generation
4. Vector Database Storage
5. Semantic Retrieval
6. LLM-based Answer Generation

## 📂 Project Structure

DocuMind-AI/
│
├── app.py
├── rag_pipeline.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md

## ⚙️ Installation

Clone the repository:

git clone https://github.com/Shivani-tech01/DocuMind-AI.git

Navigate to the project:

cd DocuMind-AI

Create virtual environment:

python -m venv venv

Activate environment on Windows:

.\venv\Scripts\Activate.ps1

Install dependencies:

pip install -r requirements.txt

Create a .env file:

GOOGLE_API_KEY=your_api_key
GEMINI_MODEL=your_supported_model

Run application:

streamlit run app.py

## 🔐 Environment Variables

GOOGLE_API_KEY: Google Gemini API key

GEMINI_MODEL: Supported Gemini chat model ID

Never upload your actual API key to GitHub.

## 🚀 Deployment

The application can be deployed using
Streamlit Community Cloud.

## 📌 Future Improvements

- Multi-document search
- Persistent vector storage
- Conversation memory
- Hybrid search
- Reranking
- User authentication
- RAG evaluation
- Better source citations

## 👩‍💻 Author

Shivani

GitHub: https://github.com/Shivani-tech01
