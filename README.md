# AI Document Q&A System (RAG)

A Retrieval-Augmented Generation (RAG) application that lets users upload any PDF and ask natural language questions about its content, with answers grounded strictly in the document.

## Features
- Upload any PDF through a web interface
- Automatic text chunking and embedding
- Semantic search via FAISS vector store
- LLM-powered answers using Groq (Llama 3.3 70B)
- Chat-style interface with conversation history
- Refuses to answer if the information isn't in the document (no hallucination)

## Tech Stack
- Python 3.11
- LangChain (LCEL chain composition)
- Groq API (Llama 3.3 70B)
- FAISS (vector database)
- HuggingFace Sentence Transformers (embeddings)
- Streamlit (web interface)

## How It Works
1. PDF is loaded and split into overlapping text chunks
2. Each chunk is converted into a vector embedding
3. Embeddings are stored in a FAISS vector index
4. User's question is embedded and matched against the index to retrieve the most relevant chunks
5. Retrieved chunks + question are passed to the LLM, which answers using only that context

## Installation

1. Clone the repository
git clone https://github.com/idreesakhtar123/document-qa-rag.git
cd document-qa-rag

2. Create virtual environment
python -m venv venv
venv\Scripts\activate

3. Install dependencies
pip install -r requirements.txt

4. Add your Groq API key
Create a .env file in the root folder:
GROQ_API_KEY=your_key_here

5. Run the app
streamlit run app.py

## Project Structure
app.py            - Streamlit web application
rag_app.py        - Command-line version of the RAG system
requirements.txt  - Project dependencies

## Author
Idrees Akhtar - AI Engineer
UET Taxila, 2024