import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load the API key from .env file
load_dotenv()

print("Step 1: Loading PDF...")
loader = PyPDFLoader("document.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} pages")

print("\nStep 2: Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

print("\nStep 3: Creating embeddings and vector store...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
print("Vector store ready!")

print("\nStep 4: Connecting to Groq LLM...")
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

print("\nStep 5: Building the RAG chain...")

# This prompt template tells the LLM exactly how to use the retrieved context
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the following context:

{context}

Question: {question}

If the answer is not in the context, say "I cannot find that in the document."
""")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# This is the modern LangChain way to build a chain using the | (pipe) operator
# Think of it like a pipeline: retrieve context -> fill prompt -> call LLM -> parse output
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\n✅ Ready! Ask questions about your PDF (type 'quit' to exit)\n")

while True:
    question = input("You: ")
    if question.lower() == "quit":
        break
    
    answer = rag_chain.invoke(question)
    print(f"\nAI: {answer}\n")