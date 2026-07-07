import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

pdf_path = BASE_DIR / "AI-details.pdf"

print("Loading PDF document...")
loader = PyPDFLoader(str(pdf_path))
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
all_splits = text_splitter.split_documents(docs)

print("Creating embeddings...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = InMemoryVectorStore.from_documents(all_splits, embeddings)


@tool
def retrieve_context(query: str):
    """Retrieve context from the PDF documents based on the query."""
    similar_docs = vectorstore.similarity_search(query, k=3)
    data = []
    for doc in similar_docs:
        data.append(
            f"content: {doc.page_content}\nsource: {doc.metadata.get('source', 'unknown')}"
        )
    return "\n\n".join(data)


api_key = os.getenv("GROQ_API_KEY")
if api_key:
    model = ChatGroq(model="qwen/qwen3-32b", reasoning_format="parsed", api_key=api_key)
else:
    print("GROQ_API_KEY not found. Running a fallback retrieval flow without the model.")
    model = None

query = input("Enter your question about the PDF: ").strip()
if not query:
    query = "What is AI according to the document?"

if model is None:
    print("Retrieved context:")
    print(retrieve_context.invoke(query))
else:
    prompt = "You are an agent who retrieves context from the PDF document."
    agent = create_agent(model, [retrieve_context], system_prompt=prompt)
    for step in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values",
    ):
        step["messages"][-1].pretty_print()