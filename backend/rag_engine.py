
import os
import tempfile
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")


def key_env_name() -> str:
    return "GOOGLE_API_KEY" if LLM_PROVIDER == "gemini" else "GROQ_API_KEY"


def model_name() -> str:
    return GEMINI_MODEL if LLM_PROVIDER == "gemini" else GROQ_MODEL

PROMPT = PromptTemplate.from_template(
    """You are a helpful assistant. Answer the question using ONLY
the context provided below. If the answer is not in the
context, say "I couldn't find that in the document."

Context:
{context}

Question:
{question}

Answer:"""
)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    # Loaded once and reused. Loading it on every upload is slow.
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def get_llm():
    api_key = os.getenv(key_env_name())
    if not api_key:
        raise RuntimeError(f"{key_env_name()} is not set")

    if LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=GEMINI_MODEL, google_api_key=api_key, temperature=0.3
        )
    if LLM_PROVIDER == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=GROQ_MODEL, api_key=api_key, temperature=0.3)
    raise RuntimeError(f"Unknown LLM_PROVIDER '{LLM_PROVIDER}'. Use 'groq' or 'gemini'.")


def load_and_split_pdf(pdf_bytes: bytes):
    """Return a list of text chunks (LangChain Documents) from PDF bytes."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_bytes)
        tmp_path = tmp.name
    try:
        documents = PyPDFLoader(tmp_path).load()
    finally:
        os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    # Pages with no text (for example scanned images) give empty chunks.
    return [c for c in chunks if c.page_content.strip()]


def create_vector_store(chunks) -> FAISS:
    return FAISS.from_documents(chunks, get_embeddings())


def answer_question(vector_store: FAISS, question: str):
    """Retrieve the best chunks once, then ask the LLM. Returns (answer, docs)."""
    docs = vector_store.similarity_search(question, k=TOP_K)
    context = "\n\n".join(d.page_content for d in docs)
    chain = PROMPT | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, docs
