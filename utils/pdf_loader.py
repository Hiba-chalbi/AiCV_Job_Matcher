from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
import shutil
from dotenv import load_dotenv

load_dotenv()

_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        print("Chargement du modèle MinLM...")
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )
        print("Modèle MinLM prêt.")
    return _embeddings


def load_pdf_as_text(pdf_path: str) -> str:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return "\n".join([doc.page_content for doc in documents])


def load_and_index_cvs(cv_paths: list, collection_name: str = "cvs") -> Chroma:
    print(f"Indexation de {len(cv_paths)} CV(s)...")
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

    for pdf_path in cv_paths:
        cv_name = os.path.basename(pdf_path)
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()
        for doc in documents:
            doc.metadata["cv_name"] = cv_name
            doc.metadata["source"] = pdf_path
        chunks = text_splitter.split_documents(documents)
        all_chunks.extend(chunks)
        print(f"  {cv_name} → {len(chunks)} chunks")

    db_directory = f"./data/{collection_name}_chroma"

    # Supprimer l'ancienne base pour repartir à zéro
    if os.path.exists(db_directory):
        shutil.rmtree(db_directory)
        print(f"Ancienne ChromaDB CVs supprimée")

    os.makedirs(db_directory, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=all_chunks,
        embedding=get_embeddings(),
        persist_directory=db_directory,
        collection_name=collection_name
    )
    vector_store.persist()
    print(f"Nouvelle ChromaDB CVs créée dans {db_directory}")
    return vector_store


def load_and_index_job_description(jd_path: str) -> Chroma:
    print("Indexation de la Job Description...")
    loader = PyPDFLoader(jd_path)
    documents = loader.load()
    for doc in documents:
        doc.metadata["type"] = "job_description"

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)

    db_directory = "./data/jd_chroma"

    #Supprimer l'ancienne base pour repartir à zéro
    if os.path.exists(db_directory):
        shutil.rmtree(db_directory)
        print(f"Ancienne ChromaDB JD supprimée")

    os.makedirs(db_directory, exist_ok=True)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        persist_directory=db_directory,
        collection_name="job_description"
    )
    vector_store.persist()
    print(f"Nouvelle ChromaDB JD créée dans {db_directory}")
    return vector_store