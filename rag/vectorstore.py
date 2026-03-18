"""
Vector store helpers: load PDFs, chunk, embed, and persist FAISS indices.
"""

import os
import tempfile
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_pdfs_from_paths(pdf_paths: List[str]) -> List[Document]:
    """Load and concatenate pages from a list of PDF file paths."""
    docs: List[Document] = []
    for path in pdf_paths:
        docs.extend(PyPDFLoader(path).load())
    return docs


def chunk_documents(
    docs: List[Document],
    chunk_size: int = 600,
    chunk_overlap: int = 150,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def build_vectorstore(
    chunks: List[Document],
    embedding_model: str = "text-embedding-3-large",
) -> FAISS:
    embeddings = OpenAIEmbeddings(model=embedding_model)
    return FAISS.from_documents(chunks, embeddings)


def build_retriever(vector_store: FAISS, k: int = 4):
    return vector_store.as_retriever(search_kwargs={"k": k})


def save_uploaded_files(uploaded_files) -> List[str]:
    """
    Persist Streamlit UploadedFile objects to a temp directory.

    Returns
    -------
    List[str]
        Absolute paths to saved files.
    """
    tmp_dir = tempfile.mkdtemp(prefix="self_rag_")
    paths: List[str] = []
    for uf in uploaded_files:
        dest = Path(tmp_dir) / uf.name
        dest.write_bytes(uf.read())
        paths.append(str(dest))
    return paths


def process_uploaded_pdfs(
    uploaded_files,
    embedding_model: str = "text-embedding-3-large",
    chunk_size: int = 600,
    chunk_overlap: int = 150,
    k: int = 4,
):
    """
    End-to-end helper: save → load → chunk → embed → retriever.

    Parameters
    ----------
    uploaded_files : list of Streamlit UploadedFile

    Returns
    -------
    (retriever, n_chunks, file_names)
    """
    paths = save_uploaded_files(uploaded_files)
    docs  = load_pdfs_from_paths(paths)
    chunks = chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    vs = build_vectorstore(chunks, embedding_model=embedding_model)
    retriever = build_retriever(vs, k=k)
    file_names = [uf.name for uf in uploaded_files]
    return retriever, len(chunks), file_names
