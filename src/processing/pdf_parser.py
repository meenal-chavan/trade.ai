"""
Document parser for SEC filings.
Handles PDF and HTML formats using LangChain loaders.
Produces a list of Document chunks with metadata.
"""

import logging
import re
from pathlib import Path
from typing import Union

import yaml
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_filing(
    file_path: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    metadata: dict | None = None,
) -> list[Document]:
    """
    Load and chunk a single filing (PDF or HTML).
    Returns a list of LangChain Document objects with metadata.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error("File not found: %s", file_path)
        return []

    suffix = path.suffix.lower()
    try:
        if suffix == ".pdf":
            docs = PyPDFLoader(str(path)).load()
        else:
            # Read bytes and decode with UTF-8; fall back to latin-1 for older EDGAR files
            raw = path.read_bytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
            clean = BeautifulSoup(text, "html.parser").get_text(separator="\n")
            docs = [Document(page_content=clean, metadata={})]
    except Exception as e:
        logger.error("Failed to load %s: %s", file_path, e)
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    if metadata:
        for chunk in chunks:
            chunk.metadata.update(metadata)

    logger.debug("Parsed %s → %d chunks", path.name, len(chunks))
    return chunks


def parse_filing_from_config(
    file_path: str,
    metadata: dict | None = None,
    config_path: str = "config.yaml",
) -> list[Document]:
    cfg = _load_config(config_path)
    proc = cfg["processing"]
    return parse_filing(
        file_path,
        chunk_size=proc["chunk_size"],
        chunk_overlap=proc["chunk_overlap"],
        metadata=metadata,
    )


def get_full_text(chunks: list[Document]) -> str:
    return "\n\n".join(c.page_content for c in chunks)
