import hashlib
import os
import shutil
from dataclasses import dataclass
from typing import Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from config import get_settings
from pdf_handler.chunking import parse_md_file
from vector_database_utils.vector_handler import SingleSequenceLlamaCppEmbeddings

SETTINGS = get_settings()
TEST_MD_DIR = SETTINGS.markdown_dir
PERSIST_DIRECTORY = SETTINGS.persist_directory
COLLECTION_NAME = SETTINGS.collection_name


@dataclass
class DatabaseBuildResult:
    vectorstore: Chroma
    mode: str
    persist_directory: str
    files_indexed: int
    chunks_indexed: int
    image_chunks: int


def get_embedding_model() -> SingleSequenceLlamaCppEmbeddings:
    return SingleSequenceLlamaCppEmbeddings(
        model_path=SETTINGS.embedding_model_path,
        n_ctx=SETTINGS.embedding_n_ctx,
    )


def get_vectorstore(persist_directory: str = PERSIST_DIRECTORY) -> Chroma:
    os.makedirs(persist_directory, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embedding_model(),
        persist_directory=persist_directory,
    )


def discover_markdown_files(md_dir: str = TEST_MD_DIR) -> List[str]:
    if not os.path.isdir(md_dir):
        return []

    markdown_files: List[str] = []
    for root, _, files in os.walk(md_dir):
        for name in files:
            if name.lower().endswith(".md"):
                markdown_files.append(os.path.join(root, name))
    return sorted(markdown_files)


def _stable_doc_id(record: Dict) -> str:
    metadata = record.get("metadata") or {}
    source_file = metadata.get("source_file", "")
    chunk_index = metadata.get("chunk_index", "")
    chunk_type = metadata.get("chunk_type", "")
    content = record.get("content", "")
    raw = f"{source_file}|{chunk_index}|{chunk_type}|{content}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def build_chunk_records(md_dir: str = TEST_MD_DIR) -> Tuple[List[Dict], int]:
    markdown_files = discover_markdown_files(md_dir)
    all_records: List[Dict] = []
    seen_ids = set()

    for md_file in markdown_files:
        chunk_records, _ = parse_md_file(md_file)
        for record in chunk_records:
            if not isinstance(record, dict) or not (record.get("content") or "").strip():
                continue
            doc_id = _stable_doc_id(record)
            if doc_id in seen_ids:
                continue
            record_metadata = dict(record.get("metadata") or {})
            record_metadata["doc_id"] = doc_id
            all_records.append({"content": record["content"], "metadata": record_metadata})
            seen_ids.add(doc_id)

    image_chunks = sum(
        1 for record in all_records if (record.get("metadata") or {}).get("chunk_type") == "image"
    )
    return all_records, image_chunks


def _records_to_documents(chunk_records: List[Dict]) -> Tuple[List[Document], List[str]]:
    documents: List[Document] = []
    ids: List[str] = []

    for record in chunk_records:
        metadata = dict(record.get("metadata") or {})
        doc_id = metadata.pop("doc_id")
        documents.append(Document(page_content=record["content"], metadata=metadata))
        ids.append(doc_id)

    return documents, ids


def _has_persisted_db(persist_directory: str) -> bool:
    if not os.path.isdir(persist_directory):
        return False
    return any(os.scandir(persist_directory))


def _delete_existing_source_docs(vectorstore: Chroma, source_files: List[str]) -> None:
    collection = getattr(vectorstore, "_collection", None)
    if collection is None:
        return

    for source_file in source_files:
        result = collection.get(where={"source_file": source_file}, include=[])
        ids = result.get("ids", []) if result else []
        if ids:
            collection.delete(ids=ids)


def prepare_vector_db(mode: str, md_dir: str = TEST_MD_DIR, persist_directory: str = PERSIST_DIRECTORY) -> DatabaseBuildResult:
    mode = mode.lower().strip()
    if mode not in {"use", "new", "update"}:
        raise ValueError("mode must be one of: use, new, update")

    db_exists = _has_persisted_db(persist_directory)

    if mode == "use":
        if not db_exists:
            return prepare_vector_db("new", md_dir=md_dir, persist_directory=persist_directory)
        vectorstore = get_vectorstore(persist_directory)
        files_indexed = len(discover_markdown_files(md_dir))
        collection = getattr(vectorstore, "_collection", None)
        chunks_indexed = collection.count() if collection is not None else 0
        return DatabaseBuildResult(
            vectorstore=vectorstore,
            mode="use",
            persist_directory=persist_directory,
            files_indexed=files_indexed,
            chunks_indexed=chunks_indexed,
            image_chunks=0,
        )

    if mode == "new" and os.path.isdir(persist_directory):
        shutil.rmtree(persist_directory)

    vectorstore = get_vectorstore(persist_directory)
    chunk_records, image_chunks = build_chunk_records(md_dir)
    documents, ids = _records_to_documents(chunk_records)

    if mode == "update":
        source_files = sorted({doc.metadata.get("source_file", "") for doc in documents if doc.metadata.get("source_file")})
        _delete_existing_source_docs(vectorstore, source_files)

    if documents:
        vectorstore.add_documents(documents=documents, ids=ids)

    if hasattr(vectorstore, "persist"):
        vectorstore.persist()

    return DatabaseBuildResult(
        vectorstore=vectorstore,
        mode=mode,
        persist_directory=persist_directory,
        files_indexed=len(discover_markdown_files(md_dir)),
        chunks_indexed=len(documents),
        image_chunks=image_chunks,
    )
