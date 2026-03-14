import uuid
from typing import Dict, List

from langchain_community.vectorstores import Chroma
from langchain_classic.retrievers.multi_vector import MultiVectorRetriever
from langchain_community.embeddings import LlamaCppEmbeddings
from langchain_core.documents import Document
from langchain_core.stores import InMemoryStore

from app.config import get_settings


SETTINGS = get_settings()


class SingleSequenceLlamaCppEmbeddings(LlamaCppEmbeddings):
    """Wrapper that embeds one document at a time to avoid multi-sequence
    batch failures with BERT-style models (e.g. BGE) in llama.cpp."""

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self.embed_query(text) for text in texts]


def _build_retriever() -> MultiVectorRetriever:
    embedding_model = SingleSequenceLlamaCppEmbeddings(
        model_path=SETTINGS.embedding_model_path,
        n_ctx=SETTINGS.embedding_n_ctx,
    )

    vectorstore = Chroma(
        collection_name="multi_modal_rag",
        embedding_function=embedding_model,
    )

    store = InMemoryStore()
    return MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=store,
        id_key="doc_id",
    )


def create_embeddings_and_store_from_chunks(chunk_records: List[Dict]) -> MultiVectorRetriever:
    retriever = _build_retriever()
    id_key = retriever.id_key

    valid_records = []
    for record in chunk_records:
        if not isinstance(record, dict):
            continue
        content = (record.get("content") or "").strip()
        if not content:
            continue
        valid_records.append(record)

    if not valid_records:
        return retriever

    doc_ids = [str(uuid.uuid4()) for _ in valid_records]

    child_docs = []
    parent_docs = []
    for index, record in enumerate(valid_records):
        metadata = dict(record.get("metadata") or {})
        metadata[id_key] = doc_ids[index]

        document = Document(
            page_content=record["content"],
            metadata=metadata,
        )
        child_docs.append(document)
        parent_docs.append(document)

    retriever.vectorstore.add_documents(child_docs)
    retriever.docstore.mset(list(zip(doc_ids, parent_docs)))
    return retriever


def create_embeddings_and_store(text_chunks,table_chunks,image_summaries):
    records: List[Dict] = []
    chunk_index = 0

    for content in text_chunks:
        if not content:
            continue
        records.append(
            {
                "content": content,
                "metadata": {"chunk_index": chunk_index, "chunk_type": "text"},
            }
        )
        chunk_index += 1

    for content in table_chunks:
        if not content:
            continue
        records.append(
            {
                "content": content,
                "metadata": {"chunk_index": chunk_index, "chunk_type": "table"},
            }
        )
        chunk_index += 1

    for summary in image_summaries:
        if not summary:
            continue
        records.append(
            {
                "content": f"Image summary: {summary}",
                "metadata": {
                    "chunk_index": chunk_index,
                    "chunk_type": "image",
                    "image_summary": summary,
                },
            }
        )
        chunk_index += 1

    return create_embeddings_and_store_from_chunks(records)

