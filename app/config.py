import json
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG_PATH = os.path.join(PROJECT_ROOT, "config.json")


@dataclass(frozen=True)
class Settings:
    chat_model_path: str
    embedding_model_path: str
    markdown_dir: str
    persist_directory: str
    chat_n_ctx: int
    embedding_n_ctx: int
    collection_name: str


def _resolve_path(value: str) -> str:
    if os.path.isabs(value):
        return value
    return os.path.join(PROJECT_ROOT, value)


def _load_raw_config() -> Dict[str, Any]:
    config_path = os.environ.get("RAG_CONFIG_PATH", DEFAULT_CONFIG_PATH)
    with open(config_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    config = _load_raw_config()

    models = config.get("models", {})
    paths = config.get("paths", {})
    llm = config.get("llm", {})
    vectorstore = config.get("vectorstore", {})

    return Settings(
        chat_model_path=_resolve_path(models["chat_model"]),
        embedding_model_path=_resolve_path(models["embedding_model"]),
        markdown_dir=_resolve_path(paths.get("markdown_dir", "test_md")),
        persist_directory=_resolve_path(paths.get("persist_directory", "stored_db/markdown_chroma")),
        chat_n_ctx=int(llm.get("chat_n_ctx", 4096)),
        embedding_n_ctx=int(llm.get("embedding_n_ctx", 512)),
        collection_name=str(vectorstore.get("collection_name", "markdown_rag")),
    )
