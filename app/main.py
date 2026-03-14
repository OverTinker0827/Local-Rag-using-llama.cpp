import os
import subprocess
import sys
import webbrowser
from typing import Dict, List

os.environ["LLAMA_LOG"] = "0"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

from llama_cpp import Llama

from config import get_settings
from create_db import prepare_vector_db
from ui import launch_ui


class RagApplication:
    def __init__(self):
        self.vectorstore = None
        self.retriever = None
        self._llm = None
        self.settings = get_settings()

    def prepare_database(self, mode: str) -> Dict:
        result = prepare_vector_db(mode)
        self.vectorstore = result.vectorstore
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})
        return {
            "mode": result.mode,
            "persist_directory": result.persist_directory,
            "files_indexed": result.files_indexed,
            "chunks_indexed": result.chunks_indexed,
            "image_chunks": result.image_chunks,
        }

    def _get_llm(self) -> Llama:
        if self._llm is None:
            self._llm = Llama(
                model_path=self.settings.chat_model_path,
                n_ctx=self.settings.chat_n_ctx,
   
                verbose=False,
            )
        return self._llm

    def _ensure_database(self):
        if self.retriever is None:
            self.prepare_database("use")

    def _doc_to_payload(self, doc) -> Dict:
        metadata = doc.metadata or {}
        return {
            "page_content": doc.page_content,
            "source_file": metadata.get("source_file", "N/A"),
            "chunk_index": metadata.get("chunk_index", "N/A"),
            "chunk_type": metadata.get("chunk_type", "N/A"),
            "heading_path": metadata.get("heading_path", "N/A"),
            "image_summary": metadata.get("image_summary", ""),
            "image_src": metadata.get("image_src", ""),
        }

    def _resolve_image_path(self, doc) -> str:
        metadata = doc.metadata or {}
        image_src = (metadata.get("image_src") or "").strip()
        source_file = (metadata.get("source_file") or "").strip()

        if not image_src:
            return ""
        if image_src.startswith("http://") or image_src.startswith("https://"):
            return image_src

        image_path = os.path.abspath(os.path.join(os.path.dirname(source_file), image_src))
        if os.path.exists(image_path):
            return image_path
        return ""

    def _open_retrieved_images(self, docs: List) -> List[str]:
        opened_images: List[str] = []
        for doc in docs:
            metadata = doc.metadata or {}
            if metadata.get("chunk_type") != "image":
                continue

            target = self._resolve_image_path(doc)
            if not target:
                continue

            if target.startswith("http://") or target.startswith("https://"):
                webbrowser.open(target)
                opened_images.append(target)
            else:
                subprocess.Popen(["xdg-open", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                opened_images.append(target)
        return opened_images

    def _build_context(self, docs: List) -> str:
        blocks = []
        for index, doc in enumerate(docs, start=1):
            metadata = doc.metadata or {}
            blocks.append(
                "\n".join(
                    [
                        f"Context {index}",
                        f"source_file: {metadata.get('source_file', 'N/A')}",
                        f"chunk_index: {metadata.get('chunk_index', 'N/A')}",
                        f"chunk_type: {metadata.get('chunk_type', 'N/A')}",
                        f"heading_path: {metadata.get('heading_path', 'N/A')}",
                        f"content: {doc.page_content}",
                    ]
                )
            )
        return "\n\n".join(blocks)

    def _generate_answer(self, query: str, docs: List) -> str:
        if not docs:
            return "I could not find relevant context in the stored markdown data."

        context = self._build_context(docs)
        llm = self._get_llm()
        response = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant helping user interact with their notes. The context given to you is a context retrieved from the user's notes. The question is what the user wants to know. Retrieve relevant information from the input_text to answer the question and provide a concise answer."
                        "If the input_text does not contain relevant information, say you don't know. Always use the provided context and do not make up any information."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Question: {query}\n\n"
                        f"Context:\n{context}\n\n"
                        "Give a concise answer, then list the most relevant source file and section."
                    ),
                },
            ],
            max_tokens=400,
            temperature=0.2,
        )
        return response["choices"][0]["message"]["content"].strip()

    def ask(self, query: str) -> Dict:
        self._ensure_database()
        docs = self.retriever.invoke(query)
        opened_images = self._open_retrieved_images(docs)
        answer = self._generate_answer(query, docs)
        return {
            "answer": answer,
            "results": [self._doc_to_payload(doc) for doc in docs],
            "opened_images": opened_images,
        }


def main():
    launch_ui(RagApplication())


if __name__ == "__main__":
    main()
