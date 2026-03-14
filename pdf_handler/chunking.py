import base64
import os
import re
from typing import Dict, List, Set, Tuple
from urllib.request import urlopen

import easyocr
import fitz  # PyMuPDF
from IPython.display import Image, display
from llama_cpp import Llama
from markdown_it import MarkdownIt
from unstructured.partition.pdf import partition_pdf

ocr_reader = easyocr.Reader(["en"], gpu=False)


def chunking_pdf(file_path: str):
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()

    doc_length = len(text)
    min_chars = 1000
    max_chars = max(min_chars, doc_length // 20)

    combine_under_n_chars = max(500, max_chars // 2)
    new_after_n_chars = max(2000, max_chars * 2)
    chunks = partition_pdf(
        filename=file_path,
        infer_table_structure=True,
        strategy="fast",
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=True,
        chunking_strategy="by_title",
        max_characters=max_chars,
        combine_text_under_n_chars=combine_under_n_chars,
        new_after_n_chars=new_after_n_chars,
    )

    text_chunks = divide_chunks_category(chunks, "CompositeElement")
    table_chunks = divide_chunks_category(chunks, "Table")
    image_chunks_b64 = get_images_base64(chunks)
    image_summaries = summarize_images(image_chunks_b64) if image_chunks_b64 else []
    return text_chunks, table_chunks, image_summaries


def divide_chunks_category(chunks, category: str):
    category_chunks = []
    for chunk in chunks:
        if category in str(type(chunk)):
            category_chunks.append(chunk)
    return category_chunks


def get_images_base64(chunks) -> List[str]:
    images_b64 = []
    for chunk in chunks:
        if "CompositeElement" in str(type(chunk)) and getattr(chunk.metadata, "orig_elements", None):
            for element in chunk.metadata.orig_elements:
                if "Image" in str(type(element)) and getattr(element.metadata, "image_base64", None):
                    images_b64.append(element.metadata.image_base64)
    return images_b64


def show_image(b64_string: str):
    img_data = base64.b64decode(b64_string)
    display(Image(data=img_data))


def ocr_images(images_b64: List[str]) -> List[str]:
    texts = []
    for image_b64 in images_b64:
        img_data = base64.b64decode(image_b64)
        import io

        import numpy as np
        from PIL import Image as PILImage

        pil_img = PILImage.open(io.BytesIO(img_data)).convert("RGB")
        img_array = np.array(pil_img)
        result = ocr_reader.readtext(img_array, detail=0)
        texts.append(" ".join(result))
    return texts


def summarize_images(images_b64: List[str]) -> List[str]:
    llm = Llama(
        model_path="models/llava-v1.6-mistral-7b.Q4_K_M.gguf",
        mmproj_path="models/mmproj-model-f16.gguf",
        n_ctx=4096,
       
    )

    prompt_template = (
        "Describe the image in detail. For context, the image is part of a technical "
        "document. Be specific about key visual content, graphs, and labels."
    )

    summaries = []
    for image in images_b64:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_template},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image}"},
                    },
                ],
            }
        ]
        
        response = llm.create_chat_completion(messages=messages, max_tokens=300, temperature=0.2)
        summary = response["choices"][0]["message"]["content"]
        print(f"[image] Summary: {summary}")
        summaries.append(summary)

    return summaries


def _download_image_base64(url: str) -> str:
    try:
        image_bytes = urlopen(url).read()
        return base64.b64encode(image_bytes).decode("utf-8")
    except Exception:
        return ""


def _resolve_image_to_base64(image_src: str, base_dir: str) -> str:
    if image_src.startswith("http://") or image_src.startswith("https://"):
        return _download_image_base64(image_src)

    local_path = os.path.join(base_dir, image_src)
    if os.path.exists(local_path):
        with open(local_path, "rb") as file:
            return base64.b64encode(file.read()).decode("utf-8")
    return ""


def _flush_buffer_as_chunks(
    chunks: List[Dict],
    source_file: str,
    heading_path: str,
    text_buffer: List[str],
    chunk_index: int,
    max_chars: int,
) -> int:
    full_text = "\n".join([line for line in text_buffer if line.strip()]).strip()
    if not full_text:
        return chunk_index

    start = 0
    text_length = len(full_text)
    while start < text_length:
        end = min(start + max_chars, text_length)
        piece = full_text[start:end].strip()
        if piece:
            chunks.append(
                {
                    "content": piece,
                    "metadata": {
                        "source_file": source_file,
                        "chunk_index": chunk_index,
                        "heading_path": heading_path,
                        "chunk_type": "text",
                    },
                }
            )
            chunk_index += 1
        start = end

    return chunk_index


def _parse_heading(line: str, heading_stack: List[str]) -> str:
    heading_match = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
    if not heading_match:
        return " > ".join(heading_stack)

    level = len(heading_match.group(1))
    title = heading_match.group(2).strip()

    while len(heading_stack) >= level:
        heading_stack.pop()
    heading_stack.append(title)

    return " > ".join(heading_stack)


def parse_md_file(
    file_path: str,
    max_depth: int = 10,
    depth: int = 0,
    chunk_index_start: int = 0,
    _processed_files: Set[str] = None,
) -> Tuple[List[Dict], int]:
    if _processed_files is None:
        _processed_files = set()

    abs_path = os.path.abspath(file_path)
    if depth > max_depth or abs_path in _processed_files or not os.path.exists(abs_path):
        return [], chunk_index_start

    _processed_files.add(abs_path)

    with open(abs_path, "r", encoding="utf-8") as file:
        md_text = file.read()

    lines = md_text.splitlines()
    heading_stack: List[str] = []
    chunks: List[Dict] = []
    text_buffer: List[str] = []
    chunk_index = chunk_index_start
    max_chars = 1200

    image_pattern = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")

    for line in lines:
        stripped = line.strip()

        if re.match(r"^#{1,6}\s+", stripped):
            chunk_index = _flush_buffer_as_chunks(
                chunks,
                abs_path,
                " > ".join(heading_stack),
                text_buffer,
                chunk_index,
                max_chars,
            )
            text_buffer = []
            _parse_heading(stripped, heading_stack)
            continue

        image_matches = list(image_pattern.finditer(line))
        if image_matches:
            chunk_index = _flush_buffer_as_chunks(
                chunks,
                abs_path,
                " > ".join(heading_stack),
                text_buffer,
                chunk_index,
                max_chars,
            )
            text_buffer = []

            for match in image_matches:
                alt_text = match.group(1).strip()
                image_src = match.group(2).strip()
                image_b64 = _resolve_image_to_base64(image_src, os.path.dirname(abs_path))

                if image_b64:
                    image_summary = summarize_images([image_b64])[0]
                else:
                    image_summary = f"Image reference found but could not load image: {image_src}"

                heading_path = " > ".join(heading_stack)
                image_content = (
                    f"Image summary: {image_summary}\n"
                    f"Alt text: {alt_text or 'N/A'}\n"
                    f"Section: {heading_path or 'N/A'}"
                )

                chunks.append(
                    {
                        "content": image_content,
                        "metadata": {
                            "source_file": abs_path,
                            "chunk_index": chunk_index,
                            "heading_path": heading_path,
                            "chunk_type": "image",
                            "image_src": image_src,
                            "image_summary": image_summary,
                            "alt_text": alt_text,
                        },
                    }
                )
                chunk_index += 1

            line_without_images = image_pattern.sub(" ", line).strip()
            if line_without_images:
                text_buffer.append(line_without_images)
            continue

        text_buffer.append(line)

    chunk_index = _flush_buffer_as_chunks(
        chunks,
        abs_path,
        " > ".join(heading_stack),
        text_buffer,
        chunk_index,
        max_chars,
    )

    md = MarkdownIt()
    tokens = md.parse(md_text)
    for token in tokens:
        if token.type != "inline" or not token.children:
            continue
        for child in token.children:
            if child.type != "link_open":
                continue
            href = child.attrs.get("href", "") if child.attrs else ""
            if not href or href.startswith("http://") or href.startswith("https://"):
                continue
            if not href.lower().endswith(".md"):
                continue

            linked_file = os.path.abspath(os.path.join(os.path.dirname(abs_path), href))
            if os.path.exists(linked_file):
                child_chunks, chunk_index = parse_md_file(
                    linked_file,
                    max_depth=max_depth,
                    depth=depth + 1,
                    chunk_index_start=chunk_index,
                    _processed_files=_processed_files,
                )
                chunks.extend(child_chunks)

    return chunks, chunk_index


def create_chunks(file_path: str):
    lower = file_path.lower()
    if lower.endswith(".pdf"):
        return chunking_pdf(file_path)
    if lower.endswith(".md"):
        chunks, _ = parse_md_file(file_path)
        return chunks
    raise ValueError(f"Unsupported file type for chunking: {file_path}")
