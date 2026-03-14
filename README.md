
# Local Rag using llama.cpp for markdown file.

This project is a local Retrieval-Augmented Generation (RAG) app for your markdown notes.

Current status: text-based RAG with markdown is working.

## What it does

- Reads markdown files from `test_md/`
- Chunks and embeds content
- Stores/reuses vectors in `stored_db/markdown_chroma/`
- Retrieves relevant chunks and answers questions in a local chat UI

## Configuration

Main settings are in `config.json`:

- model paths
- markdown source folder
- vector DB location
- context sizes

You can change paths/models there without editing Python code.

## Run

From project root:

Download and install llama.cpp

install dependencies using 

```bash
pip install -r requirements.txt
```
Download the models in gguf format and store in models directory.

add markdown file in test_md dir
```bash

python app/main.py
```

In the UI, choose database mode:

- `use`: use existing vector DB
- `new`: rebuild from scratch
- `update`: refresh indexed markdown content

## Project structure

```
app/
	main.py        # app entry + RAG flow
	create_db.py   # markdown indexing and vector DB prep
	ui.py          # Tkinter chat UI
	config.py      # loads config.json

pdf_handler/
	chunking.py    # markdown parsing/chunking used by indexing

vector_database_utils/
	vector_handler.py # embedding/vector helper logic

generation/
	generate.py    # standalone generation helper

models/          # local GGUF models
test_md/         # markdown notes to index
stored_db/       # persisted vector database
config.json      # centralized project settings
```

![alt text](image.png)