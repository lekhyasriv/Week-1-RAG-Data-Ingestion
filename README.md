# Week-1-RAG-Data-Ingestion

A Retrieval-Augmented Generation (RAG) data ingestion pipeline for loading documents, preprocessing text, chunking, generating embeddings, and storing vectors in FAISS.

## Features

- Supports TXT, Markdown, and PDF documents.
- Five chunking strategies: fixed-size, recursive, token-based, Markdown-aware, and semantic.
- Text preprocessing and cleaning.
- Sentence Transformer embeddings.
- FAISS vector storage and similarity search.
- Persistent vector storage with embedding model metadata.
- Command-line interface for ingestion and search.
- Retrieval evaluation and chunking comparison experiments.
- Automated unit tests.

## Project Structure

```text
src/
├── document_loader/
├── preprocessing/
├── chunking/
├── embeddings/
├── vector_store/
└── pipeline/

data/
├── raw/
└── processed/

experiments/
tests/
evaluation_results/

main.py
requirements.txt
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/lekhyasriv/Week-1-RAG-Data-Ingestion.git
cd Week-1-RAG-Data-Ingestion
```

### 2. Create a virtual environment

    python -m venv venv
    source venv/bin/activate

### 3. Install dependencies

    pip install -r requirements.txt

## Usage

### Ingest documents

    python main.py ingest --input data/raw --strategy recursive --chunk-size 300 --overlap 40

Available strategies:

- fixed_size
- recursive
- token_based
- markdown
- semantic

### Search documents

    python main.py search --query "What is deep learning?" --top-k 3

The pipeline generates embeddings and stores them in a persistent FAISS vector store.

## Experiments

Two experiments are included:

- `experiments/compare_chunking.py` compares the five chunking strategies.
- `experiments/evaluate_retrieval.py` evaluates retrieval performance.

Evaluation metrics:

- Hit Rate@3
- Mean Reciprocal Rank (MRR)

The current retrieval evaluation uses 9 queries across 3 sample documents. All 9 expected documents were retrieved in the top 3, with an MRR of 1.0 on this test dataset.

## Testing

Run the test suite:

    python -m pytest

Current test status: 90 tests passed.

## Technologies

- Python
- Sentence Transformers
- FAISS
- Tiktoken
- Markdown-it-py
- PyPDF
- Pytest

## Evaluation Notes

- Retrieval evaluation was performed using 9 queries across 3 sample documents.
- All 9 expected documents were retrieved within the top 3 results.
- The evaluation achieved a Hit Rate@3 of 1.0 and an MRR of 1.0.
- Results are based on the current sample dataset.

## Future Scope

- Test the pipeline with larger document collections.
- Improve chunk boundary handling.
- Experiment with different embedding models.
- Explore advanced retrieval techniques.
