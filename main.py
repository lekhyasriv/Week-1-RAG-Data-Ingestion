
import argparse
from pathlib import Path

from src.pipeline.ingestion import IngestionPipeline


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def ingest_documents(args):
    pipeline = IngestionPipeline(
        strategy=args.strategy,
        chunk_size=args.chunk_size,
        overlap=args.overlap
    )

    input_path = Path(args.input)

    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        files = sorted(
            file for file in input_path.iterdir()
            if file.is_file()
            and file.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Input path not found: {input_path}")

    if not files:
        raise ValueError("No supported documents found.")

    for file in files:
        result = pipeline.ingest(file)

        print(f"\nFile: {result['file_name']}")
        print(f"Strategy: {result['strategy']}")
        print(f"Chunks created: {result['total_chunks']}")
        print(f"Embedding dimension: {result['embedding_dimension']}")

    pipeline.save(args.store)
    print(f"\nVector store saved to: {args.store}")


def search_documents(args):
    pipeline = IngestionPipeline()
    pipeline.load(args.store)

    results = pipeline.search(args.query, top_k=args.top_k)

    print("\nSearch Results:")

    for rank, result in enumerate(results, start=1):
        print(f"\nResult {rank}")
        print(f"Score: {result['score']:.4f}")
        print(f"Text: {result['text']}")
        print(f"Metadata: {result['metadata']}")


def main():
    parser = argparse.ArgumentParser(
        description="RAG Data Ingestion and Retrieval Pipeline"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    ingest_parser = subparsers.add_parser("ingest")
    ingest_parser.add_argument("--input", required=True)
    ingest_parser.add_argument(
        "--strategy",
        choices=[
            "fixed_size",
            "recursive",
            "token_based",
            "markdown",
            "semantic"
        ],
        default="recursive"
    )
    ingest_parser.add_argument("--chunk-size", type=int, default=500)
    ingest_parser.add_argument("--overlap", type=int, default=50)
    ingest_parser.add_argument(
        "--store",
        default="data/processed/faiss_store"
    )
    ingest_parser.set_defaults(func=ingest_documents)

    search_parser = subparsers.add_parser("search")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument(
        "--store",
        default="data/processed/faiss_store"
    )
    search_parser.set_defaults(func=search_documents)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
