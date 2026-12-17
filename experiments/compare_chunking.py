

import time
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.ingestion import IngestionPipeline
from src.chunking.registry import available_chunkers
from src.chunking.registry import available_chunkers
from src.pipeline.ingestion import IngestionPipeline



RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATASET_PATH = PROJECT_ROOT / "evaluation_results" / "retrieval_dataset.json"
OUTPUT_PATH = PROJECT_ROOT / "evaluation_results" / "chunking_comparison.json"

CHUNK_SIZE = 300
OVERLAP = 40
TOP_K = 3


def evaluate_strategy(strategy, files, dataset):

    print(f"\nRunning strategy: {strategy}")

    start_time = time.perf_counter()

    pipeline = IngestionPipeline(
        strategy=strategy,
        chunk_size=CHUNK_SIZE,
        overlap=OVERLAP
    )

    total_chunks = 0

    for file_path in files:
        result = pipeline.ingest(file_path)
        total_chunks += result["total_chunks"]

    ingestion_time = time.perf_counter() - start_time

    hits = 0
    reciprocal_ranks = []

    for item in dataset:

        results = pipeline.search(
            item["query"],
            top_k=TOP_K
        )

        expected_source = item["expected_source"]

        relevant_ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if result["metadata"].get("file_name") == expected_source
        ]

        if relevant_ranks:
            hits += 1
            reciprocal_ranks.append(1 / relevant_ranks[0])
        else:
            reciprocal_ranks.append(0)

    hit_rate = hits / len(dataset) if dataset else 0
    mrr = (
        sum(reciprocal_ranks) / len(dataset)
        if dataset else 0
    )

    return {
        "strategy": strategy,
        "total_chunks": total_chunks,
        "ingestion_time_seconds": round(ingestion_time, 3),
        "hit_rate_at_3": round(hit_rate, 4),
        "mrr": round(mrr, 4)
    }


def main():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    files = sorted(
        file for file in RAW_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in {".txt", ".md", ".pdf"}
    )

    if not files:
        raise ValueError("No supported documents found.")

    results = []

    for strategy in available_chunkers():

        result = evaluate_strategy(
            strategy,
            files,
            dataset
        )

        results.append(result)

        print(result)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\n========== COMPARISON SUMMARY ==========")

    print(
        f"{'Strategy':<15}"
        f"{'Chunks':<12}"
        f"{'Time (s)':<12}"
        f"{'Hit@3':<12}"
        f"{'MRR':<12}"
    )

    for result in results:
        print(
            f"{result['strategy']:<15}"
            f"{result['total_chunks']:<12}"
            f"{result['ingestion_time_seconds']:<12}"
            f"{result['hit_rate_at_3']:<12}"
            f"{result['mrr']:<12}"
        )

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
