
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.ingestion import IngestionPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


DATASET_PATH = PROJECT_ROOT / "evaluation_results/retrieval_dataset.json"
STORE_PATH = PROJECT_ROOT / "data/processed/faiss_store"
OUTPUT_PATH = PROJECT_ROOT / "evaluation_results/retrieval_metrics.json"


def evaluate():

    with open(DATASET_PATH, encoding="utf-8") as file:
        dataset = json.load(file)

    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    pipeline = IngestionPipeline()
    pipeline.load(STORE_PATH)

    recall_scores = []
    reciprocal_ranks = []

    for item in dataset:

        query = item["query"]
        expected_source = item["expected_source"]

        results = pipeline.search(query, top_k=3)

        retrieved_sources = [
            result["metadata"]["file_name"]
            for result in results
        ]

        relevant_ranks = [
            rank
            for rank, source in enumerate(retrieved_sources, start=1)
            if source == expected_source
        ]

        recall = 1.0 if relevant_ranks else 0.0
        reciprocal_rank = (
            1.0 / relevant_ranks[0]
            if relevant_ranks
            else 0.0
        )

        recall_scores.append(recall)
        reciprocal_ranks.append(reciprocal_rank)

        print(f"\nQuery: {query}")
        print(f"Expected source: {expected_source}")
        print(f"Retrieved sources: {retrieved_sources}")
        print(f"Recall@3: {recall}")
        print(f"Reciprocal Rank: {reciprocal_rank}")

    metrics = {
        "total_queries": len(dataset),
        "recall_at_3": sum(recall_scores) / len(recall_scores),
        "mean_reciprocal_rank": (
            sum(reciprocal_ranks) / len(reciprocal_ranks)
        )
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\n========== FINAL METRICS ==========")
    print(json.dumps(metrics, indent=4))
    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    evaluate()
