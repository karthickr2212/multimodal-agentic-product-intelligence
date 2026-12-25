import json

from pathlib import Path

import numpy as np
import pandas as pd


# ----------------------------------
# Configuration
# ----------------------------------

DATA_PATH = "data/raw/train.csv"

EMBEDDINGS_PATH = (
    "data/processed/clip_text_embeddings.npy"
)

REPORT_PATH = (
    "data/processed/evaluation_report.json"
)

NUM_PRODUCTS = 2000

NUM_QUERIES = 100

TOP_K = 5

CURRENT_THRESHOLD = 0.75

THRESHOLDS = [
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
]


# ----------------------------------
# Evaluation Dataset
# ----------------------------------

def prepare_queries(df):

    """
    Select queries that have at least one
    matching product in the catalogue.
    """

    group_sizes = df["label_group"].value_counts()

    eligible_queries = df.index[
        df["label_group"].map(group_sizes) > 1
    ].tolist()

    return eligible_queries[:NUM_QUERIES]


# ----------------------------------
# Retrieval Evaluation
# ----------------------------------

def evaluate_retrieval(
    df,
    embeddings,
    query_indices,
):

    hit_rates = []
    precisions = []
    recalls = []
    reciprocal_ranks = []

    for query_idx in query_indices:

        query_group = df.iloc[query_idx][
            "label_group"
        ]

        scores = embeddings @ embeddings[query_idx]

        scores[query_idx] = -np.inf

        top_indices = np.argsort(
            scores
        )[-TOP_K:][::-1]

        relevant = (
            df.iloc[top_indices]["label_group"]
            == query_group
        ).to_numpy()

        # Exclude query itself from ground truth
        total_relevant = (
            df["label_group"] == query_group
        ).sum() - 1

        # Hit Rate@5
        hit_rates.append(
            int(relevant.any())
        )

        # Precision@5
        precisions.append(
            relevant.sum() / TOP_K
        )

        # Recall@5
        recalls.append(
            relevant.sum() / total_relevant
        )

        # Reciprocal Rank
        matching_ranks = np.where(relevant)[0]

        if len(matching_ranks) > 0:

            reciprocal_ranks.append(
                1 / (matching_ranks[0] + 1)
            )

        else:

            reciprocal_ranks.append(0)

    return {
        "num_queries": len(query_indices),

        "hit_rate_at_5": float(
            np.mean(hit_rates)
        ),

        "precision_at_5": float(
            np.mean(precisions)
        ),

        "recall_at_5": float(
            np.mean(recalls)
        ),

        "mrr": float(
            np.mean(reciprocal_ranks)
        ),
    }


# ----------------------------------
# Threshold Evaluation
# ----------------------------------

def evaluate_threshold(
    df,
    embeddings,
    query_indices,
    threshold,
):

    true_positives = 0
    false_positives = 0
    retrieved_relevant = 0

    accepted_candidates = 0

    queries_with_candidates = 0

    for query_idx in query_indices:

        query_group = df.iloc[query_idx][
            "label_group"
        ]

        scores = embeddings @ embeddings[query_idx]

        scores[query_idx] = -np.inf

        top_indices = np.argsort(
            scores
        )[-TOP_K:][::-1]

        top_scores = scores[top_indices]

        relevant = (
            df.iloc[top_indices]["label_group"]
            == query_group
        ).to_numpy()

        # Relevant products retrieved before
        # threshold filtering
        retrieved_relevant += relevant.sum()

        # Apply similarity threshold
        accepted = top_scores >= threshold

        accepted_relevance = relevant[accepted]

        accepted_candidates += accepted.sum()

        if accepted.any():
            queries_with_candidates += 1

        true_positives += accepted_relevance.sum()

        false_positives += (
            (~accepted_relevance).sum()
        )

    # Candidate-level precision
    if true_positives + false_positives > 0:

        precision = (
            true_positives
            / (true_positives + false_positives)
        )

    else:
        precision = 0

    # Recall relative to relevant products
    # already retrieved within top K
    if retrieved_relevant > 0:

        recall = (
            true_positives / retrieved_relevant
        )

    else:
        recall = 0

    # F1 score
    if precision + recall > 0:

        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

    else:
        f1 = 0

    coverage = (
        queries_with_candidates
        / len(query_indices)
    )

    return {
        "threshold": threshold,
        "precision": float(precision),
        "recall_within_top_k": float(recall),
        "f1": float(f1),
        "coverage": float(coverage),
        "accepted_candidates": int(
            accepted_candidates
        ),
    }


# ----------------------------------
# Display Functions
# ----------------------------------

def display_retrieval_metrics(metrics):

    print("\nRetrieval Evaluation")

    print("-" * 45)

    print(
        f"Queries: "
        f"{metrics['num_queries']}"
    )

    print(
        f"Hit Rate@5: "
        f"{metrics['hit_rate_at_5']:.4f}"
    )

    print(
        f"Precision@5: "
        f"{metrics['precision_at_5']:.4f}"
    )

    print(
        f"Recall@5: "
        f"{metrics['recall_at_5']:.4f}"
    )

    print(
        f"MRR: "
        f"{metrics['mrr']:.4f}"
    )


def display_threshold_metrics(results):

    print(
        "\nThreshold | Precision | Recall | F1 | Coverage"
    )

    print("-" * 65)

    for result in results:

        print(
            f"{result['threshold']:^9.2f} | "
            f"{result['precision']:^9.4f} | "
            f"{result['recall_within_top_k']:^6.4f} | "
            f"{result['f1']:^6.4f} | "
            f"{result['coverage']:^8.4f}"
        )


# ----------------------------------
# Main Evaluation Pipeline
# ----------------------------------

def main():

    print("\nLoading evaluation dataset...")

    df = pd.read_csv(
        DATA_PATH
    ).head(NUM_PRODUCTS).reset_index(drop=True)

    embeddings = np.load(
        EMBEDDINGS_PATH
    )

    if len(df) != len(embeddings):

        raise ValueError(
            "Dataset and embeddings "
            "have different lengths."
        )

    print(
        f"Catalogue size: {len(df)}"
    )

    print(
        f"Embedding shape: {embeddings.shape}"
    )

    # Prepare evaluation queries
    query_indices = prepare_queries(df)

    if len(query_indices) < NUM_QUERIES:

        raise ValueError(
            "Not enough eligible queries."
        )

    # Retrieval evaluation
    retrieval_metrics = evaluate_retrieval(
        df,
        embeddings,
        query_indices,
    )

    display_retrieval_metrics(
        retrieval_metrics
    )

    # Split calibration and validation
    midpoint = len(query_indices) // 2

    calibration_queries = query_indices[:midpoint]

    validation_queries = query_indices[midpoint:]

    print("\nCalibration queries:", len(calibration_queries))

    print("Validation queries:", len(validation_queries))

    # Threshold calibration
    print("\nThreshold Calibration")

    calibration_results = []

    for threshold in THRESHOLDS:

        result = evaluate_threshold(
            df,
            embeddings,
            calibration_queries,
            threshold,
        )

        calibration_results.append(result)

    display_threshold_metrics(
        calibration_results
    )

    # Select threshold using F1
    best_result = max(
        calibration_results,
        key=lambda result: (
            result["f1"],
            result["precision"],
        ),
    )

    best_threshold = best_result["threshold"]

    print(
        f"\nBest calibration threshold: "
        f"{best_threshold}"
    )

    # Evaluate selected threshold
    # on separate validation queries

    validation_result = evaluate_threshold(
        df,
        embeddings,
        validation_queries,
        best_threshold,
    )

    current_result = evaluate_threshold(
        df,
        embeddings,
        validation_queries,
        CURRENT_THRESHOLD,
    )

    print("\nValidation Results")

    display_threshold_metrics(
        [current_result, validation_result]
    )

    # Save evaluation report
    report = {

        "catalogue_size": len(df),

        "top_k": TOP_K,

        "retrieval_metrics": retrieval_metrics,

        "calibration_results": calibration_results,

        "selected_threshold": best_threshold,

        "current_threshold_validation": current_result,

        "selected_threshold_validation": validation_result,
    }

    Path(REPORT_PATH).parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print(
        f"\nEvaluation report saved to: "
        f"{REPORT_PATH}"
    )


if __name__ == "__main__":

    main()