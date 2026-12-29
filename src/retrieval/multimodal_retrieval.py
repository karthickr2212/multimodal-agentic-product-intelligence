import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

df = pd.read_csv("data/raw/train.csv").head(2000).reset_index(drop=True)


# --------------------------------------------------
# 2. Load image and text embeddings
# --------------------------------------------------

image_embeddings = np.load(
    "data/processed/clip_image_embeddings.npy"
)

text_embeddings = np.load(
    "data/processed/clip_text_embeddings.npy"
)

print("Image embedding shape:", image_embeddings.shape)
print("Text embedding shape:", text_embeddings.shape)

assert len(df) == len(image_embeddings) == len(text_embeddings), (
    "Dataset and embeddings must contain the same number of products."
)


# --------------------------------------------------
# 3. Select the same 100 eligible queries
# --------------------------------------------------

label_counts = df["label_group"].value_counts()

eligible_indices = [
    idx
    for idx in range(len(df))
    if label_counts[df.iloc[idx]["label_group"]] > 1
]

query_indices = eligible_indices[:100]

top_k = 5


# --------------------------------------------------
# 4. Evaluation function
# --------------------------------------------------

def evaluate_retrieval(alpha):

    hit_rates = []
    precisions = []
    recalls = []
    reciprocal_ranks = []

    for query_idx in query_indices:

        query_label = df.iloc[query_idx]["label_group"]

        # Image cosine similarity
        image_scores = (
            image_embeddings @ image_embeddings[query_idx]
        )

        # Text cosine similarity
        text_scores = (
            text_embeddings @ text_embeddings[query_idx]
        )

        # Weighted multimodal fusion
        similarities = (
            alpha * image_scores
            + (1 - alpha) * text_scores
        )

        # Exclude the query product itself
        similarities[query_idx] = -np.inf

        # Retrieve top 5 most similar products
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        # Check retrieved products against ground truth
        matches = (
            df.iloc[top_indices]["label_group"].values
            == query_label
        )

        relevant_retrieved = np.sum(matches)

        # Total relevant products excluding the query itself
        total_relevant = label_counts[query_label] - 1

        # Hit Rate@5
        hit_rates.append(int(relevant_retrieved > 0))

        # Precision@5
        precisions.append(relevant_retrieved / top_k)

        # Recall@5
        recalls.append(relevant_retrieved / total_relevant)

        # Reciprocal Rank
        match_positions = np.where(matches)[0]

        if len(match_positions) > 0:
            reciprocal_ranks.append(
                1 / (match_positions[0] + 1)
            )
        else:
            reciprocal_ranks.append(0)

    return {
        "Image Weight": alpha,
        "Text Weight": 1 - alpha,
        "Hit Rate@5": np.mean(hit_rates),
        "Precision@5": np.mean(precisions),
        "Recall@5": np.mean(recalls),
        "MRR": np.mean(reciprocal_ranks)
    }


# --------------------------------------------------
# 5. Evaluate different fusion weights
# --------------------------------------------------

weights = [0.2, 0.5, 0.8]

results = []

for alpha in weights:

    result = evaluate_retrieval(alpha)

    results.append(result)

    print(
        f"\n===== Multimodal Retrieval Evaluation "
        f"(Image: {alpha:.0%}, Text: {1-alpha:.0%}) ====="
    )

    print("Total Queries:", len(query_indices))
    print(f"Hit Rate@5: {result['Hit Rate@5']:.4f}")
    print(f"Precision@5: {result['Precision@5']:.4f}")
    print(f"Recall@5: {result['Recall@5']:.4f}")
    print(f"MRR: {result['MRR']:.4f}")


# --------------------------------------------------
# 6. Compare fusion configurations
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\n===== Fusion Weight Comparison =====")

print(results_df.to_string(index=False))    