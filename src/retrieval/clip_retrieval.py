import numpy as np
import pandas as pd


# Load dataset and saved embeddings
df = pd.read_csv("data/raw/train.csv").head(2000).reset_index(drop=True)

embeddings = np.load(
    "data/processed/clip_image_embeddings.npy"
)

assert len(df) == len(embeddings), "Dataset and embeddings do not match"

print("Embedding shape:", embeddings.shape)


# Select the same eligible queries as TF-IDF
group_sizes = df.groupby("label_group")["label_group"].transform("size")

eligible_indices = df.index[group_sizes > 1].tolist()

query_indices = eligible_indices[:100]

hit_rates = []
precisions = []
recalls = []
reciprocal_ranks = []

k = 5


for query_index in query_indices:

    # Embeddings are already normalized
    # Dot product equals cosine similarity
    scores = embeddings @ embeddings[query_index]

    # Exclude query image itself
    scores[query_index] = -np.inf

    # Rank products by similarity
    ranked_indices = np.argsort(scores)[::-1]

    top_indices = ranked_indices[:k]

    query_group = df.loc[query_index, "label_group"]

    actual_indices = set(
        df.index[
            (df["label_group"] == query_group) &
            (df.index != query_index)
        ]
    )

    correct_matches = len(
        actual_indices.intersection(top_indices)
    )

    hit_rates.append(int(correct_matches > 0))

    precisions.append(correct_matches / k)

    recalls.append(correct_matches / len(actual_indices))

    for rank, idx in enumerate(ranked_indices, start=1):
        if idx in actual_indices:
            reciprocal_ranks.append(1 / rank)
            break


print("\n===== CLIP Image Retrieval Evaluation =====")

print("Total Queries:", len(query_indices))

print("Hit Rate@5:", round(np.mean(hit_rates), 4))

print("Precision@5:", round(np.mean(precisions), 4))

print("Recall@5:", round(np.mean(recalls), 4))

print("MRR:", round(np.mean(reciprocal_ranks), 4))