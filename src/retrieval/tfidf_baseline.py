import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# 1. Load the dataset
df = pd.read_csv("data/raw/train.csv")

# Use a smaller dataset for initial testing
df = df.head(2000).reset_index(drop=True)


# 2. Convert product titles into vectors
vectorizer = TfidfVectorizer(
    stop_words="english"
)

tfidf_matrix = vectorizer.fit_transform(df["title"])

print("TF-IDF Matrix Shape:", tfidf_matrix.shape)


# 3. Select a query product
group_sizes = df.groupby("label_group")["label_group"].transform("size")

query_index = df.index[group_sizes > 1][0]
# Find actual matching products within the subset
query_group = df.loc[query_index, "label_group"]

actual_matches = df[
    (df["label_group"] == query_group)
    & (df.index != query_index)
]

print("\nActual matching products in subset:")
print(actual_matches[["title", "label_group"]])

query_vector = tfidf_matrix[query_index]


# 4. Calculate similarity
similarity_scores = cosine_similarity(
    query_vector,
    tfidf_matrix
).flatten()

query_group = df.loc[query_index, "label_group"]

actual_indices = df[
    (df["label_group"] == query_group) &
    (df.index != query_index)
].index

sorted_indices = np.argsort(similarity_scores)[::-1]

print("\nActual Product Retrieval Details:")

for idx in actual_indices:
    rank = np.where(sorted_indices == idx)[0][0] + 1

    print("Title:", df.loc[idx, "title"])
    print("Similarity:", round(similarity_scores[idx], 4))
    print("Rank:", rank)
# 5. Retrieve top 5 similar products
top_indices = similarity_scores.argsort()[::-1]

top_indices = [
    index for index in top_indices
    if index != query_index
][:5]


# 6. Display results
print("\nQuery Product:")
print(df.loc[query_index, "title"])

print("\nRetrieved Products:")

for rank, index in enumerate(top_indices, start=1):

    print(f"\nRank: {rank}")
    print("Title:", df.loc[index, "title"])
    print("Similarity:", round(similarity_scores[index], 4))

    is_match = (
        df.loc[query_index, "label_group"]
        == df.loc[index, "label_group"]
    )

    print("Actual Match:", is_match)

    # Evaluate TF-IDF retrieval across multiple queries

group_sizes = df.groupby("label_group")["label_group"].transform("size")

eligible_indices = df.index[group_sizes > 1].tolist()

query_indices = eligible_indices[:100]

hit_rates = []
precisions = []
recalls = []
reciprocal_ranks = []

k = 5

for query_index in query_indices:

    # Calculate similarity with all products
    scores = cosine_similarity(
        tfidf_matrix[query_index],
        tfidf_matrix
    ).flatten()

    # Exclude the query product itself
    scores[query_index] = -1

    # Rank all candidates
    ranked_indices = np.argsort(scores)[::-1]

    # Retrieve top 5 products
    top_indices = ranked_indices[:k]

    query_group = df.loc[query_index, "label_group"]

    actual_indices = set(
        df.index[
            (df["label_group"] == query_group) &
            (df.index != query_index)
        ]
    )

    retrieved_indices = set(top_indices)

    correct_matches = len(
        actual_indices.intersection(retrieved_indices)
    )

    # Hit Rate@5
    hit_rates.append(int(correct_matches > 0))

    # Precision@5
    precisions.append(correct_matches / k)

    # Recall@5
    recalls.append(correct_matches / len(actual_indices))

    # Reciprocal Rank
    for rank, idx in enumerate(ranked_indices, start=1):
        if idx in actual_indices:
            reciprocal_ranks.append(1 / rank)
            break


print("\n===== TF-IDF Evaluation Results =====")

print("Total Queries:", len(query_indices))

print("Hit Rate@5:", round(np.mean(hit_rates), 4))

print("Precision@5:", round(np.mean(precisions), 4))

print("Recall@5:", round(np.mean(recalls), 4))

print("MRR:", round(np.mean(reciprocal_ranks), 4))