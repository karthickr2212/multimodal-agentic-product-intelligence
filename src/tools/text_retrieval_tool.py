import numpy as np
import pandas as pd
import torch

from transformers import CLIPModel, CLIPTokenizer


MODEL_NAME = "openai/clip-vit-base-patch32"

CSV_PATH = "data/raw/train.csv"

EMBEDDINGS_PATH = (
    "data/processed/clip_text_embeddings.npy"
)

NUM_PRODUCTS = 2000

device = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv(CSV_PATH).head(NUM_PRODUCTS).reset_index(drop=True)

catalogue_embeddings = np.load(EMBEDDINGS_PATH)

model = CLIPModel.from_pretrained(MODEL_NAME).to(device)

tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)

model.eval()


def search_products_by_text(query, top_k=5):

    inputs = tokenizer(
        query,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77
    ).to(device)

    with torch.no_grad():

        query_embedding = model.get_text_features(
            **inputs
        ).pooler_output

        query_embedding = (
            query_embedding
            / query_embedding.norm(dim=-1, keepdim=True)
        )

    query_embedding = query_embedding.cpu().numpy()[0]

    scores = catalogue_embeddings @ query_embedding

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "product_id": str(df.iloc[index]["posting_id"]),
            "title": str(df.iloc[index]["title"]),
            "similarity_score": float(scores[index])
        })

    return results