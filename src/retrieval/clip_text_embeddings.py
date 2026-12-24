from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPModel, CLIPTokenizer

# Load the same 2,000 products used in Day 3
df = pd.read_csv("data/raw/train.csv").head(2000).reset_index(drop=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

model_name = "openai/clip-vit-base-patch32"

# Load pretrained CLIP model and tokenizer
model = CLIPModel.from_pretrained(model_name).to(device)
tokenizer = CLIPTokenizer.from_pretrained(model_name)

model.eval()

embeddings = []
batch_size = 32

with torch.no_grad():
    for start in range(0, len(df), batch_size):
        titles = df["title"].iloc[start:start + batch_size].tolist()

        inputs = tokenizer(
            titles,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt"
        ).to(device)

        # Convert product titles into numerical vectors
        text_features = model.get_text_features(**inputs).pooler_output

        # Normalize embeddings for cosine similarity
        text_features = text_features / text_features.norm(
            dim=-1,
            keepdim=True
        )

        embeddings.append(text_features.cpu().numpy())

embeddings = np.concatenate(embeddings, axis=0)

output_path = Path("data/processed/clip_text_embeddings.npy")
output_path.parent.mkdir(parents=True, exist_ok=True)

np.save(output_path, embeddings)

print("Embedding shape:", embeddings.shape)
print("Saved to:", output_path)