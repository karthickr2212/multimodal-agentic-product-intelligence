from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import CLIPModel, CLIPTokenizer

CATALOGUE_PATH = Path("data/demo/train.csv")
OUTPUT_PATH = Path("data/demo/clip_text_embeddings.npy")
MODEL_NAME = "openai/clip-vit-base-patch32"

df = pd.read_csv(CATALOGUE_PATH)

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)
print("Products:", len(df))

model = CLIPModel.from_pretrained(MODEL_NAME).to(device)
tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)

model.eval()

with torch.no_grad():
    inputs = tokenizer(
        df["title"].tolist(),
        padding=True,
        truncation=True,
        max_length=77,
        return_tensors="pt",
    ).to(device)

    features = model.get_text_features(**inputs).pooler_output

    features = features / features.norm(
        dim=-1,
        keepdim=True,
    )

embeddings = features.cpu().numpy()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
np.save(OUTPUT_PATH, embeddings)

print("Embedding shape:", embeddings.shape)
print("Saved to:", OUTPUT_PATH)