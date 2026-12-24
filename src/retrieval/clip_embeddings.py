from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# Paths
csv_path = Path("data/raw/train.csv")
image_dir = Path("data/raw/train_images")
output_path = Path("data/processed/clip_image_embeddings.npy")

output_path.parent.mkdir(parents=True, exist_ok=True)


# Load the same 2,000 products used in TF-IDF
df = pd.read_csv(csv_path).head(2000).reset_index(drop=True)


# Select GPU if available
device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)


# Load pretrained CLIP model
model_name = "openai/clip-vit-base-patch32"

model = CLIPModel.from_pretrained(model_name).to(device)
processor = CLIPProcessor.from_pretrained(model_name)

model.eval()


# Generate image embeddings
embeddings = []

batch_size = 16

with torch.no_grad():

    for start in range(0, len(df), batch_size):

        batch_df = df.iloc[start:start + batch_size]

        images = []

        for image_name in batch_df["image"]:

            image_path = image_dir / image_name

            with Image.open(image_path) as img:
                images.append(img.convert("RGB"))

        inputs = processor(
            images=images,
            return_tensors="pt"
        ).to(device)

        image_features = model.get_image_features(**inputs).pooler_output

        # Convert features to unit vectors
        image_features = image_features / image_features.norm(
            dim=-1,
            keepdim=True
        )

        embeddings.append(image_features.cpu().numpy())

        if start % 160 == 0:
            print(f"Processed {start}/{len(df)} images")


# Combine all batches
embeddings = np.concatenate(embeddings, axis=0)

print("Embedding shape:", embeddings.shape)

# Save embeddings for future retrieval
np.save(output_path, embeddings)

print("Saved to:", output_path)