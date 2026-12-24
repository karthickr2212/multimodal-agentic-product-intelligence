import argparse

import numpy as np
import pandas as pd
import torch

from faster_whisper import WhisperModel
from transformers import CLIPModel, CLIPTokenizer


# --------------------------------------------------
# 1. Accept audio file from command line
# --------------------------------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "audio_path",
    help="Path to the audio file"
)

args = parser.parse_args()


# --------------------------------------------------
# 2. Convert audio into text using Whisper
# --------------------------------------------------

print("Loading Whisper model...")

whisper_model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8"
)

segments, info = whisper_model.transcribe(
    args.audio_path,
    beam_size=5
)

transcription = " ".join(
    segment.text.strip()
    for segment in segments
).strip()

print("\nDetected language:", info.language)
print("Transcription:", transcription)

if not transcription:
    raise ValueError("No speech was detected in the audio.")


# --------------------------------------------------
# 3. Load dataset and existing text embeddings
# --------------------------------------------------

df = pd.read_csv(
    "data/raw/train.csv"
).head(2000).reset_index(drop=True)

text_embeddings = np.load(
    "data/processed/clip_text_embeddings.npy"
)

print("Catalogue embedding shape:", text_embeddings.shape)


# --------------------------------------------------
# 4. Load CLIP text encoder
# --------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "openai/clip-vit-base-patch32"

model = CLIPModel.from_pretrained(
    model_name
).to(device)

tokenizer = CLIPTokenizer.from_pretrained(model_name)

model.eval()


# --------------------------------------------------
# 5. Convert transcription into an embedding
# --------------------------------------------------

inputs = tokenizer(
    [transcription],
    padding=True,
    truncation=True,
    max_length=77,
    return_tensors="pt"
).to(device)

with torch.no_grad():

    query_embedding = model.get_text_features(
        **inputs
    ).pooler_output

    query_embedding = query_embedding / query_embedding.norm(
        dim=-1,
        keepdim=True
    )

query_embedding = query_embedding.cpu().numpy()[0]

print("Query embedding shape:", query_embedding.shape)


# --------------------------------------------------
# 6. Calculate cosine similarity
# --------------------------------------------------

similarities = text_embeddings @ query_embedding


# --------------------------------------------------
# 7. Retrieve top 5 products
# --------------------------------------------------

top_k = 5

top_indices = np.argsort(
    similarities
)[-top_k:][::-1]

print("\n===== Audio-Based Product Retrieval =====")

for rank, idx in enumerate(top_indices, start=1):

    print(f"\nRank: {rank}")
    print("Product:", df.iloc[idx]["title"])
    print("Similarity:", round(float(similarities[idx]), 4))
    print("Label Group:", df.iloc[idx]["label_group"])