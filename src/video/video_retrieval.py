import argparse
import cv2
import numpy as np
import pandas as pd
import torch

from PIL import Image
from transformers import CLIPModel, CLIPImageProcessor


# -----------------------------
# Configuration
# -----------------------------

MODEL_NAME = "openai/clip-vit-base-patch32"

CSV_PATH = "data/raw/train.csv"

EMBEDDINGS_PATH = (
    "data/processed/clip_image_embeddings.npy"
)

NUM_PRODUCTS = 2000
NUM_FRAMES = 5
TOP_K = 5


# -----------------------------
# Command line arguments
# -----------------------------

parser = argparse.ArgumentParser()

parser.add_argument(
    "video_path",
    type=str,
    help="Path to the product video"
)

args = parser.parse_args()


# -----------------------------
# Extract video frames
# -----------------------------

def extract_frames(video_path, num_frames=5):

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise FileNotFoundError(
            f"Unable to open video: {video_path}"
        )

    total_frames = int(
        video.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print("Total video frames:", total_frames)

    if total_frames <= 0:
        video.release()
        raise ValueError("Video contains no readable frames")

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        min(num_frames, total_frames),
        dtype=int
    )

    frames = []

    for frame_index in frame_indices:

        video.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(frame_index)
        )

        success, frame = video.read()

        if success:

            # OpenCV uses BGR; CLIP expects RGB.
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame = Image.fromarray(frame)

            frames.append(frame)

    video.release()

    return frames


# -----------------------------
# Extract frames from video
# -----------------------------

print("Extracting video frames...")

frames = extract_frames(
    args.video_path,
    NUM_FRAMES
)

print("Extracted frames:", len(frames))

if len(frames) == 0:
    raise ValueError("No frames could be extracted")


# -----------------------------
# Load CLIP model
# -----------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Using device:", device)

print("Loading CLIP model...")

model = CLIPModel.from_pretrained(
    MODEL_NAME
).to(device)

processor = CLIPImageProcessor.from_pretrained(
    MODEL_NAME
)

model.eval()


# -----------------------------
# Generate frame embeddings
# -----------------------------

inputs = processor(
    images=frames,
    return_tensors="pt"
).to(device)

with torch.no_grad():

    frame_embeddings = model.get_image_features(
        **inputs
    ).pooler_output

    frame_embeddings = frame_embeddings / (
        frame_embeddings.norm(
            dim=-1,
            keepdim=True
        )
    )

print(
    "Frame embeddings shape:",
    frame_embeddings.shape
)


# -----------------------------
# Aggregate frame embeddings
# -----------------------------

video_embedding = frame_embeddings.mean(dim=0)

video_embedding = video_embedding / (
    video_embedding.norm()
)

video_embedding = (
    video_embedding.cpu().numpy()
)

print(
    "Video embedding shape:",
    video_embedding.shape
)


# -----------------------------
# Load catalogue
# -----------------------------

df = pd.read_csv(CSV_PATH)

df = df.head(NUM_PRODUCTS).reset_index(drop=True)

catalogue_embeddings = np.load(
    EMBEDDINGS_PATH
)

print(
    "Catalogue embedding shape:",
    catalogue_embeddings.shape
)


# -----------------------------
# Calculate cosine similarity
# -----------------------------

similarities = (
    catalogue_embeddings @ video_embedding
)

top_indices = np.argsort(
    similarities
)[::-1][:TOP_K]


# -----------------------------
# Display results
# -----------------------------

print("\n===== Video-Based Product Retrieval =====")

for rank, index in enumerate(
    top_indices,
    start=1
):

    print(f"\nRank: {rank}")

    print(
        "Product:",
        df.iloc[index]["title"]
    )

    print(
        "Similarity:",
        round(float(similarities[index]), 4)
    )

    print(
        "Label Group:",
        df.iloc[index]["label_group"]
    )