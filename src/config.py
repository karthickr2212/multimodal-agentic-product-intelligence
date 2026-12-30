import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Options: local or demo
DATA_MODE = os.getenv(
    "PRODUCT_DATA_MODE",
    "local"
).strip().lower()

if DATA_MODE not in ("local", "demo"):
    raise ValueError(
        "PRODUCT_DATA_MODE must be 'local' or 'demo'"
    )

if DATA_MODE == "demo":
    DATA_DIR = PROJECT_ROOT / "data" / "demo"

    CSV_PATH = DATA_DIR / "train.csv"
    EMBEDDINGS_PATH = DATA_DIR / "clip_text_embeddings.npy"
    IMAGE_DIR = DATA_DIR / "train_images"

else:
    CSV_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"

    EMBEDDINGS_PATH = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "clip_text_embeddings.npy"
    )

    IMAGE_DIR = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "train_images"
    )

NUM_PRODUCTS = 2000