from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

BASE_DIR = Path("data/demo")
IMAGE_DIR = BASE_DIR / "train_images"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

products = [
    "Black women's handbag with shoulder strap",
    "Brown leather crossbody handbag",
    "Red women's tote handbag",
    "Black laptop backpack",
    "Grey school backpack",
    "White running shoes",
    "Black sports running shoes",
    "Red casual sneakers",
    "Blue cotton men's shirt",
    "White women's summer dress",
    "Black wireless headphones",
    "Silver wireless earbuds",
    "Samsung Galaxy mobile phone",
    "Apple iPhone smartphone",
    "Silver stainless steel wristwatch",
    "Gold women's wristwatch",
    "Wooden office study table",
    "Black ergonomic office chair",
    "Purple yoga exercise mat",
    "Stainless steel kitchen water bottle",
]

records = []

for index, title in enumerate(products, start=1001):

    product_id = f"train_{index}"
    image_name = f"{product_id}.jpg"

    # Create original illustrative placeholder images.
    image = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(image)

    draw.rectangle(
        (15, 15, 385, 385),
        outline="black",
        width=2
    )

    draw.text(
        (30, 40),
        "DEMO PRODUCT",
        fill="black"
    )

    words = title.split()
    lines = []
    current_line = ""

    for word in words:
        candidate = f"{current_line} {word}".strip()

        if len(candidate) > 24:
            lines.append(current_line)
            current_line = word
        else:
            current_line = candidate

    lines.append(current_line)

    y = 130

    for line in lines:
        draw.text((30, y), line, fill="black")
        y += 25

    image.save(IMAGE_DIR / image_name)

    records.append({
        "posting_id": product_id,
        "image": image_name,
        "image_phash": "",
        "title": title,
        "label_group": index,
    })

df = pd.DataFrame(records)

csv_path = BASE_DIR / "train.csv"
df.to_csv(csv_path, index=False)

print("Demo catalogue created successfully!")
print("Products:", len(df))
print("Images:", len(list(IMAGE_DIR.glob("*.jpg"))))
print("Catalogue:", csv_path)