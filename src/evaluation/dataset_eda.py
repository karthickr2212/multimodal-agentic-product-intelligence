from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# 1. Load the dataset
DATA_PATH = Path("data/raw/train.csv")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)


# 2. Basic dataset information
print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- First Five Rows ---")
print(df.head())

print("\n--- Dataset Information ---")
df.info()


# 3. Check missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())


# 4. Check duplicate rows
print("\n--- Duplicate Rows ---")
print(df.duplicated().sum())

print("\n--- Duplicate Posting IDs ---")
print(df["posting_id"].duplicated().sum())


# 5. Analyze product groups
group_sizes = df.groupby("label_group").size()

print("\n--- Product Group Statistics ---")
print(group_sizes.describe())

print("\nTotal Unique Product Groups:", len(group_sizes))

print(
    "Groups with Multiple Listings:",
    (group_sizes > 1).sum()
)

print(
    "Groups with Only One Listing:",
    (group_sizes == 1).sum()
)


# 6. Analyze product title length
df["title_length"] = df["title"].str.len()

print("\n--- Title Length Statistics ---")
print(df["title_length"].describe())


# 7. Visualize group size distribution
plt.figure(figsize=(10, 5))

sns.histplot(
    group_sizes,
    bins=30,
    kde=False
)

plt.title("Product Group Size Distribution")
plt.xlabel("Number of Listings per Product Group")
plt.ylabel("Number of Product Groups")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "group_distribution.png")
plt.show()


# 8. Visualize title length distribution
plt.figure(figsize=(10, 5))

sns.histplot(
    df["title_length"],
    bins=50,
    kde=True
)

plt.title("Product Title Length Distribution")
plt.xlabel("Title Length")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "title_distribution.png")
plt.show()