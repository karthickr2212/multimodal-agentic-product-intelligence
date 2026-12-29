from pathlib import Path

import pandas as pd


FEEDBACK_PATH = Path("data/feedback/product_feedback.csv")


def analyze_feedback():
    if not FEEDBACK_PATH.exists():
        print("No feedback data available.")
        return

    df = pd.read_csv(FEEDBACK_PATH)

    if df.empty:
        print("Feedback file is empty.")
        return

    total = len(df)

    print("\n=== Feedback Analysis ===")

    print(f"\nTotal feedback records: {total}")

    print("\nFeedback distribution:")
    print(df["feedback"].value_counts())

    positive = (df["feedback"] == "match").sum()
    negative = (df["feedback"] == "not_match").sum()
    unsure = (df["feedback"] == "unsure").sum()

    confirmed = positive + negative

    print("\nConfirmed feedback:")
    print(f"Match: {positive}")
    print(f"Not Match: {negative}")
    print(f"Unsure: {unsure}")

    if confirmed > 0:
        positive_rate = positive / confirmed

        print(
            f"\nObserved positive feedback rate: "
            f"{positive_rate:.2%}"
        )

    print("\nAverage similarity score by feedback:")
    print(
        df.groupby("feedback")["similarity_score"].mean()
    )

    print(
        "\nNote: Feedback measures user relevance "
        "and is not necessarily duplicate-product "
        "ground truth."
    )


if __name__ == "__main__":
    analyze_feedback()