import csv

from datetime import datetime, timezone
from pathlib import Path


FEEDBACK_PATH = Path(
    "data/feedback/product_feedback.csv"
)

FIELDS = [
    "timestamp",
    "query",
    "product_id",
    "similarity_score",
    "feedback",
]

VALID_FEEDBACK = {
    "match",
    "not_match",
    "unsure",
}


def save_feedback(
    query,
    product_id,
    similarity_score,
    feedback,
    file_path=FEEDBACK_PATH,
):

    if feedback not in VALID_FEEDBACK:
        raise ValueError("Invalid feedback value")

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    file_exists = (
        file_path.exists()
        and file_path.stat().st_size > 0
    )

    with file_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            {
                "timestamp": datetime.now(
                    timezone.utc
                ).isoformat(),
                "query": query,
                "product_id": product_id,
                "similarity_score": round(
                    float(similarity_score),
                    4,
                ),
                "feedback": feedback,
            }
        )