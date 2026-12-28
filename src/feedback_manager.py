import pandas as pd
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
FEEDBACK_PATH = ROOT / "data" / "user_feedback.csv"

COLUMNS = [
    "userId",
    "movieId",
    "rating",
    "not_interested",
    "timestamp"
]


def load_feedback():
    if not FEEDBACK_PATH.exists():
        return pd.DataFrame(columns=COLUMNS)

    feedback = pd.read_csv(FEEDBACK_PATH)

    for column in COLUMNS:
        if column not in feedback.columns:
            feedback[column] = None

    return feedback[COLUMNS]


def save_feedback(feedback):
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    feedback.to_csv(FEEDBACK_PATH, index=False)


def add_rating(user_id, movie_id, rating):
    if not 0.5 <= rating <= 5.0:
        raise ValueError("Rating must be between 0.5 and 5.0.")

    if rating * 2 != int(rating * 2):
        raise ValueError("Ratings must use half-star increments.")

    feedback = load_feedback()

    new_entry = {
        "userId": int(user_id),
        "movieId": int(movie_id),
        "rating": float(rating),
        "not_interested": False,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    existing = (
        (feedback["userId"] == int(user_id)) &
        (feedback["movieId"] == int(movie_id))
    )

    if existing.any():
        feedback.loc[existing, COLUMNS] = list(new_entry.values())
    else:
        feedback = pd.concat(
            [feedback, pd.DataFrame([new_entry])],
            ignore_index=True
        )

    save_feedback(feedback)
    print("Rating saved successfully.")


def mark_not_interested(user_id, movie_id):
    feedback = load_feedback()

    new_entry = {
        "userId": int(user_id),
        "movieId": int(movie_id),
        "rating": None,
        "not_interested": True,
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

    existing = (
        (feedback["userId"] == int(user_id)) &
        (feedback["movieId"] == int(movie_id))
    )

    if existing.any():
        feedback.loc[existing, COLUMNS] = list(new_entry.values())
    else:
        feedback = pd.concat(
            [feedback, pd.DataFrame([new_entry])],
            ignore_index=True
        )

    save_feedback(feedback)
    print("Movie marked as Not Interested.")


def get_user_feedback(user_id):
    feedback = load_feedback()
    return feedback[feedback["userId"] == int(user_id)]


def get_not_interested_movies(user_id):
    feedback = get_user_feedback(user_id)

    disliked = feedback[feedback["not_interested"] == True]

    return set(disliked["movieId"].astype(int))


def get_user_ratings(user_id):
    feedback = get_user_feedback(user_id)

    ratings = feedback[
        (feedback["rating"].notna()) &
        (feedback["not_interested"] != True)
    ]

    return ratings[["movieId", "rating"]]