import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MOVIES_FILE = ROOT / "data" / "ml-32m" / "movies.csv"
RATINGS_FILE = ROOT / "data" / "ml-32m" / "ratings.csv"
FEEDBACK_FILE = ROOT / "data" / "user_feedback.csv"

OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

USER_ID = 999999

TOP_CANDIDATES = 500
FINAL_RECOMMENDATIONS = 20

RELEVANCE_WEIGHT = 0.65
DIVERSITY_WEIGHT = 0.35


# ============================================================
# LOAD MOVIES
# ============================================================

def load_movies():

    print("Loading movie metadata...")

    movies = pd.read_csv(MOVIES_FILE)

    movies["genres"] = movies["genres"].fillna(
        "(no genres listed)"
    )

    movies["genre_list"] = movies["genres"].apply(
        lambda value: [
            genre for genre in value.split("|")
            if genre != "(no genres listed)"
        ]
    )

    return movies


# ============================================================
# POPULARITY
# ============================================================

def calculate_popularity():

    print("Calculating popularity...")

    rating_count = {}
    rating_sum = {}

    for chunk in pd.read_csv(
        RATINGS_FILE,
        chunksize=1_000_000
    ):

        grouped = chunk.groupby("movieId")["rating"].agg(
            ["count", "sum"]
        )

        for movie_id, row in grouped.iterrows():

            rating_count[movie_id] = (
                rating_count.get(movie_id, 0)
                + int(row["count"])
            )

            rating_sum[movie_id] = (
                rating_sum.get(movie_id, 0)
                + float(row["sum"])
            )

    popularity = pd.DataFrame({
        "movieId": list(rating_count.keys()),
        "rating_count": list(rating_count.values())
    })

    popularity["rating_sum"] = popularity["movieId"].map(
        rating_sum
    )

    popularity["average_rating"] = (
        popularity["rating_sum"]
        / popularity["rating_count"]
    )

    global_mean = (
        popularity["rating_sum"].sum()
        / popularity["rating_count"].sum()
    )

    minimum_votes = popularity["rating_count"].quantile(0.90)

    popularity["weighted_rating"] = (
        (
            popularity["rating_count"]
            / (popularity["rating_count"] + minimum_votes)
        )
        * popularity["average_rating"]
        +
        (
            minimum_votes
            / (popularity["rating_count"] + minimum_votes)
        )
        * global_mean
    )

    popularity["popularity_normalized"] = (
        popularity["weighted_rating"].rank(pct=True)
    )

    return popularity[
        [
            "movieId",
            "rating_count",
            "average_rating",
            "weighted_rating",
            "popularity_normalized"
        ]
    ]


# ============================================================
# USER FEEDBACK
# ============================================================

def load_feedback():

    columns = [
        "userId",
        "movieId",
        "rating",
        "not_interested",
        "timestamp"
    ]

    if not FEEDBACK_FILE.exists():
        return pd.DataFrame(columns=columns)

    feedback = pd.read_csv(FEEDBACK_FILE)

    feedback = feedback[
        feedback["userId"] == USER_ID
    ].copy()

    return feedback


# ============================================================
# USER GENRE PROFILE
# ============================================================

def build_user_profile(movies, feedback):

    rated = feedback[
        feedback["rating"].notna()
    ].copy()

    if rated.empty:
        return None

    rated["rating"] = pd.to_numeric(
        rated["rating"],
        errors="coerce"
    )

    rated = rated.dropna(subset=["rating"])

    rated["weight"] = rated["rating"] - 3.0

    rated_movies = rated.merge(
        movies[["movieId", "genre_list"]],
        on="movieId",
        how="inner"
    )

    genre_weights = {}

    for _, row in rated_movies.iterrows():

        for genre in row["genre_list"]:

            genre_weights[genre] = (
                genre_weights.get(genre, 0)
                + row["weight"]
            )

    if not genre_weights:
        return None

    max_weight = max(
        abs(value)
        for value in genre_weights.values()
    )

    if max_weight == 0:
        return None

    return {
        genre: value / max_weight
        for genre, value in genre_weights.items()
    }


# ============================================================
# GENRE PREFERENCE
# ============================================================

def calculate_genre_preference(movies, profile):

    if profile is None:

        movies["genre_preference"] = 0.5

        return movies

    scores = []

    for genres in movies["genre_list"]:

        if not genres:
            scores.append(0.5)
            continue

        values = [
            profile.get(genre, 0)
            for genre in genres
        ]

        score = np.mean(values)

        scores.append(
            float(np.clip((score + 1) / 2, 0, 1))
        )

    movies["genre_preference"] = scores

    return movies


# ============================================================
# EXCLUDE FEEDBACK MOVIES
# ============================================================

def exclude_feedback_movies(movies, feedback):

    rated_ids = set(
        feedback.loc[
            feedback["rating"].notna(),
            "movieId"
        ].astype(int)
    )

    disliked_ids = set()

    if "not_interested" in feedback.columns:

        flags = feedback["not_interested"].astype(str).str.lower()

        disliked_ids = set(
            feedback.loc[
                flags.isin(["true", "1"]),
                "movieId"
            ].astype(int)
        )

    excluded = rated_ids | disliked_ids

    movies = movies[
        ~movies["movieId"].isin(excluded)
    ].copy()

    print("Rated movies excluded:", len(rated_ids))
    print("Not Interested movies excluded:", len(disliked_ids))

    return movies


# ============================================================
# RELEVANCE SCORE
# ============================================================

def calculate_relevance(movies, profile):

    if profile is None:

        movies["relevance_score"] = (
            movies["popularity_normalized"]
        )

    else:

        movies["relevance_score"] = (
            0.75 * movies["genre_preference"]
            + 0.25 * movies["popularity_normalized"]
        )

    return movies


# ============================================================
# GENRE SIMILARITY
# ============================================================

def genre_similarity(genres_a, genres_b):

    a = set(genres_a)
    b = set(genres_b)

    if not a or not b:
        return 0.0

    return len(a & b) / len(a | b)


# ============================================================
# DIVERSITY-AWARE RANKING
# ============================================================

def diversify_recommendations(candidates):

    print("Applying diversity-aware ranking...")

    selected = []
    remaining = candidates.copy()

    while (
        len(selected) < FINAL_RECOMMENDATIONS
        and not remaining.empty
    ):

        best_index = None
        best_score = -float("inf")

        for index, candidate in remaining.iterrows():

            relevance = candidate["relevance_score"]

            if not selected:

                redundancy = 0.0

            else:

                redundancy = max(
                    genre_similarity(
                        candidate["genre_list"],
                        chosen["genre_list"]
                    )
                    for chosen in selected
                )

            score = (
                RELEVANCE_WEIGHT * relevance
                - DIVERSITY_WEIGHT * redundancy
            )

            if score > best_score:

                best_score = score
                best_index = index

        chosen = remaining.loc[best_index].copy()

        chosen["diversified_score"] = best_score

        selected.append(chosen)

        remaining = remaining.drop(
            index=best_index
        )

    return pd.DataFrame(selected)


# ============================================================
# MAIN
# ============================================================

def main():

    movies = load_movies()

    popularity = calculate_popularity()

    movies = movies.merge(
        popularity,
        on="movieId",
        how="left"
    )

    movies["popularity_normalized"] = (
        movies["popularity_normalized"].fillna(0)
    )

    feedback = load_feedback()

    profile = build_user_profile(
        movies,
        feedback
    )

    movies = calculate_genre_preference(
        movies,
        profile
    )

    movies = exclude_feedback_movies(
        movies,
        feedback
    )

    movies = calculate_relevance(
        movies,
        profile
    )

    # Save original candidate pool before diversification.

    candidates = movies.sort_values(
        "relevance_score",
        ascending=False
    ).head(TOP_CANDIDATES).copy()

    candidates.to_csv(
        OUTPUT_DIR / "advanced_candidates.csv",
        index=False
    )

    print("Original candidate pool saved.")

    recommendations = diversify_recommendations(
        candidates
    )

    output_columns = [
        "movieId",
        "title",
        "genres",
        "genre_preference",
        "popularity_normalized",
        "relevance_score",
        "diversified_score"
    ]

    recommendations = recommendations[
        output_columns
    ]

    output_file = (
        OUTPUT_DIR / "advanced_recommendations.csv"
    )

    recommendations.to_csv(
        output_file,
        index=False
    )

    print("\nADVANCED RECOMMENDATIONS")

    print(
        recommendations.to_string(
            index=False
        )
    )

    print("\nSaved to:", output_file)


if __name__ == "__main__":
    main()

