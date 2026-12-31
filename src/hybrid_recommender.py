import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

from feedback_manager import (
    get_user_feedback,
    get_not_interested_movies
)

# --------------------------------------------------
# Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RATINGS_PATH = ROOT / "data" / "ml-32m" / "ratings.csv"
MOVIES_PATH = ROOT / "data" / "ml-32m" / "movies.csv"
GENRES_PATH = ROOT / "data" / "processed" / "genre_features.csv"

OUTPUT_PATH = ROOT / "output" / "hybrid_recommendations.csv"

USER_ID = 999999
TOP_N = 20

# --------------------------------------------------
# Load movie data
# --------------------------------------------------

def load_movie_data():

    movies = pd.read_csv(MOVIES_PATH)
    genre_features = pd.read_csv(GENRES_PATH)

    movie_data = movies.merge(
        genre_features,
        on="movieId",
        how="left"
    )

    genre_columns = [
        column for column in genre_features.columns
        if column.startswith("genre_")
    ]

    movie_data[genre_columns] = (
        movie_data[genre_columns].fillna(0)
    )

    return movie_data, genre_columns


# --------------------------------------------------
# Calculate movie popularity
# --------------------------------------------------

def calculate_popularity():

    print("Calculating movie popularity...")

    chunk_size = 1_000_000
    aggregates = []

    for chunk in pd.read_csv(
        RATINGS_PATH,
        usecols=["movieId", "rating"],
        chunksize=chunk_size
    ):

        grouped = chunk.groupby("movieId")["rating"].agg(
            ["sum", "count"]
        )

        aggregates.append(grouped)

    combined = pd.concat(aggregates)

    combined = combined.groupby(level=0).sum()

    combined["mean_rating"] = (
        combined["sum"] / combined["count"]
    )

    global_mean = (
        combined["sum"].sum()
        / combined["count"].sum()
    )

    minimum_votes = combined["count"].quantile(0.90)

    combined["popularity_score"] = (
        (
            combined["count"]
            / (combined["count"] + minimum_votes)
        )
        * combined["mean_rating"]
        +
        (
            minimum_votes
            / (combined["count"] + minimum_votes)
        )
        * global_mean
    )

    return combined[["popularity_score"]].reset_index()


# --------------------------------------------------
# Generate live hybrid recommendations
# --------------------------------------------------

def generate_recommendations(user_id=USER_ID, top_n=TOP_N):

    print("\nGenerating personalized hybrid recommendations...")

    movie_data, genre_columns = load_movie_data()

    feedback = get_user_feedback(user_id)

    not_interested = get_not_interested_movies(user_id)

    # --------------------------------------------------
    # Exclude already rated and disliked movies
    # --------------------------------------------------

    rated_movies = set()

    if not feedback.empty:

        rated_movies = set(
            feedback.loc[
                feedback["rating"].notna(),
                "movieId"
            ].astype(int)
        )

    excluded_movies = rated_movies | set(not_interested)

    # --------------------------------------------------
    # Add popularity scores
    # --------------------------------------------------

    popularity = calculate_popularity()

    movie_data = movie_data.merge(
        popularity,
        on="movieId",
        how="left"
    )

    movie_data["popularity_score"] = (
        movie_data["popularity_score"].fillna(0)
    )

    min_pop = movie_data["popularity_score"].min()
    max_pop = movie_data["popularity_score"].max()

    if max_pop > min_pop:

        movie_data["popularity_normalized"] = (
            (movie_data["popularity_score"] - min_pop)
            / (max_pop - min_pop)
        )

    else:

        movie_data["popularity_normalized"] = 0.0

    # --------------------------------------------------
    # Build user genre preferences
    # --------------------------------------------------

    movie_data["content_score"] = 0.0

    if not feedback.empty and genre_columns:

        rated_feedback = feedback[
            feedback["rating"].notna()
        ].copy()

        rated_feedback["rating"] = pd.to_numeric(
            rated_feedback["rating"],
            errors="coerce"
        )

        rated_feedback = rated_feedback.dropna(
            subset=["rating"]
        )

        rated_feedback = rated_feedback.merge(
            movie_data[["movieId"] + genre_columns],
            on="movieId",
            how="inner"
        )

        positive_rows = rated_feedback[
            rated_feedback["rating"] >= 3.5
        ]

        negative_rows = rated_feedback[
            rated_feedback["rating"] <= 2.5
        ]

        candidate_genres = movie_data[
            genre_columns
        ].to_numpy(dtype=float)

        positive_similarity = np.zeros(len(movie_data))
        negative_similarity = np.zeros(len(movie_data))

        # Positive preferences
        if not positive_rows.empty:

            positive_weights = (
                positive_rows["rating"].to_numpy(dtype=float) - 3.0
            )

            positive_profile = np.average(
                positive_rows[genre_columns].to_numpy(dtype=float),
                axis=0,
                weights=positive_weights
            )

            positive_similarity = cosine_similarity(
                positive_profile.reshape(1, -1),
                candidate_genres
            )[0]

        # Negative preferences
        if not negative_rows.empty:

            negative_weights = (
                3.0 - negative_rows["rating"].to_numpy(dtype=float)
            )

            negative_profile = np.average(
                negative_rows[genre_columns].to_numpy(dtype=float),
                axis=0,
                weights=negative_weights
            )

            negative_similarity = cosine_similarity(
                negative_profile.reshape(1, -1),
                candidate_genres
            )[0]

        # Calculate content preference
        if not positive_rows.empty:

            content_scores = (
                positive_similarity
                * (1 - 0.5 * negative_similarity)
            )

        elif not negative_rows.empty:

            content_scores = 1 - negative_similarity

        else:

            content_scores = np.zeros(len(movie_data))

        movie_data["content_score"] = np.clip(
            content_scores,
            0,
            1
        )

    # --------------------------------------------------
    # Hybrid scoring
    # --------------------------------------------------

    if not feedback.empty:

        movie_data["hybrid_score"] = (
            0.70 * movie_data["content_score"]
            +
            0.30 * movie_data["popularity_normalized"]
        )

    else:

        # Popularity fallback for new users
        movie_data["hybrid_score"] = (
            movie_data["popularity_normalized"]
        )

    # --------------------------------------------------
    # Remove rated and disliked movies
    # --------------------------------------------------

    movie_data = movie_data[
        ~movie_data["movieId"].isin(excluded_movies)
    ]

    # --------------------------------------------------
    # Select recommendations
    # --------------------------------------------------

    recommendations = movie_data.sort_values(
        "hybrid_score",
        ascending=False
    ).head(top_n)

    output_columns = [
        "movieId",
        "title",
        "genres",
        "content_score",
        "popularity_normalized",
        "hybrid_score"
    ]

    recommendations = recommendations[
        output_columns
    ]

    # --------------------------------------------------
    # Save recommendations
    # --------------------------------------------------

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    recommendations.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nHYBRID MOVIE RECOMMENDATIONS")

    print(
        recommendations.to_string(index=False)
    )

    print("\nRecommendations saved:", OUTPUT_PATH)

    print("Rated movies excluded:", len(rated_movies))
    print("Not Interested movies excluded:", len(not_interested))

    return recommendations


# --------------------------------------------------
# Run
# --------------------------------------------------

if __name__ == "__main__":

    generate_recommendations(USER_ID, TOP_N)