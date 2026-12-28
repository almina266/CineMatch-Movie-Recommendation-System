import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

from feedback_manager import (
    get_user_feedback,
    get_not_interested_movies
)

ROOT = Path(__file__).resolve().parents[1]

MOVIES_PATH = ROOT / "data" / "ml-32m" / "movies.csv"
RATINGS_PATH = ROOT / "data" / "ml-32m" / "ratings.csv"
GENRES_PATH = ROOT / "data" / "processed" / "genre_features.csv"

OUTPUT_PATH = ROOT / "output" / "personalized_recommendations.csv"

# Temporary test user from our feedback-manager test
USER_ID = 999999

TOP_N = 20


def load_movie_data():
    movies = pd.read_csv(MOVIES_PATH)
    genre_features = pd.read_csv(GENRES_PATH)

    return movies, genre_features


def calculate_popularity():
    print("Calculating movie popularity from ratings...")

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
        combined["sum"].sum() / combined["count"].sum()
    )

    minimum_votes = combined["count"].quantile(0.90)

    combined["popularity_score"] = (
        (combined["count"] / (combined["count"] + minimum_votes))
        * combined["mean_rating"]
        +
        (minimum_votes / (combined["count"] + minimum_votes))
        * global_mean
    )

    combined = combined.reset_index()

    return combined[["movieId", "popularity_score"]]


def generate_recommendations(user_id, top_n=20):

    print("Loading movies and genre features...")

    movies, genre_features = load_movie_data()

    feedback = get_user_feedback(user_id)

    if feedback.empty:
        print(
            "No personal feedback found. "
            "Recommendations will use popularity."
        )

    # Movies explicitly rated by this user
    rated_movies = set()

    if not feedback.empty:
        rated_movies = set(
            feedback.loc[
                feedback["rating"].notna(),
                "movieId"
            ].astype(int)
        )

    # Movies explicitly marked Not Interested
    not_interested = get_not_interested_movies(user_id)

    excluded_movies = rated_movies | not_interested

    print("Calculating popularity scores...")

    popularity = calculate_popularity()

    # Merge popularity with movies and genres
    movie_data = movies.merge(
        popularity,
        on="movieId",
        how="left"
    )

    movie_data = movie_data.merge(
        genre_features,
        on="movieId",
        how="left"
    )

    movie_data["popularity_score"] = (
        movie_data["popularity_score"].fillna(0)
    )

    genre_columns = [
        column for column in genre_features.columns
        if column != "movieId"
    ]

    movie_data[genre_columns] = (
        movie_data[genre_columns].fillna(0)
    )

    # Normalize popularity to 0–1
    min_pop = movie_data["popularity_score"].min()
    max_pop = movie_data["popularity_score"].max()

    if max_pop > min_pop:
        movie_data["popularity_normalized"] = (
            (movie_data["popularity_score"] - min_pop)
            / (max_pop - min_pop)
        )
    else:
        movie_data["popularity_normalized"] = 0

    movie_data["genre_score"] = 0.0

    # Build a genre profile from explicit user ratings
    if not feedback.empty:

        rated_feedback = feedback[
            feedback["rating"].notna()
        ].copy()

        if not rated_feedback.empty:

            rated_feedback["rating"] = pd.to_numeric(
                rated_feedback["rating"],
                errors="coerce"
            )

            rated_feedback = rated_feedback.dropna(
                subset=["rating"]
            )

            rated_feedback["preference_weight"] = (
                rated_feedback["rating"] - 3.0
            )

            rated_feedback = rated_feedback.merge(
                genre_features,
                on="movieId",
                how="inner"
            )

            if not rated_feedback.empty:

                genre_matrix = rated_feedback[
                    genre_columns
                ].to_numpy(dtype=float)

                weights = rated_feedback[
                    "preference_weight"
                ].to_numpy(dtype=float)

                profile = np.average(
                    genre_matrix,
                    axis=0,
                    weights=(
                        np.abs(weights)
                        if np.abs(weights).sum() > 0
                        else None
                    )
                )

                # Positive genre preference from high ratings
                positive_rows = rated_feedback[
                    rated_feedback["rating"] >= 3.5
                ]

                if not positive_rows.empty:

                    positive_matrix = positive_rows[
                        genre_columns
                    ].to_numpy(dtype=float)

                    positive_weights = (
                        positive_rows["rating"].to_numpy()
                        - 3.0
                    )

                    profile = np.average(
                        positive_matrix,
                        axis=0,
                        weights=positive_weights
                    )

                    candidate_genres = movie_data[
                        genre_columns
                    ].to_numpy(dtype=float)

                    similarities = cosine_similarity(
                        profile.reshape(1, -1),
                        candidate_genres
                    )[0]

                    movie_data["genre_score"] = similarities

    # Blend preference similarity with popularity
    movie_data["personalized_score"] = (
        0.70 * movie_data["genre_score"]
        +
        0.30 * movie_data["popularity_normalized"]
    )

    # Exclude movies already rated or disliked
    movie_data = movie_data[
        ~movie_data["movieId"].isin(excluded_movies)
    ]

    recommendations = movie_data.sort_values(
        "personalized_score",
        ascending=False
    ).head(top_n)

    output_columns = [
        "movieId",
        "title",
        "genres",
        "genre_score",
        "popularity_normalized",
        "personalized_score"
    ]

    recommendations = recommendations[
        output_columns
    ]

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    recommendations.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\nPERSONALIZED RECOMMENDATIONS")

    print(
        recommendations.to_string(index=False)
    )

    print("\nRecommendations saved to:")
    print(OUTPUT_PATH)

    print("\nExcluded rated movies:", len(rated_movies))
    print("Excluded Not Interested movies:", len(not_interested))


if __name__ == "__main__":
    generate_recommendations(USER_ID, TOP_N)