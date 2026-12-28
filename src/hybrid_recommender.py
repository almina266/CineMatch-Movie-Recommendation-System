import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from surprise import Dataset, Reader, SVD

# --------------------------------------------------
# Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

ratings_path = ROOT / "data" / "ml-32m" / "ratings.csv"
movies_path = ROOT / "data" / "ml-32m" / "movies.csv"
genre_path = ROOT / "data" / "processed" / "genre_features.csv"

output_path = ROOT / "output" / "hybrid_recommendations.csv"

# --------------------------------------------------
# Load data
# --------------------------------------------------

print("Loading ratings and movie metadata...")

ratings = pd.read_csv(ratings_path)
movies = pd.read_csv(movies_path)
genre_features = pd.read_csv(genre_path)

# --------------------------------------------------
# Select active users for a more useful experiment
# --------------------------------------------------

print("Selecting users with substantial rating history...")

user_counts = ratings.groupby("userId").size()

active_users = user_counts.nlargest(300).index

active_ratings = ratings[
    ratings["userId"].isin(active_users)
].copy()

# Limit each selected user's ratings to at most 500
rating_parts = []

for user_id, group in active_ratings.groupby("userId"):
    if len(group) > 500:
        group = group.sample(n=500, random_state=42)

    rating_parts.append(group)

sample_ratings = pd.concat(rating_parts, ignore_index=True)

print("Experiment ratings:", len(sample_ratings))
print("Experiment users:", sample_ratings["userId"].nunique())

# --------------------------------------------------
# Train SVD
# --------------------------------------------------

reader = Reader(rating_scale=(0.5, 5.0))

data = Dataset.load_from_df(
    sample_ratings[["userId", "movieId", "rating"]],
    reader
)

trainset = data.build_full_trainset()

svd_model = SVD(
    n_factors=50,
    n_epochs=20,
    random_state=42
)

print("Training SVD...")
svd_model.fit(trainset)

# --------------------------------------------------
# Select a well-represented user
# --------------------------------------------------

selected_user = (
    sample_ratings.groupby("userId")
    .size()
    .idxmax()
)

user_ratings = sample_ratings[
    sample_ratings["userId"] == selected_user
].copy()

rated_movies = set(user_ratings["movieId"])

print("Selected user:", selected_user)
print("User rating history:", len(user_ratings))

# --------------------------------------------------
# Prepare genre features
# --------------------------------------------------

movie_data = movies.merge(
    genre_features,
    on="movieId",
    how="left"
)

genre_columns = [
    column
    for column in genre_features.columns
    if column.startswith("genre_")
]

genre_matrix = movie_data[genre_columns].fillna(0).values

# --------------------------------------------------
# Build rating-weighted genre preference profile
# --------------------------------------------------

user_movie_data = user_ratings.merge(
    movie_data[["movieId"] + genre_columns],
    on="movieId",
    how="inner"
)

# Higher-rated movies contribute more to genre preference.
# Ratings below 2.5 still contribute a small positive weight.
weights = np.maximum(
    user_movie_data["rating"].values - 2.5,
    0.1
)

user_genre_profile = np.average(
    user_movie_data[genre_columns].values,
    axis=0,
    weights=weights
)

# --------------------------------------------------
# Calculate content affinity
# --------------------------------------------------

content_scores = cosine_similarity(
    user_genre_profile.reshape(1, -1),
    genre_matrix
).flatten()

movie_data["content_score"] = content_scores

# --------------------------------------------------
# Candidate movies
# --------------------------------------------------

known_movie_ids = {
    trainset.to_raw_iid(inner_id)
    for inner_id in trainset.all_items()
}

candidate_movies = movie_data[
    (~movie_data["movieId"].isin(rated_movies))
    &
    (movie_data["movieId"].isin(known_movie_ids))
].copy()

# --------------------------------------------------
# SVD predicted ratings
# --------------------------------------------------

print("Predicting ratings...")

candidate_movies["svd_score"] = candidate_movies["movieId"].apply(
    lambda movie_id: svd_model.predict(
        selected_user,
        movie_id
    ).est
)

# --------------------------------------------------
# Normalize ratings to a fixed scale
# --------------------------------------------------

candidate_movies["svd_normalized"] = (
    candidate_movies["svd_score"] - 0.5
) / 4.5

candidate_movies["svd_normalized"] = (
    candidate_movies["svd_normalized"].clip(0, 1)
)

# Content cosine similarity is already in [0, 1]
candidate_movies["content_normalized"] = (
    candidate_movies["content_score"].clip(0, 1)
)

# --------------------------------------------------
# Hybrid scoring
# --------------------------------------------------

# Initial weighting; we'll tune it through evaluation.
candidate_movies["hybrid_score"] = (
    0.75 * candidate_movies["svd_normalized"]
    + 0.25 * candidate_movies["content_normalized"]
)

# --------------------------------------------------
# Top recommendations
# --------------------------------------------------

recommendations = candidate_movies.sort_values(
    "hybrid_score",
    ascending=False
).head(20)

print("\nIMPROVED HYBRID RECOMMENDATIONS")
print(
    recommendations[
        [
            "title",
            "genres",
            "svd_score",
            "content_score",
            "hybrid_score"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# Save results
# --------------------------------------------------

recommendations.to_csv(output_path, index=False)

print("\nHybrid recommendations saved successfully!")
print("Selected user:", selected_user)
print("Output:", output_path)