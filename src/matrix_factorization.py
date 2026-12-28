import pandas as pd
from pathlib import Path
from surprise import Dataset, Reader, SVD

# Project paths
ROOT = Path(__file__).resolve().parents[1]
ratings_path = ROOT / "data" / "ml-32m" / "ratings.csv"
movies_path = ROOT / "data" / "ml-32m" / "movies.csv"

# Load ratings
print("Loading ratings...")
ratings = pd.read_csv(ratings_path)

# Sample for manageable experimentation
sample_ratings = ratings.sample(n=100_000, random_state=42)

print("Sample size:", len(sample_ratings))

# Prepare Surprise dataset
reader = Reader(rating_scale=(0.5, 5.0))

data = Dataset.load_from_df(
    sample_ratings[["userId", "movieId", "rating"]],
    reader
)

trainset = data.build_full_trainset()

# SVD model
model = SVD(
    n_factors=50,
    n_epochs=20,
    random_state=42
)

print("Training SVD matrix factorization model...")
model.fit(trainset)

# Select user
selected_user = sample_ratings["userId"].iloc[0]

# Movies already rated by user
rated_movies = set(
    sample_ratings.loc[
        sample_ratings["userId"] == selected_user,
        "movieId"
    ]
)

# Movie metadata
movies = pd.read_csv(movies_path)

# Candidates included in training data
candidate_ids = [
    trainset.to_raw_iid(inner_movie_id)
    for inner_movie_id in trainset.all_items()
    if trainset.to_raw_iid(inner_movie_id) not in rated_movies
]

print("Generating recommendations...")

predictions = []

for movie_id in candidate_ids:
    prediction = model.predict(
        selected_user,
        movie_id
    )

    predictions.append({
        "movieId": int(movie_id),
        "predicted_rating": prediction.est
    })

# Top 20 recommendations
recommendations = pd.DataFrame(predictions)

recommendations = recommendations.sort_values(
    "predicted_rating",
    ascending=False
).head(20)

recommendations = recommendations.merge(
    movies[["movieId", "title", "genres"]],
    on="movieId",
    how="left"
)

print("\nSVD PERSONALIZED RECOMMENDATIONS")
print(
    recommendations[
        ["title", "genres", "predicted_rating"]
    ].to_string(index=False)
)

# Save output
output_path = ROOT / "output" / "svd_recommendations.csv"

recommendations.to_csv(output_path, index=False)

print("\nRecommendations saved successfully!")
print("Selected user:", selected_user)
print("Output:", output_path)