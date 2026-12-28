import pandas as pd
from pathlib import Path
from surprise import Dataset, Reader, KNNBasic

# Project paths
ROOT = Path(__file__).resolve().parents[1]
ratings_path = ROOT / "data" / "ml-32m" / "ratings.csv"
movies_path = ROOT / "data" / "ml-32m" / "movies.csv"

# Load ratings
print("Loading ratings...")
ratings = pd.read_csv(ratings_path)

# Sample ratings for manageable experimentation
sample_ratings = ratings.sample(n=100_000, random_state=42)

print("Sample size:", len(sample_ratings))

# Prepare Surprise dataset
reader = Reader(rating_scale=(0.5, 5.0))

data = Dataset.load_from_df(
    sample_ratings[["userId", "movieId", "rating"]],
    reader
)

trainset = data.build_full_trainset()

# Item-based collaborative filtering
similarity_options = {
    "name": "cosine",
    "user_based": False
}

model = KNNBasic(
    k=40,
    min_k=1,
    sim_options=similarity_options,
    verbose=True
)

print("Training item-based collaborative filtering model...")
model.fit(trainset)

# Select a user from the sample
selected_user = sample_ratings["userId"].iloc[0]

# Movies already rated by selected user
rated_movies = set(
    sample_ratings.loc[
        sample_ratings["userId"] == selected_user,
        "movieId"
    ]
)

# Load movie information
movies = pd.read_csv(movies_path)

# Candidate movies available in the training data
candidate_ids = [
    movie_id
    for movie_id in trainset.all_items()
    if trainset.to_raw_iid(movie_id) not in rated_movies
]

# Predict ratings for candidate movies
print("Generating recommendations...")

predictions = []

for inner_movie_id in candidate_ids:
    raw_movie_id = trainset.to_raw_iid(inner_movie_id)

    prediction = model.predict(
        selected_user,
        raw_movie_id
    )

    predictions.append({
        "movieId": int(raw_movie_id),
        "predicted_rating": prediction.est
    })

# Select top 20 recommendations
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

print("\nPERSONALIZED MOVIE RECOMMENDATIONS")
print(
    recommendations[
        ["title", "genres", "predicted_rating"]
    ].to_string(index=False)
)

# Save recommendations
output_path = ROOT / "output" / "collaborative_recommendations.csv"

recommendations.to_csv(output_path, index=False)

print("\nRecommendations saved successfully!")
print("Selected user:", selected_user)
print("Output:", output_path)