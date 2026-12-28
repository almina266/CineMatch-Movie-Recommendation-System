
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer

# --------------------------------------------------
# 1. Paths and output folders
# --------------------------------------------------

data_dir = Path("data/ml-32m")
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load data
# --------------------------------------------------

print("Loading datasets...")

ratings = pd.read_csv(data_dir / "ratings.csv")
movies = pd.read_csv(data_dir / "movies.csv")

print("Ratings:", ratings.shape)
print("Movies:", movies.shape)

# --------------------------------------------------
# 3. Prepare rating interactions
# --------------------------------------------------

print("\nPreparing interaction data...")

interactions = ratings[
    ["userId", "movieId", "rating", "timestamp"]
].copy()

interactions["timestamp"] = pd.to_datetime(
    interactions["timestamp"],
    unit="s",
    utc=True
)

interactions = interactions.sort_values(
    "timestamp"
).reset_index(drop=True)

print("Interaction records:", len(interactions))
print("Unique users:", interactions["userId"].nunique())
print("Unique movies rated:", interactions["movieId"].nunique())

# --------------------------------------------------
# 4. Movie genre feature engineering
# --------------------------------------------------

print("\nEncoding movie genres...")

movie_features = movies.copy()

movie_features["genre_list"] = (
    movie_features["genres"]
    .str.split("|")
)

mlb = MultiLabelBinarizer()

genre_matrix = mlb.fit_transform(
    movie_features["genre_list"]
)

genre_features = pd.DataFrame(
    genre_matrix,
    columns=[
        f"genre_{genre}"
        for genre in mlb.classes_
    ]
)

genre_features.insert(
    0,
    "movieId",
    movie_features["movieId"].values
)

print("Number of genre features:", len(mlb.classes_))
print("Genre feature matrix:", genre_features.shape)

# --------------------------------------------------
# 5. Train/test split
# --------------------------------------------------

print("\nCreating train/test split...")

train_data, test_data = train_test_split(
    interactions,
    test_size=0.2,
    random_state=42
)

print("Training interactions:", len(train_data))
print("Testing interactions:", len(test_data))

# --------------------------------------------------
# 6. User activity features
# --------------------------------------------------

print("\nCalculating user activity...")

user_features = train_data.groupby("userId").agg(
    rating_count=("rating", "count"),
    average_rating=("rating", "mean")
).reset_index()

# --------------------------------------------------
# 7. Movie activity features
# --------------------------------------------------

print("\nCalculating movie activity...")

movie_activity = train_data.groupby("movieId").agg(
    rating_count=("rating", "count"),
    average_rating=("rating", "mean")
).reset_index()

movie_features = movie_features.merge(
    movie_activity,
    on="movieId",
    how="left"
)

movie_features["rating_count"] = (
    movie_features["rating_count"].fillna(0)
)

# --------------------------------------------------
# 8. Save processed data
# --------------------------------------------------

print("\nSaving processed datasets...")

train_data.to_csv(
    output_dir / "train_interactions.csv",
    index=False
)

test_data.to_csv(
    output_dir / "test_interactions.csv",
    index=False
)

genre_features.to_csv(
    output_dir / "genre_features.csv",
    index=False
)

user_features.to_csv(
    output_dir / "user_features.csv",
    index=False
)

movie_features.to_csv(
    output_dir / "movie_features.csv",
    index=False
)

# --------------------------------------------------
# 9. Summary
# --------------------------------------------------

print("\n" + "=" * 50)
print("DATA PREPARATION SUMMARY")
print("=" * 50)

print("Train records:", len(train_data))
print("Test records:", len(test_data))
print("Users in training:", train_data["userId"].nunique())
print("Movies in training:", train_data["movieId"].nunique())
print("Genre features:", len(mlb.classes_))

print("\nProcessed files saved to:", output_dir.resolve())
print("\nStage 3 processing script completed.")
