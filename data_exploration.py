import pandas as pd
import numpy as np

# Load datasets
ratings = pd.read_csv("data/ml-32m/ratings.csv")
movies = pd.read_csv("data/ml-32m/movies.csv")

print("=" * 50)
print("MOVIE RECOMMENDATION SYSTEM - DATA EXPLORATION")
print("=" * 50)

# 1. Dataset dimensions
print("\n--- Dataset Dimensions ---")
print("Ratings:", ratings.shape)
print("Movies:", movies.shape)
print("Unique users:", ratings["userId"].nunique())
print("Unique rated movies:", ratings["movieId"].nunique())

# 2. Data quality
print("\n--- Data Quality ---")
print("Missing values in ratings:", ratings.isnull().sum().sum())
print("Missing values in movies:", movies.isnull().sum().sum())
print("Duplicate rating rows:", ratings.duplicated().sum())
print("Duplicate movie rows:", movies.duplicated().sum())

# 3. Rating validation and distribution
print("\n--- Rating Analysis ---")
print("Rating range:", ratings["rating"].min(), "-", ratings["rating"].max())
print("Unique rating values:", sorted(ratings["rating"].unique()))
print("\nRating distribution:")
print(ratings["rating"].value_counts().sort_index())

# 4. User activity
user_activity = ratings.groupby("userId")["movieId"].count()

print("\n--- User Activity ---")
print("Average ratings per user:", round(user_activity.mean(), 2))
print("Median ratings per user:", user_activity.median())
print("Most active user rating count:", user_activity.max())

# 5. Movie popularity
movie_popularity = ratings.groupby("movieId").agg(
    rating_count=("rating", "count"),
    average_rating=("rating", "mean")
)

movie_popularity = movie_popularity.merge(
    movies[["movieId", "title"]],
    on="movieId",
    how="left"
)

print("\n--- Most Rated Movies ---")
print(
    movie_popularity.sort_values("rating_count", ascending=False)
    [["title", "rating_count", "average_rating"]]
    .head(10)
)

# 6. Genre analysis
genre_counts = (
    movies["genres"]
    .str.split("|")
    .explode()
    .value_counts()
)

print("\n--- Most Common Genres ---")
print(genre_counts.head(15))

# 7. Dataset sparsity
total_possible_ratings = (
    ratings["userId"].nunique() * movies["movieId"].nunique()
)

sparsity = 1 - (len(ratings) / total_possible_ratings)

print("\n--- Dataset Sparsity ---")
print("Possible user-movie combinations:", total_possible_ratings)
print("Observed ratings:", len(ratings))
print("Sparsity:", round(sparsity * 100, 4), "%")

print("\nExploration completed!")