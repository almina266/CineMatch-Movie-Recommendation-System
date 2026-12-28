
import pandas as pd
from pathlib import Path

# Paths
data_dir = Path("data/ml-32m")
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

# Load data
ratings = pd.read_csv(data_dir / "ratings.csv")
movies = pd.read_csv(data_dir / "movies.csv")

# Calculate movie statistics
movie_stats = ratings.groupby("movieId").agg(
    rating_count=("rating", "count"),
    average_rating=("rating", "mean")
).reset_index()

# Merge movie titles
movie_stats = movie_stats.merge(
    movies[["movieId", "title"]],
    on="movieId",
    how="left"
)

# Bayesian weighted rating to avoid favoring movies
# with very few ratings
C = ratings["rating"].mean()
m = movie_stats["rating_count"].quantile(0.90)

movie_stats["weighted_rating"] = (
    (movie_stats["rating_count"] /
     (movie_stats["rating_count"] + m))
    * movie_stats["average_rating"]
    +
    (m /
     (movie_stats["rating_count"] + m))
    * C
)

# Rank movies
recommendations = movie_stats.sort_values(
    "weighted_rating",
    ascending=False
)

# Display top recommendations
print("\nTOP 20 POPULAR MOVIE RECOMMENDATIONS\n")

print(
    recommendations[
        ["title", "rating_count", "average_rating", "weighted_rating"]
    ].head(20).to_string(index=False)
)

# Save results
recommendations.to_csv(
    output_dir / "popularity_recommendations.csv",
    index=False
)

print("\nRecommendations saved successfully!")