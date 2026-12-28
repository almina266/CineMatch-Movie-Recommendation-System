import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Output folder
output_dir = Path("output/eda")
output_dir.mkdir(parents=True, exist_ok=True)

# Load datasets
ratings = pd.read_csv("data/ml-32m/ratings.csv")
movies = pd.read_csv("data/ml-32m/movies.csv")

sns.set_theme(style="whitegrid")

# 1. Rating Distribution
plt.figure(figsize=(10, 6))
sns.countplot(data=ratings, x="rating")
plt.title("Distribution of Movie Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")
plt.savefig(output_dir / "rating_distribution.png", dpi=300)
plt.close()

# 2. User Activity Distribution
user_activity = ratings.groupby("userId").size()

plt.figure(figsize=(10, 6))
sns.histplot(user_activity, bins=50, log_scale=(False, True))
plt.title("Distribution of User Rating Activity")
plt.xlabel("Number of Ratings per User")
plt.ylabel("Number of Users (log scale)")
plt.savefig(output_dir / "user_activity.png", dpi=300)
plt.close()

# 3. Most Rated Movies
movie_counts = ratings.groupby("movieId").size().nlargest(20)
popular_movies = movies[movies["movieId"].isin(movie_counts.index)].copy()
popular_movies["rating_count"] = popular_movies["movieId"].map(movie_counts)

popular_movies = popular_movies.sort_values("rating_count", ascending=True)

plt.figure(figsize=(12, 8))
plt.barh(popular_movies["title"], popular_movies["rating_count"])
plt.title("Top 20 Most Rated Movies")
plt.xlabel("Number of Ratings")
plt.ylabel("Movie")
plt.tight_layout()
plt.savefig(output_dir / "popular_movies.png", dpi=300)
plt.close()

# 4. Genre Distribution
genre_counts = (
    movies["genres"]
    .str.split("|")
    .explode()
    .value_counts()
    .drop("(no genres listed)", errors="ignore")
)

plt.figure(figsize=(12, 7))
genre_counts.head(15).sort_values().plot(kind="barh")
plt.title("Most Common Movie Genres")
plt.xlabel("Number of Movies")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig(output_dir / "genre_distribution.png", dpi=300)
plt.close()

# 5. Average Rating vs Rating Count
movie_stats = ratings.groupby("movieId").agg(
    rating_count=("rating", "count"),
    average_rating=("rating", "mean")
)

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=movie_stats,
    x="rating_count",
    y="average_rating",
    alpha=0.4
)
plt.xscale("log")
plt.title("Movie Average Ratings vs Popularity")
plt.xlabel("Number of Ratings (log scale)")
plt.ylabel("Average Rating")
plt.savefig(output_dir / "rating_vs_popularity.png", dpi=300)
plt.close()

# 6. Rating Count Distribution Across Movies
plt.figure(figsize=(10, 6))
sns.histplot(movie_stats["rating_count"], bins=50, log_scale=(True, True))
plt.title("Distribution of Movie Rating Counts")
plt.xlabel("Number of Ratings per Movie (log scale)")
plt.ylabel("Number of Movies (log scale)")
plt.savefig(output_dir / "movie_rating_counts.png", dpi=300)
plt.close()

print("All 6 visualizations generated successfully!")
print(f"Saved in: {output_dir.resolve()}")
