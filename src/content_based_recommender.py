
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

# Paths
data_dir = Path("data/ml-32m")
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

# Load movie metadata and genre features
movies = pd.read_csv(data_dir / "movies.csv")
genre_features = pd.read_csv("data/processed/genre_features.csv")

# Combine movie information and genre features
movie_data = movies.merge(
    genre_features,
    on="movieId",
    how="left"
)

# Extract genre feature columns
feature_columns = [
    column for column in genre_features.columns
    if column.startswith("genre_")
]

feature_matrix = movie_data[feature_columns].values

# Select a movie to find similar movies
selected_movie = "Toy Story (1995)"

matches = movie_data[
    movie_data["title"] == selected_movie
]

if matches.empty:
    print("Movie not found!")
else:
    movie_index = matches.index[0]

    # Compare selected movie against all movies
    similarities = cosine_similarity(
        feature_matrix[movie_index].reshape(1, -1),
        feature_matrix
    )[0]

    movie_data["similarity"] = similarities

    # Exclude the selected movie itself
    recommendations = movie_data[
        movie_data["movieId"] !=
        movie_data.iloc[movie_index]["movieId"]
    ]

    recommendations = recommendations.sort_values(
        "similarity",
        ascending=False
    )

    print("\nMOVIES SIMILAR TO:", selected_movie)
    print("=" * 50)

    print(
        recommendations[
            ["title", "genres", "similarity"]
        ].head(20).to_string(index=False)
    )

    recommendations.to_csv(
        output_dir / "content_based_recommendations.csv",
        index=False
    )

    print("\nRecommendations saved successfully!")
