import pandas as pd
import numpy as np
from pathlib import Path
from surprise import Dataset, Reader, SVD

ROOT = Path(__file__).resolve().parents[1]

ratings_path = ROOT / "data" / "ml-32m" / "ratings.csv"
output_path = ROOT / "output" / "ranking_evaluation.csv"

TOP_K = 10
RELEVANCE_THRESHOLD = 4.0
SAMPLE_SIZE = 100_000

print("Loading ratings...")

ratings = pd.read_csv(ratings_path)

# Consistent reproducible sample
sample = ratings.sample(n=SAMPLE_SIZE, random_state=42)

reader = Reader(rating_scale=(0.5, 5.0))
data = Dataset.load_from_df(
    sample[["userId", "movieId", "rating"]],
    reader
)

print("Creating train/test split...")

raw_ratings = list(data.raw_ratings)
rng = np.random.RandomState(42)
rng.shuffle(raw_ratings)

split_index = int(len(raw_ratings) * 0.8)

train_raw = raw_ratings[:split_index]
test_raw = raw_ratings[split_index:]

trainset = data.construct_trainset(train_raw)
testset = data.construct_testset(test_raw)

print("Training SVD...")

model = SVD(
    n_factors=50,
    n_epochs=20,
    random_state=42
)

model.fit(trainset)

print("Preparing relevant test movies...")

# Relevant movies are those rated >= 4 in the test set
test_df = pd.DataFrame(
    testset,
    columns=["userId", "movieId", "rating"]
)

relevant_by_user = (
    test_df[test_df["rating"] >= RELEVANCE_THRESHOLD]
    .groupby("userId")["movieId"]
    .apply(set)
    .to_dict()
)

# Train ratings for excluding already-seen movies
train_df = pd.DataFrame(
    train_raw,
    columns=["userId", "movieId", "rating", "timestamp"]
)

seen_by_user = (
    train_df.groupby("userId")["movieId"]
    .apply(set)
    .to_dict()
)

# Candidate movies from the training set
all_movies = set(train_df["movieId"].unique())

print("Evaluating top-10 recommendations...")

precisions = []
recalls = []
ndcgs = []

users_evaluated = 0

for user_id, relevant_movies in relevant_by_user.items():

    seen_movies = seen_by_user.get(user_id, set())

    candidates = all_movies - seen_movies

    if not relevant_movies or not candidates:
        continue

    # Predict scores for candidate movies
    scored_movies = []

    for movie_id in candidates:
        prediction = model.predict(user_id, movie_id)
        scored_movies.append((movie_id, prediction.est))

    scored_movies.sort(key=lambda x: x[1], reverse=True)

    top_movies = [
        movie_id for movie_id, score in scored_movies[:TOP_K]
    ]

    recommended_relevant = [
        movie_id for movie_id in top_movies
        if movie_id in relevant_movies
    ]

    precision = len(recommended_relevant) / TOP_K

    recall = (
        len(recommended_relevant) / len(relevant_movies)
    )

    # NDCG@10
    dcg = 0.0

    for rank, movie_id in enumerate(top_movies):
        if movie_id in relevant_movies:
            dcg += 1 / np.log2(rank + 2)

    ideal_relevant_count = min(len(relevant_movies), TOP_K)

    idcg = sum(
        1 / np.log2(rank + 2)
        for rank in range(ideal_relevant_count)
    )

    ndcg = dcg / idcg if idcg > 0 else 0.0

    precisions.append(precision)
    recalls.append(recall)
    ndcgs.append(ndcg)

    users_evaluated += 1

print("\nRANKING EVALUATION RESULTS")

results = pd.DataFrame([{
    "Model": "SVD",
    "Precision@10": np.mean(precisions),
    "Recall@10": np.mean(recalls),
    "NDCG@10": np.mean(ndcgs),
    "Users Evaluated": users_evaluated
}])

print(results.to_string(index=False))

results.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)