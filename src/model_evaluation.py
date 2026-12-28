import pandas as pd
from pathlib import Path
from surprise import Dataset, Reader, SVD, KNNBasic, accuracy
from surprise.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

ratings_path = ROOT / "data" / "ml-32m" / "ratings.csv"
output_path = ROOT / "output" / "model_evaluation.csv"

print("Loading ratings...")

ratings = pd.read_csv(ratings_path)

sample_ratings = ratings.sample(
    n=100_000,
    random_state=42
)

reader = Reader(rating_scale=(0.5, 5.0))

data = Dataset.load_from_df(
    sample_ratings[["userId", "movieId", "rating"]],
    reader
)

trainset, testset = train_test_split(
    data,
    test_size=0.20,
    random_state=42
)

results = []

# Global mean baseline
print("\nEvaluating global mean baseline...")

global_mean = trainset.global_mean

baseline_predictions = [
    (uid, iid, true_rating, global_mean, {})
    for uid, iid, true_rating in testset
]

baseline_mae = accuracy.mae(
    baseline_predictions,
    verbose=False
)

baseline_rmse = accuracy.rmse(
    baseline_predictions,
    verbose=False
)

results.append({
    "Model": "Global Mean Baseline",
    "RMSE": baseline_rmse,
    "MAE": baseline_mae
})

# SVD
print("\nTraining SVD...")

svd_model = SVD(
    n_factors=50,
    n_epochs=20,
    random_state=42
)

svd_model.fit(trainset)

svd_predictions = svd_model.test(testset)

svd_mae = accuracy.mae(
    svd_predictions,
    verbose=False
)

svd_rmse = accuracy.rmse(
    svd_predictions,
    verbose=False
)

results.append({
    "Model": "SVD",
    "RMSE": svd_rmse,
    "MAE": svd_mae
})

# Item-based KNN
print("\nTraining item-based collaborative filtering...")

item_model = KNNBasic(
    k=40,
    min_k=1,
    sim_options={
        "name": "cosine",
        "user_based": False
    },
    verbose=False
)

item_model.fit(trainset)

item_predictions = item_model.test(testset)

item_mae = accuracy.mae(
    item_predictions,
    verbose=False
)

item_rmse = accuracy.rmse(
    item_predictions,
    verbose=False
)

results.append({
    "Model": "Item-Based KNN",
    "RMSE": item_rmse,
    "MAE": item_mae
})

# Results
evaluation = pd.DataFrame(results)

evaluation = evaluation.sort_values(
    "RMSE",
    ascending=True
)

print("\nMODEL EVALUATION RESULTS")
print(evaluation.to_string(index=False))

evaluation.to_csv(
    output_path,
    index=False
)

print("\nEvaluation saved to:", output_path)