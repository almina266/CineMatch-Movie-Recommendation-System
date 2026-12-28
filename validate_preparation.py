
from pathlib import Path
import pandas as pd

folder = Path("data/processed")

files = [
    "train_interactions.csv",
    "test_interactions.csv",
    "genre_features.csv",
    "user_features.csv",
    "movie_features.csv"
]

print("Checking processed files...\n")

for file in files:
    path = folder / file

    if path.exists():
        print(f"OK: {file} ({path.stat().st_size / (1024**2):.2f} MB)")
    else:
        print(f"MISSING: {file}")

train = pd.read_csv(folder / "train_interactions.csv")
test = pd.read_csv(folder / "test_interactions.csv")

print("\nTrain rows:", len(train))
print("Test rows:", len(test))
print("Total:", len(train) + len(test))

print("\nTrain missing values:", train.isnull().sum().sum())
print("Test missing values:", test.isnull().sum().sum())

genres = pd.read_csv(folder / "genre_features.csv")

print("\nGenre feature shape:", genres.shape)
print("Duplicate movie IDs:", genres["movieId"].duplicated().sum())

print("\nValidation completed.")
