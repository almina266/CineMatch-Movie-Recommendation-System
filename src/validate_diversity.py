import pandas as pd
from itertools import combinations

FILE = "output/advanced_recommendations.csv"

print("Loading existing recommendations...")
df = pd.read_csv(FILE).head(20)

def get_genres(value):
    if pd.isna(value) or value == "(no genres listed)":
        return set()
    return set(value.split("|"))

genre_sets = [get_genres(g) for g in df["genres"]]

all_genres = set()
for genres in genre_sets:
    all_genres.update(genres)

similarities = []

for a, b in combinations(genre_sets, 2):
    union = a | b
    similarity = len(a & b) / len(union) if union else 0
    similarities.append(similarity)

average_similarity = (
    sum(similarities) / len(similarities)
    if similarities else 0
)

print("\n===== DIVERSITY VALIDATION =====")
print("Recommendations analyzed:", len(df))
print("Distinct genres represented:", len(all_genres))
print("Genres:", sorted(all_genres))
print("Average pairwise genre similarity:", round(average_similarity, 4))
print("================================")