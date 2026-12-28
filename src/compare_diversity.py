
import pandas as pd
from itertools import combinations

CANDIDATES_FILE = "output/advanced_candidates.csv"
RECOMMENDATIONS_FILE = "output/advanced_recommendations.csv"


def get_genres(value):
    if pd.isna(value) or value == "(no genres listed)":
        return set()
    return set(value.split("|"))


def evaluate(data):

    data = data.head(20)

    genre_sets = [
        get_genres(value)
        for value in data["genres"]
    ]

    distinct_genres = set()

    for genres in genre_sets:
        distinct_genres.update(genres)

    similarities = []

    for a, b in combinations(genre_sets, 2):

        union = a | b

        similarity = (
            len(a & b) / len(union)
            if union else 0
        )

        similarities.append(similarity)

    average_similarity = (
        sum(similarities) / len(similarities)
        if similarities else 0
    )

    return len(distinct_genres), average_similarity


print("Loading baseline and diversified recommendations...")

candidates = pd.read_csv(CANDIDATES_FILE)
recommendations = pd.read_csv(RECOMMENDATIONS_FILE)

baseline = candidates.sort_values(
    "relevance_score",
    ascending=False
).head(20)

# Preserve greedy selection order.
diversified = recommendations.head(20)

baseline_genres, baseline_similarity = evaluate(baseline)
diverse_genres, diverse_similarity = evaluate(diversified)

print("\n========== DIVERSITY COMPARISON ==========")

print("\nBaseline Relevance Ranking:")
print("Distinct genres:", baseline_genres)
print("Average pairwise similarity:", round(baseline_similarity, 4))

print("\nDiversified Ranking:")
print("Distinct genres:", diverse_genres)
print("Average pairwise similarity:", round(diverse_similarity, 4))

print("\nGenre coverage change:", diverse_genres - baseline_genres)

print(
    "Similarity change:",
    round(diverse_similarity - baseline_similarity, 4)
)

print("=========================================")
