from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sklearn.feature_extraction.text import TfidfVectorizer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MOVIES_FILE = ROOT / "data" / "ml-32m" / "movies.csv"
RATINGS_FILE = ROOT / "data" / "ml-32m" / "ratings.csv"
TAGS_FILE = ROOT / "data" / "ml-32m" / "tags.csv"
FEEDBACK_FILE = ROOT / "data" / "user_feedback.csv"

OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

USER_ID = 999999

TOP_CANDIDATES = 1500
FINAL_RECOMMENDATIONS = 20

POPULARITY_CACHE = OUTPUT_DIR / "movie_popularity.csv"
POPULARITY_META = OUTPUT_DIR / "movie_popularity_meta.json"

CONTENT_MATRIX_CACHE = OUTPUT_DIR / "movie_content_matrix.npz"
CONTENT_IDS_CACHE = OUTPUT_DIR / "movie_content_ids.csv"
CONTENT_META_CACHE = OUTPUT_DIR / "movie_content_meta.json"

# Relevance weights
CONTENT_WEIGHT = 0.70
GENRE_WEIGHT = 0.25
POPULARITY_WEIGHT = 0.05

# Diversity strength
DIVERSITY_WEIGHT = 0.22

CONTENT_CACHE_VERSION = 1


# ============================================================
# LOAD MOVIES
# ============================================================

def load_movies():

    print("Loading movie metadata...")

    movies = pd.read_csv(MOVIES_FILE)

    movies["movieId"] = pd.to_numeric(
        movies["movieId"], errors="coerce"
    )

    movies = movies.dropna(subset=["movieId"])
    movies["movieId"] = movies["movieId"].astype(int)

    movies["title"] = movies["title"].fillna("").astype(str)
    movies["genres"] = movies["genres"].fillna("").astype(str)

    movies["genre_list"] = movies["genres"].apply(
        lambda x: [
            g for g in x.split("|")
            if g and g != "(no genres listed)"
        ]
    )

    return movies


# ============================================================
# CACHE FINGERPRINTS
# ============================================================

def file_fingerprint(path):

    if not path.exists():
        return None

    stat = path.stat()

    return {
        "size": stat.st_size,
        "mtime": stat.st_mtime
    }


def popularity_fingerprint():

    return {
        "ratings": file_fingerprint(RATINGS_FILE)
    }


def content_fingerprint():

    return {
        "version": CONTENT_CACHE_VERSION,
        "movies": file_fingerprint(MOVIES_FILE),
        "tags": file_fingerprint(TAGS_FILE)
    }


# ============================================================
# POPULARITY
# ============================================================

def calculate_popularity():

    if POPULARITY_CACHE.exists() and POPULARITY_META.exists():

        try:

            with open(POPULARITY_META, "r") as f:
                saved_meta = json.load(f)

            if saved_meta == popularity_fingerprint():

                print("Loading cached popularity data...")
                return pd.read_csv(POPULARITY_CACHE)

        except Exception:
            pass

    print("Calculating popularity from ratings...")
    print("This first calculation can take some time.")

    counts = {}
    sums = {}

    for chunk in pd.read_csv(
        RATINGS_FILE,
        usecols=["movieId", "rating"],
        chunksize=1_000_000
    ):

        grouped = chunk.groupby("movieId")["rating"].agg(
            ["count", "sum"]
        )

        for movie_id, row in grouped.iterrows():

            movie_id = int(movie_id)

            counts[movie_id] = (
                counts.get(movie_id, 0) + int(row["count"])
            )

            sums[movie_id] = (
                sums.get(movie_id, 0) + float(row["sum"])
            )

    popularity = pd.DataFrame({
        "movieId": list(counts.keys()),
        "rating_count": list(counts.values())
    })

    popularity["rating_sum"] = popularity["movieId"].map(sums)

    popularity["average_rating"] = (
        popularity["rating_sum"] / popularity["rating_count"]
    )

    global_mean = (
        popularity["rating_sum"].sum()
        / popularity["rating_count"].sum()
    )

    minimum_votes = popularity["rating_count"].quantile(0.90)

    popularity["weighted_rating"] = (
        popularity["rating_count"]
        / (popularity["rating_count"] + minimum_votes)
        * popularity["average_rating"]
        +
        minimum_votes
        / (popularity["rating_count"] + minimum_votes)
        * global_mean
    )

    popularity["popularity_normalized"] = (
        popularity["weighted_rating"].rank(pct=True)
    )

    popularity = popularity[
        [
            "movieId",
            "rating_count",
            "average_rating",
            "weighted_rating",
            "popularity_normalized"
        ]
    ]

    popularity.to_csv(POPULARITY_CACHE, index=False)

    with open(POPULARITY_META, "w") as f:
        json.dump(popularity_fingerprint(), f)

    print("Popularity cache saved.")

    return popularity


# ============================================================
# MOVIE CONTENT FEATURES
# ============================================================

def build_movie_documents(movies):

    print("Preparing movie content documents...")

    documents = movies[
        ["movieId", "title", "genre_list"]
    ].copy()

    documents["document"] = (
        documents["title"]
        + " "
        + documents["genre_list"].apply(
            lambda genres: " ".join(genres)
        )
    )

    if TAGS_FILE.exists():

        print("Loading movie tags...")

        tags = pd.read_csv(
            TAGS_FILE,
            usecols=["movieId", "tag"]
        )

        tags["tag"] = tags["tag"].fillna("").astype(str)

        tags = tags[
            tags["tag"].str.strip() != ""
        ]

        tag_text = tags.groupby("movieId")["tag"].agg(
            lambda values: " ".join(values.astype(str))
        )

        documents["tag_text"] = (
            documents["movieId"]
            .map(tag_text)
            .fillna("")
        )

        documents["document"] += " " + documents["tag_text"]

    documents["document"] = (
        documents["document"]
        .str.lower()
        .str.strip()
    )

    return documents


# ============================================================
# CONTENT MATRIX CACHE
# ============================================================

def load_or_build_content_matrix(movies):

    fingerprint = content_fingerprint()

    cache_exists = (
        CONTENT_MATRIX_CACHE.exists()
        and CONTENT_IDS_CACHE.exists()
        and CONTENT_META_CACHE.exists()
    )

    if cache_exists:

        try:

            with open(CONTENT_META_CACHE, "r") as f:
                saved_fingerprint = json.load(f)

            if saved_fingerprint == fingerprint:

                print("Loading cached content matrix...")

                matrix = sp.load_npz(CONTENT_MATRIX_CACHE)

                ids = pd.read_csv(
                    CONTENT_IDS_CACHE
                )["movieId"].to_numpy()

                if matrix.shape[0] == len(ids):
                    return matrix, ids

        except Exception:
            print("Cache invalid; rebuilding content matrix.")

    documents = build_movie_documents(movies)

    print("Building TF-IDF content matrix...")

    vectorizer = TfidfVectorizer(
        min_df=2,
        max_features=200_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode"
    )

    matrix = vectorizer.fit_transform(
        documents["document"]
    )

    movie_ids = documents["movieId"].to_numpy()

    sp.save_npz(CONTENT_MATRIX_CACHE, matrix)

    pd.DataFrame({
        "movieId": movie_ids
    }).to_csv(CONTENT_IDS_CACHE, index=False)

    with open(CONTENT_META_CACHE, "w") as f:
        json.dump(fingerprint, f)

    print("Content matrix cached.")

    return matrix, movie_ids


# ============================================================
# LOAD USER FEEDBACK
# ============================================================

def load_feedback():

    columns = [
        "userId",
        "movieId",
        "rating",
        "not_interested",
        "timestamp"
    ]

    if not FEEDBACK_FILE.exists():
        return pd.DataFrame(columns=columns)

    feedback = pd.read_csv(FEEDBACK_FILE)

    for column in columns:
        if column not in feedback.columns:
            feedback[column] = np.nan

    feedback["userId"] = pd.to_numeric(
        feedback["userId"], errors="coerce"
    )

    feedback["movieId"] = pd.to_numeric(
        feedback["movieId"], errors="coerce"
    )

    feedback["rating"] = pd.to_numeric(
        feedback["rating"], errors="coerce"
    )

    feedback = feedback.dropna(
        subset=["userId", "movieId"]
    )

    feedback = feedback[
        feedback["userId"] == USER_ID
    ].copy()

    feedback["movieId"] = feedback["movieId"].astype(int)

    feedback["not_interested"] = (
        feedback["not_interested"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"])
    )

    # If duplicate feedback exists, retain the latest record.
    feedback = feedback.drop_duplicates(
        subset=["movieId"],
        keep="last"
    )

    return feedback


# ============================================================
# PERSONALIZED CONTENT LEARNING
# ============================================================
def calculate_content_preference(
    matrix,
    matrix_movie_ids,
    feedback
):
    """
    Learn content preferences from user ratings and Not Interested feedback.

    Ratings >= 3.5 contribute positively.
    Ratings <= 2.5 contribute negatively.
    3-star ratings are neutral.
    Not Interested is a strong negative signal.
    """

    print("Learning personalized movie preferences...")

    movie_count = len(matrix_movie_ids)

    if feedback.empty:
        return np.full(movie_count, 0.5, dtype=np.float32)

    movie_id_to_row = {
        int(movie_id): index
        for index, movie_id in enumerate(matrix_movie_ids)
    }

    positive_rows = []
    positive_weights = []

    negative_rows = []
    negative_weights = []

    for _, row in feedback.iterrows():

        movie_id = int(row["movieId"])

        matrix_row = movie_id_to_row.get(movie_id)

        if matrix_row is None:
            continue

        if bool(row["not_interested"]):
            negative_rows.append(matrix_row)
            negative_weights.append(2.5)
            continue

        rating = row["rating"]

        if pd.isna(rating):
            continue

        rating = float(rating)

        if rating >= 3.5:
            positive_rows.append(matrix_row)
            positive_weights.append(rating - 3.0)

        elif rating <= 2.5:
            negative_rows.append(matrix_row)
            negative_weights.append(3.0 - rating)

    def build_weighted_profile(rows, weights):

        if not rows:
            return None

        selected = matrix[rows]

        weights_array = np.asarray(
            weights,
            dtype=np.float32
        )

        profile = selected.T @ weights_array

        if sp.issparse(profile):
            profile = profile.toarray()

        profile = np.asarray(
            profile,
            dtype=np.float32
        ).reshape(1, -1)

        profile_sparse = sp.csr_matrix(profile)

        norm = np.sqrt(
            profile_sparse.multiply(profile_sparse).sum()
        )

        if norm > 0:
            profile_sparse = profile_sparse / norm

        return profile_sparse

    positive_profile = build_weighted_profile(
        positive_rows,
        positive_weights
    )

    negative_profile = build_weighted_profile(
        negative_rows,
        negative_weights
    )

    positive_similarity = np.zeros(
        movie_count,
        dtype=np.float32
    )

    negative_similarity = np.zeros(
        movie_count,
        dtype=np.float32
    )

    if positive_profile is not None:

        similarity = matrix @ positive_profile.T

        if sp.issparse(similarity):
            similarity = similarity.toarray()

        positive_similarity = np.asarray(
            similarity,
            dtype=np.float32
        ).reshape(-1)

    if negative_profile is not None:

        similarity = matrix @ negative_profile.T

        if sp.issparse(similarity):
            similarity = similarity.toarray()

        negative_similarity = np.asarray(
            similarity,
            dtype=np.float32
        ).reshape(-1)

    affinity = (
        0.75 * positive_similarity
        - 0.75 * negative_similarity
    )

    affinity = np.nan_to_num(
        affinity,
        nan=0.0,
        posinf=1.0,
        neginf=-1.0
    )

    preference = np.clip(
        0.5 + affinity,
        0.0,
        1.0
    )

    print(
        f"Positive feedback: {len(positive_rows)} | "
        f"Negative feedback: {len(negative_rows)}"
    )

    return preference.astype(np.float32)

    # --------------------------------------------------------
    # Weighted taste profiles
    # --------------------------------------------------------

    def make_profile(rows, weights):

        if not rows:
            return None

        profile = matrix[rows].T @ np.asarray(
            weights, dtype=np.float32
        )

        profile = sp.csr_matrix(
            np.asarray(profile).reshape(1, -1)
        )

        norm = np.sqrt(
            profile.multiply(profile).sum()
        )

        if norm > 0:
            profile = profile / norm

        return profile

    positive_profile = make_profile(
        positive_rows, positive_weights
    )

    negative_profile = make_profile(
        negative_rows, negative_weights
    )

    positive_similarity = np.zeros(n_movies)
    negative_similarity = np.zeros(n_movies)

    if positive_profile is not None:

        positive_similarity = np.asarray(
            matrix @ positive_profile.T
        ).reshape(-1)

    if negative_profile is not None:

        negative_similarity = np.asarray(
            matrix @ negative_profile.T
        ).reshape(-1)

    # --------------------------------------------------------
    # Direct similarity to individual rated movies
    # --------------------------------------------------------

    direct_affinity = np.zeros(n_movies)
    direct_weight_sum = np.zeros(n_movies)

    if direct_rows:

        rated_matrix = matrix[direct_rows]

        similarities = (
            matrix @ rated_matrix.T
        ).toarray()

        for column, signal in enumerate(direct_signals):

            # Neutral ratings contribute no directional signal.
            if abs(signal) < 0.05:
                continue

            weight = abs(signal)

            direct_affinity += (
                similarities[:, column] * signal * weight
            )

            direct_weight_sum += (
                similarities[:, column] * weight
            )

    direct_affinity = np.divide(
        direct_affinity,
        direct_weight_sum,
        out=np.zeros_like(direct_affinity),
        where=direct_weight_sum > 0
    )

    # Profile affinity and direct-neighbor affinity are blended.
    profile_affinity = (
        positive_similarity - negative_similarity
    )

    # Convert sparse matrices to dense arrays before NumPy operations.
    if sp.issparse(profile_affinity):
        profile_affinity = profile_affinity.toarray()

    elif hasattr(profile_affinity, "A"):
        profile_affinity = profile_affinity.A

    profile_affinity = np.asarray(
        profile_affinity,
        dtype=np.float64
    ).reshape(-1)

    profile_affinity = np.nan_to_num(
        profile_affinity,
        nan=0.0,
        posinf=1.0,
        neginf=-1.0
    )

    profile_affinity = np.clip(
        profile_affinity,
        -1.0,
        1.0
    )

    affinity = (
        0.60 * profile_affinity
        + 0.40 * direct_affinity
    )

    preference = np.clip(
        0.5 + 0.5 * affinity,
        0.0,
        1.0
    )

    print(
        f"Positive movies learned: {len(positive_rows)}"
    )

    print(
        f"Negative movies learned: {len(negative_rows)}"
    )

    print(
        f"Direct feedback signals: {len(direct_rows)}"
    )

    return preference


# ============================================================
# GENRE PREFERENCES
# ============================================================

def build_genre_profile(movies, feedback):

    if feedback.empty:
        return {}

    feedback = feedback.merge(
        movies[["movieId", "genre_list"]],
        on="movieId",
        how="left"
    )

    genre_values = {}

    for _, row in feedback.iterrows():

        genres = row.get("genre_list", [])

        if not isinstance(genres, list):
            continue

        if bool(row["not_interested"]):

            signal = -1.0

        elif pd.notna(row["rating"]):

            signal = (
                float(row["rating"]) - 3.0
            ) / 2.0

        else:
            continue

        for genre in genres:

            genre_values.setdefault(
                genre, []
            ).append(signal)

    profile = {}

    for genre, values in genre_values.items():

        # Slight smoothing prevents one rating from
        # completely dominating a genre.
        average = np.mean(values)

        confidence = len(values) / (
            len(values) + 2.0
        )

        profile[genre] = average * confidence

    return profile


def calculate_genre_preference(movies, profile):

    scores = []

    for genres in movies["genre_list"]:

        values = [
            profile[genre]
            for genre in genres
            if genre in profile
        ]

        if not values:

            scores.append(0.5)

        else:

            scores.append(
                np.clip(
                    0.5 + np.mean(values) * 0.5,
                    0.0,
                    1.0
                )
            )

    return np.asarray(scores)


# ============================================================
# FRANCHISE DETECTION
# ============================================================

STOPWORDS = {
    "the", "a", "an", "and", "of", "to", "in",
    "on", "for", "from", "with", "part", "chapter"
}

SEQUEL_WORDS = {
    "ii", "iii", "iv", "v", "vi",
    "2", "3", "4", "5", "6",
    "two", "three", "four", "five",
    "return", "returns", "rise", "rising",
    "revenge", "legacy", "origins"
}


def franchise_key(title):

    title = str(title).lower()

    # Remove year suffix.
    title = re.sub(r"\(\d{4}\)", "", title)

    # Normalize punctuation.
    title = re.sub(r"[^a-z0-9\s]", " ", title)

    tokens = [
        token for token in title.split()
        if token not in STOPWORDS
    ]

    # Remove sequel markers.
    tokens = [
        token for token in tokens
        if token not in SEQUEL_WORDS
    ]

    if len(tokens) >= 2:
        return " ".join(tokens[:2])

    if tokens:
        return tokens[0]

    return ""


# ============================================================
# DIVERSITY-AWARE RANKING
# ============================================================

def diversify_recommendations(
    candidates,
    content_matrix,
    movie_id_to_row
):

    if candidates.empty:
        return candidates.copy()

    candidates = candidates.reset_index(
        drop=True
    ).copy()

    count = len(candidates)

    print(
        f"Applying diversity-aware ranking "
        f"to {count} candidates..."
    )

    candidate_rows = [
        movie_id_to_row[int(movie_id)]
        for movie_id in candidates["movieId"]
    ]

    candidate_vectors = content_matrix[
        candidate_rows
    ]

    content_similarity = (
        candidate_vectors @ candidate_vectors.T
    ).toarray()

    content_similarity = np.clip(
        content_similarity, 0.0, 1.0
    )

    # --------------------------------------------------------
    # Genre overlap
    # --------------------------------------------------------

    genre_sets = [
        set(genres) if isinstance(genres, list)
        else set()
        for genres in candidates["genre_list"]
    ]

    all_genres = sorted(
        set().union(*genre_sets)
    ) if genre_sets else []

    genre_index = {
        genre: index
        for index, genre in enumerate(all_genres)
    }

    genre_matrix = np.zeros(
        (count, len(all_genres)),
        dtype=np.float32
    )

    for row_idx, genres in enumerate(genre_sets):

        for genre in genres:

            genre_matrix[
                row_idx,
                genre_index[genre]
            ] = 1.0

    intersections = (
        genre_matrix @ genre_matrix.T
    )

    counts = genre_matrix.sum(axis=1)

    unions = (
        counts[:, None]
        + counts[None, :]
        - intersections
    )

    genre_similarity = np.divide(
        intersections,
        unions,
        out=np.zeros_like(
            intersections, dtype=float
        ),
        where=unions > 0
    )

    # Combine text similarity and genre similarity.
    similarity = (
        0.55 * content_similarity
        + 0.45 * genre_similarity
    )

    # --------------------------------------------------------
    # Franchise repetition penalty
    # --------------------------------------------------------

    franchise_keys = [
        franchise_key(title)
        for title in candidates["title"]
    ]

    same_franchise = np.zeros(
        (count, count),
        dtype=np.float32
    )

    for i in range(count):

        for j in range(i + 1, count):

            if (
                franchise_keys[i]
                and franchise_keys[i] == franchise_keys[j]
            ):

                same_franchise[i, j] = 1.0
                same_franchise[j, i] = 1.0

    # --------------------------------------------------------
    # Greedy MMR selection
    # --------------------------------------------------------

    relevance = candidates[
        "relevance_score"
    ].to_numpy(dtype=float)

    selected = []
    selected_scores = []

    available = np.ones(
        count, dtype=bool
    )

    limit = min(
        FINAL_RECOMMENDATIONS,
        count
    )

    while len(selected) < limit:

        if selected:

            redundancy = similarity[
                :, selected
            ].max(axis=1)

            franchise_penalty = same_franchise[
                :, selected
            ].max(axis=1)

        else:

            redundancy = np.zeros(count)
            franchise_penalty = np.zeros(count)

        ranking_score = (
            (1.0 - DIVERSITY_WEIGHT)
            * relevance
            -
            DIVERSITY_WEIGHT
            * redundancy
            -
            0.12
            * franchise_penalty
        )

        ranking_score[~available] = -np.inf

        best = int(
            np.argmax(ranking_score)
        )

        if not np.isfinite(
            ranking_score[best]
        ):
            break

        selected.append(best)

        selected_scores.append(
            float(ranking_score[best])
        )

        available[best] = False

    result = candidates.iloc[
        selected
    ].copy()

    result["diversified_score"] = (
        selected_scores
    )

    return result.reset_index(drop=True)


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    movies = load_movies()

    popularity = calculate_popularity()

    movies = movies.merge(
        popularity,
        on="movieId",
        how="left"
    )

    movies["popularity_normalized"] = (
        movies["popularity_normalized"]
        .fillna(0.0)
    )

    print("Loading personal feedback...")

    feedback = load_feedback()

    print(
        f"Feedback entries loaded: {len(feedback)}"
    )

    content_matrix, content_movie_ids = (
        load_or_build_content_matrix(movies)
    )

    movie_id_to_row = {
        int(movie_id): index
        for index, movie_id in enumerate(
            content_movie_ids
        )
    }

    # --------------------------------------------------------
    # Content preference
    # --------------------------------------------------------

    content_preferences = (
        calculate_content_preference(
            content_matrix,
            content_movie_ids,
            feedback
        )
    )

    preference_map = {
        int(movie_id): float(score)
        for movie_id, score in zip(
            content_movie_ids,
            content_preferences
        )
    }

    movies["content_preference"] = (
        movies["movieId"]
        .map(preference_map)
        .fillna(0.5)
    )

    # --------------------------------------------------------
    # Genre preference
    # --------------------------------------------------------

    genre_profile = build_genre_profile(
        movies,
        feedback
    )

    movies["genre_preference"] = (
        calculate_genre_preference(
            movies,
            genre_profile
        )
    )

    # --------------------------------------------------------
    # Exclude movies already rated or disliked
    # --------------------------------------------------------

    if not feedback.empty:

        already_seen = set(
            feedback["movieId"].astype(int)
        )

        movies = movies[
            ~movies["movieId"].isin(
                already_seen
            )
        ].copy()

    # --------------------------------------------------------
    # Personalized relevance
    # --------------------------------------------------------

    movies["relevance_score"] = (
        CONTENT_WEIGHT
        * movies["content_preference"]
        +
        GENRE_WEIGHT
        * movies["genre_preference"]
        +
        POPULARITY_WEIGHT
        * movies["popularity_normalized"]
    )

    # --------------------------------------------------------
    # Broader candidate pool
    # --------------------------------------------------------

    candidates = movies.sort_values(
        "relevance_score",
        ascending=False
    ).head(
        TOP_CANDIDATES
    ).copy()

    candidates.to_csv(
        OUTPUT_DIR / "advanced_candidates.csv",
        index=False
    )

    # --------------------------------------------------------
    # Diversity-aware final ranking
    # --------------------------------------------------------

    recommendations = (
        diversify_recommendations(
            candidates,
            content_matrix,
            movie_id_to_row
        )
    )

    output_columns = [
        "movieId",
        "title",
        "genres",
        "content_preference",
        "genre_preference",
        "popularity_normalized",
        "relevance_score",
        "diversified_score"
    ]

    recommendations = recommendations[
        output_columns
    ]

    output_file = (
        OUTPUT_DIR
        / "advanced_recommendations.csv"
    )

    recommendations.to_csv(
        output_file,
        index=False
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("FINAL PERSONALIZED RECOMMENDATIONS")
    print("=" * 60)

    print(
        recommendations[
            [
                "title",
                "genres",
                "content_preference",
                "relevance_score",
                "diversified_score"
            ]
        ].to_string(index=False)
    )

    print("\nRecommendations saved to:")
    print(output_file)

    print("\nRecommendation pipeline completed.")


if __name__ == "__main__":
    main()