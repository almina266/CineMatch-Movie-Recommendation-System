from pathlib import Path
import pandas as pd
import subprocess
import sys
import shutil

ROOT = Path(__file__).resolve().parents[1]

FEEDBACK_FILE = ROOT / "data" / "user_feedback.csv"
MOVIES_FILE = ROOT / "data" / "ml-32m" / "movies.csv"
RECOMMENDATIONS_FILE = ROOT / "output" / "advanced_recommendations.csv"

USER_ID = 999999

BACKUP_FILE = ROOT / "output" / "feedback_test_backup.csv"


def run_recommender():

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "advanced_recommender.py")
        ],
        cwd=ROOT,
        check=True
    )


def get_recommendations():

    recommendations = pd.read_csv(RECOMMENDATIONS_FILE)

    return recommendations["movieId"].tolist()


def main():

    print("\nFEEDBACK RESPONSIVENESS TEST")
    print("===========================\n")

    if FEEDBACK_FILE.exists():
        shutil.copy2(FEEDBACK_FILE, BACKUP_FILE)
        original_feedback = pd.read_csv(FEEDBACK_FILE)
    else:
        original_feedback = pd.DataFrame(
            columns=[
                "userId",
                "movieId",
                "rating",
                "not_interested",
                "timestamp"
            ]
        )

    try:

        movies = pd.read_csv(MOVIES_FILE)

        user_feedback = original_feedback[
            original_feedback["userId"] == USER_ID
        ]

        already_rated = set(
            user_feedback["movieId"].astype(int)
        )

        candidates = movies[
            ~movies["movieId"].isin(already_rated)
        ]

        candidates = candidates[
            candidates["genres"].notna()
            & (candidates["genres"] != "(no genres listed)")
        ]

        if candidates.empty:
            print("No suitable test movie found.")
            return

        test_movie = candidates.iloc[0]

        test_movie_id = int(test_movie["movieId"])
        test_movie_title = test_movie["title"]

        print("Temporary test movie:")
        print(test_movie_title)
        print("Movie ID:", test_movie_id)

        print("\nGenerating baseline recommendations...")

        run_recommender()

        baseline = get_recommendations()

        print("\nTemporarily adding a 5-star rating...")

        temporary_feedback = pd.DataFrame(
            [{
                "userId": USER_ID,
                "movieId": test_movie_id,
                "rating": 5.0,
                "not_interested": False,
                "timestamp": pd.Timestamp.now().timestamp()
            }]
        )

        updated_feedback = pd.concat(
            [original_feedback, temporary_feedback],
            ignore_index=True
        )

        updated_feedback.to_csv(
            FEEDBACK_FILE,
            index=False
        )

        run_recommender()

        updated = get_recommendations()

        print("\nRESULTS")
        print("=======")

        print("Baseline recommendation count:", len(baseline))
        print("Updated recommendation count:", len(updated))

        print(
            "Recommendations changed:",
            baseline != updated
        )

        removed = set(baseline) - set(updated)
        added = set(updated) - set(baseline)

        print("\nRemoved from recommendations:", len(removed))
        print("New recommendations:", len(added))

        if baseline == updated:
            print(
                "\nWARNING: Recommendations did not change "
                "after temporary feedback."
            )
        else:
            print(
                "\nSUCCESS: Feedback affected recommendation ranking."
            )

    finally:

        print("\nRestoring original feedback...")

        if BACKUP_FILE.exists():
            shutil.copy2(BACKUP_FILE, FEEDBACK_FILE)
            BACKUP_FILE.unlink()

        print("Original feedback restored.")

        print("\nRegenerating original recommendations...")

        run_recommender()

        print("\nTest completed safely.")


if __name__ == "__main__":
    main()