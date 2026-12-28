
import subprocess
import sys
import html
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CineMatch | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

ROOT = Path(__file__).resolve().parent
MOVIES_FILE = ROOT / "data" / "ml-32m" / "movies.csv"
FEEDBACK_FILE = ROOT / "data" / "user_feedback.csv"
RECOMMENDATIONS_FILE = ROOT / "output" / "advanced_recommendations.csv"
RECOMMENDER_SCRIPT = ROOT / "src" / "advanced_recommender.py"

USER_ID = 999999

PAGES = ["Home", "Discover", "Recommendations", "My Taste"]


# ============================================================
# SESSION STATE
# ============================================================

if "page_nav" not in st.session_state:
    st.session_state.page_nav = "Home"

if "notice" not in st.session_state:
    st.session_state.notice = None

if "pipeline_log" not in st.session_state:
    st.session_state.pipeline_log = ""


def navigate_to(page):
    st.session_state.page_nav = page


# ============================================================
# CINEMATIC THEME
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    color-scheme: dark;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
}
[data-testid="stApp"] {
    background-image: url("https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?auto=format&fit=crop&w=2400&q=90") !important;
    background-size: cover !important;
    background-position: center top !important;
    background-attachment: fixed !important;
    background-repeat: no-repeat !important;
}

[data-testid="stAppViewContainer"] {
    color: #f5f6ff !important;
    background: transparent !important;
}

[data-testid="stAppViewContainer"] > .main,
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: transparent !important;
}
[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 1450px;
    padding-top: 1.6rem;
    padding-bottom: 4rem;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span {
    color: #f0f1fa;
}

h1, h2, h3, h4 {
    color: #ffffff !important;
}

[data-testid="stWidgetLabel"] *,
label,
.stRadio label,
.stSelectbox label,
.stTextInput label,
.stSlider label {
    color: #f4f5fc !important;
}

[data-testid="stSidebar"] {
    background: #101321;
}

[data-testid="stHorizontalBlock"] {
    gap: 1.2rem;
}

.brand {
    font-size: 1.8rem;
    font-weight: 900;
    letter-spacing: -1px;
    color: white;
    padding-top: .4rem;
}

.brand-purple {
    color: #c1a0ff;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 4rem 3rem;
    min-height: 365px;
    border-radius: 26px;
    border: 1px solid rgba(255,255,255,.14);
    background-image:
        url("https://images.unsplash.com/photo-1440404653325-ab127d49abc1?auto=format&fit=crop&w=2000&q=90");
    background-size: cover;
    background-position: center;
    box-shadow: 0 24px 70px rgba(0,0,0,.45);
    margin-bottom: 2.5rem;
}

.hero-eyebrow {
    color: #c4a4ff !important;
    font-weight: 800;
    font-size: .78rem;
    letter-spacing: 4px;
}

.hero-title {
    font-size: clamp(2.6rem, 5vw, 4.8rem);
    line-height: 1.06;
    font-weight: 900;
    letter-spacing: -3px;
    color: white !important;
    margin: .8rem 0 1rem;
}

.hero-description {
    max-width: 590px;
    font-size: 1.05rem;
    line-height: 1.8;
    color: #e0e2ee !important;
}

.section-title {
    font-size: 1.8rem;
    font-weight: 800;
    color: #fff !important;
    margin: 1.2rem 0 .25rem;
}

.section-subtitle {
    color: #bfc3d5 !important;
    margin-bottom: 1.5rem;
}

.movie-card {
    background: linear-gradient(145deg, #222438, #11131f);
    border: 1px solid rgba(255,255,255,.13);
    border-radius: 19px;
    padding: 1.35rem;
    min-height: 155px;
    box-shadow: 0 15px 35px rgba(0,0,0,.3);
    margin-bottom: .8rem;
}

.movie-badge {
    display: inline-block;
    color: #e2d0ff !important;
    background: rgba(139,92,246,.17);
    border: 1px solid rgba(167,139,250,.4);
    border-radius: 20px;
    font-size: .72rem;
    font-weight: 800;
    letter-spacing: 1px;
    padding: .32rem .7rem;
    margin-bottom: .8rem;
}

.movie-title {
    font-size: 1.16rem;
    font-weight: 800;
    line-height: 1.5;
    color: white !important;
}

.movie-genres {
    font-size: .88rem;
    color: #bfc3d5 !important;
    margin-top: .55rem;
}

div[data-testid="stMetric"] {
    background: rgba(24,27,43,.96);
    border: 1px solid #363b54;
    border-radius: 16px;
    padding: 1rem;
}

[data-testid="stMetricValue"],
[data-testid="stMetricLabel"] {
    color: white !important;
}

/* FIX NAVIGATION AND BUTTON TRANSPARENCY */

.stButton > button,
.stButton > button[kind="primary"],
.stButton > button[kind="secondary"],
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-secondary"] {
    background: linear-gradient(135deg, #7855c9, #50329c) !important;
    background-color: #50329c !important;
    color: #ffffff !important;
    opacity: 1 !important;
    border: 1px solid #9373db !important;
    border-radius: 12px !important;
    min-height: 45px;
    font-weight: 700 !important;
    box-shadow: none !important;
    filter: none !important;
}

.stButton > button p,
.stButton > button span {
    color: #ffffff !important;
    opacity: 1 !important;
}

.stButton > button::before,
.stButton > button::after,
[data-testid="stBaseButton-primary"]::before,
[data-testid="stBaseButton-secondary"]::before {
    background: transparent !important;
    opacity: 0 !important;
    box-shadow: none !important;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #9271df, #694bb7) !important;
    border-color: #c7adff !important;
    opacity: 1 !important;
    transform: translateY(-1px);
}



div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #191c2b !important;
    color: white !important;
    border-color: #454963 !important;
}

input, textarea {
    color: white !important;
    background: #191c2b !important;
}

[data-testid="stSlider"] {
    color: white !important;
}

[data-testid="stRadio"] label {
    color: #f5f5ff !important;
}

hr {
    border-color: #34384d;
}

.footer {
    text-align: center;
    color: #9da3b9;
    font-size: .8rem;
    padding: 1.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def load_movies():
    if not MOVIES_FILE.exists():
        return pd.DataFrame()

    try:
        df = pd.read_csv(MOVIES_FILE)
    except Exception:
        return pd.DataFrame()

    if "movieId" not in df.columns:
        return pd.DataFrame()

    if "title" not in df.columns:
        df["title"] = "Untitled"

    if "genres" not in df.columns:
        df["genres"] = ""

    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")
    df["title"] = df["title"].fillna("Untitled")
    df["genres"] = df["genres"].fillna("")

    return df.dropna(subset=["movieId"])


def load_feedback():
    columns = [
        "userId", "movieId", "rating",
        "not_interested", "timestamp"
    ]

    if not FEEDBACK_FILE.exists():
        return pd.DataFrame(columns=columns)

    try:
        df = pd.read_csv(FEEDBACK_FILE)
    except Exception:
        return pd.DataFrame(columns=columns)

    for column in columns:
        if column not in df.columns:
            df[column] = False if column == "not_interested" else pd.NA

    df["userId"] = pd.to_numeric(df["userId"], errors="coerce")
    df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

    df["not_interested"] = (
        df["not_interested"].astype(str).str.lower()
        .isin(["true", "1", "yes"])
    )

    return df[columns]


@st.cache_data(show_spinner=False)
def read_recommendations_file():
    if not RECOMMENDATIONS_FILE.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(RECOMMENDATIONS_FILE)
    except Exception:
        return pd.DataFrame()


def load_recommendations():
    df = read_recommendations_file().copy()

    if df.empty:
        return df

    if "movieId" not in df.columns:
        for candidate in ["movie_id", "movieID", "MovieID"]:
            if candidate in df.columns:
                df = df.rename(columns={candidate: "movieId"})
                break

    movies = load_movies()

    if "movieId" in df.columns:
        df["movieId"] = pd.to_numeric(df["movieId"], errors="coerce")

        if not movies.empty:
            catalog = movies[["movieId", "title", "genres"]].drop_duplicates(
                subset=["movieId"]
            )

            df = df.merge(
                catalog,
                on="movieId",
                how="left",
                suffixes=("", "_catalog")
            )

            for column in ["title", "genres"]:
                catalog_column = column + "_catalog"

                if catalog_column in df.columns:
                    if column not in df.columns:
                        df[column] = df[catalog_column]
                    else:
                        df[column] = df[column].fillna(df[catalog_column])

    if "title" not in df.columns:
        df["title"] = "Unknown Movie"

    if "genres" not in df.columns:
        df["genres"] = ""

    df["title"] = df["title"].fillna("Unknown Movie")
    df["genres"] = df["genres"].fillna("")

    return df


# ============================================================
# FEEDBACK / RECOMMENDER
# ============================================================

def save_feedback(movie_id, rating=None, not_interested=False):
    df = load_feedback()

    if not df.empty:
        df = df[
            ~(
                (df["userId"] == USER_ID)
                & (df["movieId"] == int(movie_id))
            )
        ].copy()

    new_row = pd.DataFrame([{
        "userId": USER_ID,
        "movieId": int(movie_id),
        "rating": float(rating) if rating is not None else pd.NA,
        "not_interested": bool(not_interested),
        "timestamp": int(datetime.now().timestamp())
    }])

    df = pd.concat([df, new_row], ignore_index=True)

    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FEEDBACK_FILE, index=False)

    load_feedback.clear()


def regenerate_recommendations():
    if not RECOMMENDER_SCRIPT.exists():
        st.error("The recommendation script could not be found.")
        return False

    try:
        result = subprocess.run(
            [sys.executable, str(RECOMMENDER_SCRIPT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=900
        )
    except subprocess.TimeoutExpired:
        st.error("Recommendation generation timed out.")
        return False
    except Exception as error:
        st.error(f"Could not start recommender: {error}")
        return False

    output = (result.stdout or "").strip()
    error_output = (result.stderr or "").strip()

    st.session_state["pipeline_log"] = output[-5000:]

    if result.returncode != 0:
        st.error("Recommendation generation failed.")

        if error_output:
            st.code(error_output[-8000:], language="text")
        elif output:
            st.code(output[-8000:], language="text")

        return False

    if error_output:
        st.session_state["pipeline_warnings"] = error_output[-4000:]

    st.cache_data.clear()

    return True


def feedback_for(movie_id):
    df = load_feedback()

    if df.empty:
        return None

    rows = df[
        (df["userId"] == USER_ID)
        & (df["movieId"] == int(movie_id))
    ]

    return rows.iloc[-1] if not rows.empty else None


def submit_feedback(movie_id, rating=None, not_interested=False):
    save_feedback(
        movie_id,
        rating=rating,
        not_interested=not_interested
    )

    with st.spinner("Applying feedback and rebuilding recommendations..."):
        success = regenerate_recommendations()

    if success:
        st.session_state["notice"] = (
            "Your feedback was saved and recommendations were rebuilt."
        )
        st.rerun()
    else:
        st.session_state["notice"] = (
            "Your feedback was saved, but recommendations could not be rebuilt."
        )
        st.rerun()


# ============================================================
# NAVIGATION — SAFE BUTTON-BASED NAVIGATION
# ============================================================

brand_col, nav_col = st.columns([1, 3])

with brand_col:
    st.markdown(
        '<div class="brand">CINE<span class="brand-purple">MATCH</span> ✦</div>',
        unsafe_allow_html=True
    )

with nav_col:
    nav_columns = st.columns(4)

    for index, nav_page in enumerate(PAGES):
        with nav_columns[index]:
            if st.button(
                nav_page,
                key=f"nav_{nav_page}",
                use_container_width=True,
                type=(
                    "primary"
                    if st.session_state.page_nav == nav_page
                    else "secondary"
                )
            ):
                navigate_to(nav_page)
                st.rerun()

page = st.session_state.page_nav

if st.session_state.notice:
    st.success(st.session_state.notice)
    st.session_state.notice = None


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <div class="hero-eyebrow">YOUR PERSONAL CINEMA</div>
        <div class="hero-title">Find your next<br>obsession.</div>
        <div class="hero-description">
            Thousands of stories. One experience tailored to you.
            Rate movies, discover hidden gems, and build your own
            personalized movie universe.
        </div>
    </div>
    """, unsafe_allow_html=True)

    feedback = load_feedback()

    personal = (
        feedback[feedback["userId"] == USER_ID]
        if not feedback.empty else feedback
    )

    ratings = (
        personal["rating"].dropna()
        if not personal.empty
        else pd.Series(dtype=float)
    )

    m1, m2, m3 = st.columns(3)

    m1.metric("Your feedback", len(personal))
    m2.metric("Movies rated", len(ratings))
    m3.metric(
        "Average rating",
        f"{ratings.mean():.1f} / 5" if len(ratings) else "—"
    )

    st.markdown(
        '<div class="section-title">Your next movie starts here</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Choose where you want to explore.</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="movie-card">
            <div class="movie-badge">DISCOVER</div>
            <div class="movie-title">Explore the movie universe</div>
            <div class="movie-genres">
                Search movies, browse genres, and rate the films
                you already know.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "Explore movies →",
            key="home_discover",
            use_container_width=True
        ):
            navigate_to("Discover")
            st.rerun()

    with c2:
        st.markdown("""
        <div class="movie-card">
            <div class="movie-badge">MADE FOR YOU</div>
            <div class="movie-title">Your personalized picks</div>
            <div class="movie-genres">
                Explore the latest results from your movie
                recommendation engine.
            </div>
        </div>
        """, unsafe_allow_html=True)

        if st.button(
            "View recommendations →",
            key="home_recommendations",
            use_container_width=True
        ):
            navigate_to("Recommendations")
            st.rerun()


# ============================================================
# DISCOVER
# ============================================================

elif page == "Discover":

    st.markdown(
        '<div class="section-title">Discover movies</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Find a movie and tell us what you think.</div>',
        unsafe_allow_html=True
    )

    movies = load_movies()

    if movies.empty:
        st.error(f"Movie catalogue not found: {MOVIES_FILE}")
        st.stop()

    search_col, genre_col = st.columns([2, 1])

    with search_col:
        query = st.text_input(
            "Search by title",
            placeholder="Interstellar, Harry Potter, Inception..."
        )

    with genre_col:
        genres = sorted({
            g
            for item in movies["genres"].astype(str)
            for g in item.split("|")
            if g and g != "(no genres listed)"
        })

        genre = st.selectbox("Genre", ["All genres"] + genres)

    filtered = movies.copy()

    if query:
        filtered = filtered[
            filtered["title"].str.contains(
                query,
                case=False,
                na=False,
                regex=False
            )
        ]

    if genre != "All genres":
        filtered = filtered[
            filtered["genres"].str.contains(
                genre,
                case=False,
                na=False,
                regex=False
            )
        ]

    st.caption(f"{len(filtered):,} movies found")

    if filtered.empty:
        st.info("No matching movies. Try another title or genre.")

    else:
        filtered = filtered.sort_values("title")

        selected_title = st.selectbox(
            "Select a movie",
            filtered["title"].tolist()
        )

        movie = filtered[filtered["title"] == selected_title].iloc[0]
        movie_id = int(movie["movieId"])

        safe_title = html.escape(str(movie["title"]))
        safe_genres = html.escape(str(movie["genres"]))

        st.markdown(
            f"""
            <div class="movie-card">
                <div class="movie-badge">MOVIE SPOTLIGHT</div>
                <div class="movie-title">{safe_title}</div>
                <div class="movie-genres">{safe_genres}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        old_feedback = feedback_for(movie_id)
        initial_rating = 3.0

        if old_feedback is not None and pd.notna(old_feedback["rating"]):
            initial_rating = float(old_feedback["rating"])

        rating = st.slider(
            "Your rating",
            0.5, 5.0, initial_rating, 0.5,
            key=f"discover_rating_{movie_id}"
        )

        a, b = st.columns(2)

        with a:
            if st.button("⭐ Save rating", use_container_width=True):
                submit_feedback(movie_id, rating=rating)

        with b:
            if st.button("👎 Not interested", use_container_width=True):
                submit_feedback(movie_id, not_interested=True)


# ============================================================
# RECOMMENDATIONS
# ============================================================

elif page == "Recommendations":

    st.markdown(
        '<div class="section-title">Picked for you ✨</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Recommendations generated by your personalized pipeline.</div>',
        unsafe_allow_html=True
    )

    recommendations = load_recommendations()

    if recommendations.empty:

        st.warning("No recommendation results found.")

        if st.button("Generate recommendations", type="primary"):
            with st.spinner("Generating recommendations..."):
                if regenerate_recommendations():
                    st.session_state.notice = (
                        "Recommendations generated successfully."
                    )
                    st.rerun()

    else:

        score_columns = [
            "diversified_score",
            "relevance_score",
            "content_preference",
            "score",
            "prediction",
            "estimated_rating"
        ]

        score_column = next(
            (c for c in score_columns if c in recommendations.columns),
            None
        )

        if score_column:
            recommendations[score_column] = pd.to_numeric(
                recommendations[score_column],
                errors="coerce"
            )

            recommendations = recommendations.sort_values(
                score_column,
                ascending=False,
                na_position="last"
            )

        count = st.selectbox(
            "Display",
            [12, 20, 30, 50],
            index=1
        )

        recommendations = recommendations.head(count)

        for start in range(0, len(recommendations), 2):

            columns = st.columns(2)

            for offset, container in enumerate(columns):

                index = start + offset

                if index >= len(recommendations):
                    break

                movie = recommendations.iloc[index]

                safe_title = html.escape(
                    str(movie.get("title", "Unknown Movie"))
                )
                safe_genres = html.escape(
                    str(movie.get("genres", ""))
                )

                with container:

                    st.markdown(
                        f"""
                        <div class="movie-card">
                            <div class="movie-badge">RECOMMENDED</div>
                            <div class="movie-title">{safe_title}</div>
                            <div class="movie-genres">{safe_genres}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    if score_column and pd.notna(movie.get(score_column)):
                        st.caption(
                            f"Match score · {movie[score_column]:.3f}"
                        )

                    movie_id = movie.get("movieId")

                    if pd.notna(movie_id):

                        movie_id = int(movie_id)
                        previous = feedback_for(movie_id)
                        initial_rating = 3.0

                        if previous is not None and pd.notna(previous["rating"]):
                            initial_rating = float(previous["rating"])

                        rating = st.slider(
                            "Rate this movie",
                            0.5, 5.0, initial_rating, 0.5,
                            key=f"rec_rating_{movie_id}"
                        )

                        x, y = st.columns(2)

                        with x:
                            if st.button(
                                "⭐ Rate",
                                key=f"rec_save_{movie_id}",
                                use_container_width=True
                            ):
                                submit_feedback(movie_id, rating=rating)

                        with y:
                            if st.button(
                                "👎 Dismiss",
                                key=f"rec_dismiss_{movie_id}",
                                use_container_width=True
                            ):
                                submit_feedback(
                                    movie_id,
                                    not_interested=True
                                )

        st.divider()

        if st.button("🔄 Rebuild recommendations", type="primary"):
            with st.spinner("Rebuilding recommendations..."):
                success = regenerate_recommendations()

            if success:
                st.session_state.notice = (
                    "Recommendations rebuilt successfully."
                )
                st.rerun()

        # No empty pipeline output panel is shown.
        # Logs are retained internally for troubleshooting.


# ============================================================
# MY TASTE
# ============================================================

elif page == "My Taste":

    st.markdown(
        '<div class="section-title">Your movie taste ❤️</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-subtitle">Your ratings and dismissed movies.</div>',
        unsafe_allow_html=True
    )

    feedback = load_feedback()

    if not feedback.empty:
        feedback = feedback[feedback["userId"] == USER_ID].copy()

    if feedback.empty:

        st.info("You haven't rated any movies yet. Start in Discover.")

    else:

        movies = load_movies()

        if not movies.empty:
            feedback = feedback.merge(
                movies[["movieId", "title", "genres"]],
                on="movieId",
                how="left"
            )

        rated = feedback[feedback["rating"].notna()]
        dismissed = feedback[feedback["not_interested"] == True]

        m1, m2, m3 = st.columns(3)

        m1.metric("Feedback", len(feedback))
        m2.metric("Rated movies", len(rated))
        m3.metric("Dismissed", len(dismissed))

        if not rated.empty:
            st.markdown("### Your ratings")

            st.dataframe(
                rated[["title", "genres", "rating"]].sort_values(
                    "rating",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )

        if not dismissed.empty:
            st.markdown("### Not interested")

            st.dataframe(
                dismissed[["title", "genres"]],
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<hr>
<div class="footer">
    C I N E M A T C H &nbsp; ✦ &nbsp; YOUR TASTE. YOUR NEXT STORY.
</div>
""", unsafe_allow_html=True)
