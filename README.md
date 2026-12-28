# 🎬 CineMatch – Movie Recommendation System

CineMatch is a personalized movie recommendation system built using Python, Machine Learning, and Streamlit. It helps users discover movies based on their interests, preferences, and feedback.

## 🎯 Project Objective

The objective of this project is to develop an interactive movie recommendation application that uses machine learning techniques to provide personalized movie suggestions.

## ✨ Features

- Personalized movie recommendations.
- Content-based filtering.
- Collaborative filtering.
- Hybrid recommendation approach.
- Movie popularity analysis.
- User rating and feedback support.
- Recommendation diversification.
- Interactive Streamlit interface.
- Exploratory Data Analysis and visualizations.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- SciPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- MovieLens 32M Dataset

## 🤖 Machine Learning Approaches

The project explores multiple recommendation techniques:

1. Popularity-Based Recommendation
2. Content-Based Filtering
3. Collaborative Filtering
4. Matrix Factorization using SVD
5. Hybrid Recommendation
6. Personalized Recommendation

## 📊 Model Evaluation

The SVD model achieved the following results:

| Metric | Result |
|---|---:|
| RMSE | 0.979258 |
| MAE | 0.755041 |

Ranking evaluation:

| Metric | Result |
|---|---:|
| Precision@10 | 0.002194 |
| Recall@10 | 0.021006 |
| NDCG@10 | 0.012383 |

## 📈 Exploratory Data Analysis

The project includes visualizations covering:

- Movie genre distribution
- Rating distribution
- Popular movies
- Movie rating counts
- Rating versus popularity
- User activity

## 📁 Project Structure

```text
CineMatch-Movie-Recommendation-System/
│
├── app.py
├── data_exploration.py
├── data_preparation.py
├── eda_visualizations.py
├── validate_preparation.py
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── advanced_recommender.py
│   ├── collaborative_filtering.py
│   ├── content_based_recommender.py
│   ├── hybrid_recommender.py
│   ├── matrix_factorization.py
│   ├── personalized_recommender.py
│   ├── popularity_recommender.py
│   └── ...
│
└── output/
    └── eda/
```

## 🚀 Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/almina266/CineMatch-Movie-Recommendation-System.git
```

### 2. Navigate to the project directory

```bash
cd CineMatch-Movie-Recommendation-System
```

### 3. Install dependencies

```bash
pip install -r requirements-project.txt
```

### 4. Download the dataset

Download the MovieLens 32M dataset from:

https://grouplens.org/datasets/movielens/32m/

Extract the dataset into the appropriate `data/ml-32m/` directory.

### 5. Run the application

```bash
streamlit run app.py
```

## 👩‍💻 Developer

**Almina R Navas**

B.Tech Computer Science Engineering (Data Science)

GitHub: [@almina266](https://github.com/almina266)

---

⭐ If you find this project interesting, consider giving it a star!