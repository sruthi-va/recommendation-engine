import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD

# ------------------------------
# Sample User Interaction Data
# ------------------------------
interactions = pd.DataFrame({
    "user_id": [1,1,1,2,2,3,3,4,4,5],
    "content_id": [101,102,103,101,104,102,105,101,105,103],
    "rating": [5,4,3,4,5,5,4,3,5,4]
})

# -----------------------------
# Sample Content Metadata
# -----------------------------
content = pd.DataFrame({
    "content_id": [101,102,103,104,105],
    "title": [
        "Machine Learning Basics",
        "Deep Learning Guide",
        "SQL for Analytics",
        "Cloud Computing Intro",
        "Data Engineering Pipelines"
    ],
    "description": [
        "Beginner machine learning concepts and models",
        "Neural networks and deep learning techniques",
        "SQL queries and analytics workflows",
        "Cloud infrastructure and distributed systems",
        "ETL pipelines and big data engineering"
    ]
})

# -----------------------------
# Collaborative Filtering
# -----------------------------
user_item_matrix = interactions.pivot_table(
    index="user_id",
    columns="content_id",
    values="rating"
).fillna(0)

# Matrix factorization using SVD
svd = TruncatedSVD(n_components=2, random_state=42)
latent_matrix = svd.fit_transform(user_item_matrix)

# User similarity
user_similarity = cosine_similarity(latent_matrix)

# -----------------------------
# Content-Based Filtering
# -----------------------------
tfidf = TfidfVectorizer(stop_words="english")

tfidf_matrix = tfidf.fit_transform(content["description"])

content_similarity = cosine_similarity(tfidf_matrix)

# -----------------------------
# Recommendation Function
# -----------------------------
def recommend_content(user_id, top_n=3):
    user_index = user_id - 1

    # Similar users
    similar_users = np.argsort(user_similarity[user_index])[::-1][1:]

    # Content already seen
    seen_content = set(
        interactions[interactions["user_id"] == user_id]["content_id"]
    )

    scores = {}

    # Collaborative filtering score
    for sim_user in similar_users:
        sim_user_id = sim_user + 1

        sim_user_interactions = interactions[
            interactions["user_id"] == sim_user_id
        ]

        for _, row in sim_user_interactions.iterrows():
            content_id = row["content_id"]

            if content_id not in seen_content:
                scores[content_id] = scores.get(content_id, 0) + row["rating"]

    # Sort recommendations
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    recommended_ids = [item[0] for item in ranked[:top_n]]

    return content[content["content_id"].isin(recommended_ids)][
        ["content_id", "title"]
    ]

# -----------------------------
# Example Usage
# -----------------------------
if __name__ == "__main__":
    user_id = 1
    recommendations = recommend_content(user_id)

    print(f"Recommended content for User {user_id}:")
    print(recommendations)
