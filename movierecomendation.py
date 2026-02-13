import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# Preprocess genres
movies['genres'] = movies['genres'].str.replace('|', ' ', regex=False)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['genres'])

# Content similarity
content_similarity = cosine_similarity(tfidf_matrix)

# Create index mapping
movie_indices = pd.Series(movies.index, index=movies['title']).drop_duplicates()

# Content-based recommendation
def content_recommend(movie_title, top_n=5):
    if movie_title not in movie_indices:
        return "Movie not found!"
    
    idx = movie_indices[movie_title]
    scores = list(enumerate(content_similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    scores = scores[1:top_n+1]
    movie_ids = [i[0] for i in scores]
    
    return movies[['title', 'genres']].iloc[movie_ids]


# ---- TEST OUTPUT ----
if __name__ == "__main__":
    print("\nRecommended Movies:\n")
    print(content_recommend("Toy Story (1995)"))
