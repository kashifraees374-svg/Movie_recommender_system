import os
import pickle

import pandas as pd
import requests
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")


def fetch_poster(movie_id):
    try:
        res = requests.get(
            'https://api.themoviedb.org/3/movie/{}'.format(movie_id),
            params={'api_key': TMDB_API_KEY, 'language': 'en-US'},
            timeout=10,
        )
        path = res.json().get('poster_path')
        if path:
            return "https://image.tmdb.org/t/p/w500" + path
    except Exception:
        pass
    return "https://via.placeholder.com/500x750?text=No+Poster"


def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    similarities = cosine_similarity(vectors[movie_index], vectors).ravel()
    movies_list = sorted(list(enumerate(similarities)), reverse=True, key=lambda x: x[1])[1:6]

    recommend_movies = []
    recommended_movies_posters = []
    for i in movies_list:
        movie_id = movies.iloc[i[0]].movie_id
        recommend_movies.append(movies.iloc[i[0]].title)
        recommended_movies_posters.append(fetch_poster(movie_id))
    return recommend_movies, recommended_movies_posters


@st.cache_resource
def load_data():
    movie_list = pickle.load(open('movies.pkl', 'rb'))
    df = pd.DataFrame(movie_list)
    cv = CountVectorizer(max_features=5000, stop_words='english')
    vecs = cv.fit_transform(df['tags'])
    return df, vecs


movies, vectors = load_data()

st.title('Movie recommendation System')

selected_movie_name = st.selectbox(
    'How would you like to recommend?',
    movies['title'].values
)

if st.button('Recommend'):
    names, poster = recommend(selected_movie_name)

    cols = st.columns(5)
    for col, name, img in zip(cols, names, poster):
        with col:
            st.text(name)
            st.image(img)