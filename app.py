# app.py

import streamlit as st
import json
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from groq import Groq
from config import (
    MOVIES_METADATA_PATH, FAISS_INDEX_PATH,
    CHUNKS_METADATA_PATH, CONTEXT_FILE,
    EMBEDDING_MODEL_NAME, GROQ_MODEL_NAME,
    GROQ_API_KEY, TOP_K_CHUNKS,
    MAX_MOVIES_RETURNED, MAX_CHUNKS_PER_MOVIE
)

st.set_page_config(
    page_title="Assistant de recommandation de films",
    page_icon="🎬",
    layout="wide"
)


def load_resources():
    movies = pd.read_parquet(MOVIES_METADATA_PATH)
    with open(CHUNKS_METADATA_PATH, "r", encoding="utf-8") as f:
        chunks_metadata = json.load(f)
    index = faiss.read_index(FAISS_INDEX_PATH)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return movies, chunks_metadata, index, model


@st.cache_resource
def get_resources():
    return load_resources()


def load_system_context():
    with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
        return f.read().strip()


def search_chunks(query, index, model, k=TOP_K_CHUNKS):
    q_emb = model.encode([query]).astype("float32")
    distances, indices = index.search(q_emb, k)
    return distances[0], indices[0]


def aggregate_results(indices, distances, chunks_metadata, movies):
    movie_scores = {}
    movie_chunks = {}

    for idx, dist in zip(indices, distances):
        meta = chunks_metadata[int(idx)]
        movie_id = meta["movie_id"]

        if movie_id not in movie_scores or dist < movie_scores[movie_id]:
            movie_scores[movie_id] = dist

        movie_chunks.setdefault(movie_id, []).append(meta["chunk_text"])

    sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1])[:MAX_MOVIES_RETURNED]

    results = []
    for movie_id, score in sorted_movies:
        row = movies.iloc[movie_id]
        results.append({
            "title": row["title"],
            "genres": row.get("genres_list", []),
            "release_date": row.get("release_date", ""),
            "overview": row.get("overview", ""),
            "score": float(score),
            "chunks": movie_chunks[movie_id],
        })
    return results


def build_context(results):
    lines = []
    for r in results:
        chunks_preview = "\n".join(r["chunks"][:MAX_CHUNKS_PER_MOVIE])
        line = (
            f"Titre: {r['title']}\n"
            f"Genres: {', '.join(r['genres'])}\n"
            f"Date: {r['release_date']}\n"
            f"Résumé: {r['overview']}\n"
            f"Extraits:\n{chunks_preview}\n"
        )
        lines.append(line)
    return "\n---\n".join(lines)


def call_groq(user_query, context):
    if GROQ_API_KEY is None:
        raise ValueError("GROQ_API_KEY n'est pas défini dans .env")

    client = Groq(api_key=GROQ_API_KEY)
    system_prompt = load_system_context()

    completion = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Contexte :\n{context}\n\nRequête : {user_query}"}
        ],
        temperature=0.7,
        max_tokens=800,
    )

    return completion.choices[0].message.content


st.title("Assistant de recommandation de films 🎬")
st.markdown(
    "Ce tableau de bord recherche des films à partir d'une requête en langage naturel, "
    "affiche les résultats FAISS, puis génère une réponse finale avec Groq."
)

movies, chunks_metadata, index, model = get_resources()

user_query = st.text_input("Pose ta question cinéma :", value="Je cherche un thriller psychologique avec un retournement de situation inattendu")

if user_query:
    distances, indices = search_chunks(user_query, index, model)
    results = aggregate_results(indices, distances, chunks_metadata, movies)
    context = build_context(results)

    st.subheader("Réponse Groq")
    try:
        answer = call_groq(user_query, context)
        st.write(answer)
    except Exception as e:
        st.error(f"Erreur Groq : {e}")

    st.subheader("Résultats FAISS")
    for r in results:
        with st.expander(f"{r['title']} — score {r['score']:.4f}"):
            st.write("**Genres :**", ", ".join(r["genres"]))
            st.write("**Date de sortie :**", r["release_date"])
            st.write("**Résumé :**", r["overview"])
            st.write("**Extraits utilisés :**")
            for c in r["chunks"][:MAX_CHUNKS_PER_MOVIE]:
                st.code(c)
