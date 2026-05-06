
import os
import json
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

load_dotenv()  # charge .env

from config import (
     FAISS_INDEX_PATH, METADATA_PATH,
    CHUNKS_METADATA_PATH, CONTEXT_FILE,
    EMBEDDING_MODEL_NAME, GROQ_MODEL_NAME,
    GROQ_API_KEY, 
    
)





def load_system_context():
    with open(CONTEXT_FILE, "r", encoding="utf-8") as f:
        return f.read()


def load_resources():
    print(" Chargement des métadonnées films...")
    movies = pd.read_parquet(METADATA_PATH)

    print(" Chargement des métadonnées chunks...")
    with open(CHUNKS_METADATA_PATH, "r", encoding="utf-8") as f:
        chunks_metadata = json.load(f)

    print(" Chargement de l'index FAISS...")
    index = faiss.read_index(FAISS_INDEX_PATH)

    print(" Chargement du modèle d'embedding...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    return movies, chunks_metadata, index, model


def search_chunks(query, index, model, k=20):
    q_emb = model.encode([query]).astype("float32")
    distances, indices = index.search(q_emb, k)
    return distances[0], indices[0]


def aggregate_results_by_movie(indices, distances, chunks_metadata, movies, max_movies=10):
    """
    Regroupe les chunks par film, en gardant les meilleurs.
    """
    movie_scores = {}
    movie_chunks = {}

    for idx, dist in zip(indices, distances):
        meta = chunks_metadata[int(idx)]
        movie_id = meta["movie_id"]

        if movie_id not in movie_scores or dist < movie_scores[movie_id]:
            movie_scores[movie_id] = dist

        movie_chunks.setdefault(movie_id, []).append(meta["chunk_text"])

    # Trier les films par score (distance FAISS)
    sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1])[:max_movies]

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


def build_context_from_results(results, max_chunks_per_movie=2):
    lines = []
    for r in results:
        chunks_preview = "\n".join(r["chunks"][:max_chunks_per_movie])
        line = (
            f"Titre: {r['title']}\n"
            f"Genres: {', '.join(r['genres'])}\n"
            f"Date de sortie: {r['release_date']}\n"
            f"Résumé: {r['overview']}\n"
            f"Extraits:\n{chunks_preview}\n"
        )
        lines.append(line)
    return "\n---\n".join(lines)


def call_groq(user_query, context):
    if GROQ_API_KEY is None:
        raise ValueError(" GROQ_API_KEY n'est pas défini dans .env")

    client = Groq(api_key=GROQ_API_KEY)
    system_prompt = load_system_context()

    prompt = f"""
Contexte :
{context}

Requête :
{user_query}
"""

    completion = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": prompt.strip()},
        ],
        temperature=0.7,
        max_tokens=800,
    )

    return completion.choices[0].message.content


def main():
    movies, chunks_metadata, index, model = load_resources()

    print(" Assistant RAG (avec chunking) prêt. Pose une question (Ctrl+C pour quitter).")
    while True:
        try:
            user_query = input("\nTa requête : ")
            if not user_query.strip():
                continue

            print("Recherche sémantique sur les chunks...")
            distances, indices = search_chunks(user_query, index, model, k=40)

            results = aggregate_results_by_movie(
                indices, distances, chunks_metadata, movies, max_movies=10
            )

            context = build_context_from_results(results, max_chunks_per_movie=2)

            print(" Génération de la réponse via Groq...")
            answer = call_groq(user_query, context)

            print("\n Recommandations :\n")
            print(answer)

        except KeyboardInterrupt:
            print("\n Fin de session.")
            break


if __name__ == "__main__":
    main()
