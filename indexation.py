
import os
import ast
import json
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

from config import (
    DATA_DIR, CSV_PATH, METADATA_PATH, FAISS_INDEX_PATH,
    CHUNKS_METADATA_PATH, EMBEDDING_MODEL_NAME,
   
)


def parse_list_column(x):
    try:
        data = ast.literal_eval(x)
        return [d["name"] for d in data]
    except Exception:
        return []


def build_movie_doc(row):
    title = row.get("title", "")
    overview = row.get("overview", "") or ""
    genres = ", ".join(row.get("genres_list", []))
    keywords = ", ".join(row.get("keywords_list", []))
    release_date = row.get("release_date", "")

    text = f"""
Titre : {title}
Genres : {genres}
Mots-clés : {keywords}
Date de sortie : {release_date}
Résumé : {overview}
"""
    return text.strip()


def chunk_text(text, max_length=400, overlap=100):
    """
    Découpe un texte en chunks avec overlap.
    max_length = taille max d'un chunk (en caractères)
    overlap = chevauchement entre chunks (en caractères)
    """
    text = text.strip()
    if len(text) <= max_length:
        return [text]

    chunks = []
    start = 0
    end = max_length

    while start < len(text):
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        end = start + max_length

    return chunks


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print(" Chargement du CSV...")
    movies = pd.read_csv(CSV_PATH)

    print(" Parsing des colonnes listes...")
    movies["genres_list"] = movies["genres"].apply(parse_list_column)
    movies["keywords_list"] = movies["keywords"].apply(parse_list_column)

    print(" Construction des documents textuels...")
    movies["doc_text"] = movies.apply(build_movie_doc, axis=1)

    print(" Chunking des documents...")
    docs = []
    chunks_metadata = []

    for idx, row in movies.iterrows():
        movie_id = int(idx)
        doc = row["doc_text"]
        chunks = chunk_text(doc, max_length=400, overlap=100)

        for chunk_id, chunk in enumerate(chunks):
            docs.append(chunk)
            chunks_metadata.append({
                "movie_id": movie_id,
                "chunk_id": chunk_id,
                "title": row["title"],
                "chunk_text": chunk
            })

    print(f" Nombre total de chunks : {len(docs)}")

    print(" Chargement du modèle d'embedding...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print(" Génération des embeddings...")
    embeddings = model.encode(docs, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    d = embeddings.shape[1]
    print(f" Création de l'index FAISS (dimension = {d})...")
    index = faiss.IndexFlatL2(d)
    index.add(embeddings)

    print(f" Sauvegarde de l'index FAISS dans {FAISS_INDEX_PATH}...")
    faiss.write_index(index, FAISS_INDEX_PATH)

    print(f" Sauvegarde des métadonnées films dans {METADATA_PATH}...")
    movies.to_parquet(METADATA_PATH, index=False)

    print(f" Sauvegarde des métadonnées chunks dans {CHUNKS_METADATA_PATH}...")
    with open(CHUNKS_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks_metadata, f, ensure_ascii=False, indent=2)

    print(" Indexation + chunking terminés.")


if __name__ == "__main__":
    main()
