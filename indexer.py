import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import (
    PROCESSED_CSV_PATH,
    DB_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    BATCH_SIZE,
)


def build_vector_db():
    if not PROCESSED_CSV_PATH.exists():
        raise FileNotFoundError(
            f"{PROCESSED_CSV_PATH} does not exist. Run `python preprocess.py` first."
        )

    print(f"Loading processed recipes from: {PROCESSED_CSV_PATH}")
    df = pd.read_csv(PROCESSED_CSV_PATH).fillna("")
    if df.empty:
        raise ValueError("The processed CSV is empty. Check preprocessing.")

    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Rebuild cleanly so an old index cannot contain stale or duplicate data.
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"Loading multilingual embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    total = len(df)
    print(f"Creating embeddings for {total:,} recipes...")

    for start in tqdm(range(0, total, BATCH_SIZE), desc="Indexing"):
        batch = df.iloc[start : start + BATCH_SIZE]

        documents = batch["text_to_embed"].astype(str).tolist()
        embeddings = model.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).tolist()

        metadatas = []
        ids = []
        for _, row in batch.iterrows():
            calories_value = row.get("calories", "")
            metadata = {
                "name": str(row.get("name", "Unknown")),
                "minutes": int(float(row.get("minutes", 0) or 0)),
                "calories": (
                    float(calories_value)
                    if str(calories_value).strip() not in ("", "nan", "None")
                    else -1.0
                ),
                "ingredients": str(row.get("clean_ingredients", "")),
                "steps": str(row.get("clean_steps", "")),
            }
            metadatas.append(metadata)
            ids.append(f"recipe_{row['id']}")

        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    print(f"SUCCESS: indexed {collection.count():,} recipes.")
    print(f"ChromaDB location: {DB_PATH}")


if __name__ == "__main__":
    build_vector_db()
