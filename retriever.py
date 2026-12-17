from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer

from config import DB_PATH, COLLECTION_NAME, EMBEDDING_MODEL


@lru_cache(maxsize=1)
def _get_embedding_model():
    """Load the embedding model once per Python process."""
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _get_collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    try:
        return client.get_collection(name=COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            "Recipe vector database was not found. Run `python indexer.py` first."
        ) from exc


def get_recipe_recommendations(user_ingredients: str, top_k: int = 3):
    """
    Convert the user's query with the SAME model used by indexer.py,
    then retrieve the nearest recipes from ChromaDB.
    """
    query = str(user_ingredients).strip()
    if not query:
        return []

    collection = _get_collection()
    model = _get_embedding_model()

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(max(int(top_k), 1), max(collection.count(), 1)),
        include=["metadatas", "distances", "documents"],
    )

    metadatas = results.get("metadatas") or [[]]
    distances = results.get("distances") or [[]]
    recipes = []

    if not metadatas or not metadatas[0]:
        return []

    for metadata, distance in zip(metadatas[0], distances[0] if distances else []):
        recipe = dict(metadata)
        recipe["distance"] = float(distance)
        recipe["calories"] = (
            None if float(recipe.get("calories", -1)) < 0
            else float(recipe["calories"])
        )
        recipes.append(recipe)

    return recipes


if __name__ == "__main__":
    matches = get_recipe_recommendations("chicken, broccoli, soy sauce", top_k=3)
    for number, recipe in enumerate(matches, start=1):
        print(f"\n{number}. {recipe['name']}")
        print(f"Time: {recipe['minutes']} minutes")
        print(f"Ingredients: {recipe['ingredients']}")
