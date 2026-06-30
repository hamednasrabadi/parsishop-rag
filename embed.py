"""
embed.py — ONE-TIME job: turn Digikala reviews into searchable embeddings.

What it does, step by step:
  1. Find the comments file (has a 'body' column) and products file ('title_fa') in archive/.
  2. Join each review to its product name (via product_id).
  3. Clean the Persian text (hazm if installed, simple fallback otherwise).
  4. Build each "document" = product name + comment title + review body.
  5. Sample up to MAX_REVIEWS reviews (set in config.py).
  6. Embed them with multilingual-e5 (note the required 'passage:' prefix) and store in Chroma.

Run it once:   python embed.py
More reviews = longer. Smoke-test with MAX_REVIEWS=5000 first, then scale to 100_000.
Re-running is blocked if Chroma already has data — delete the chroma_db folder to redo it.
"""
import glob
import sys

import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

import config

# --- Persian normalizer: use hazm if available, else a tiny fallback --------
try:
    from hazm import Normalizer
    _hazm = Normalizer()
    def normalize(text) -> str:
        return _hazm.normalize(str(text))
    print("Using hazm for Persian normalization.")
except Exception:
    _MAP = {"ي": "ی", "ك": "ک", "ۀ": "ه", "ة": "ه"}   # Arabic -> Persian letters
    def normalize(text) -> str:
        text = str(text)
        for arabic, persian in _MAP.items():
            text = text.replace(arabic, persian)
        return text.replace("‌", " ").strip()       # ZWNJ -> space
    print("hazm not installed — using a simple fallback normalizer (fine for v0).")


def find_csv_with_column(column: str) -> str:
    """Return the path of the CSV in archive/ that has the given column."""
    for path in glob.glob(str(config.ARCHIVE_DIR / "*.csv")):
        cols = pd.read_csv(path, nrows=1, low_memory=False).columns
        if column in cols:
            return path
    sys.exit(
        f"ERROR: no CSV in {config.ARCHIVE_DIR} has a '{column}' column.\n"
        f"Make sure the 'archive' folder (with BOTH csv files) is inside parsishop-rag/."
    )


def main():
    # 0) Don't overwrite an existing embed by accident.
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    collection = client.get_or_create_collection("reviews", metadata={"hnsw:space": "cosine"})
    if collection.count() > 0:
        sys.exit(
            f"Chroma already holds {collection.count()} reviews.\n"
            f"To re-embed (e.g. after changing MAX_REVIEWS), delete the 'chroma_db' "
            f"folder and run again."
        )

    # 1) Locate the two files by their columns (filenames don't matter).
    comments_path = find_csv_with_column("body")
    products_path = find_csv_with_column("title_fa")
    print("comments file:", comments_path)
    print("products file:", products_path)

    # 2) Load and join product names onto each review.
    comments = pd.read_csv(comments_path, low_memory=False)
    products = pd.read_csv(products_path, low_memory=False)[["id", "title_fa"]]
    products = products.rename(columns={"id": "product_id", "title_fa": "product_name"})
    df = comments.merge(products, on="product_id", how="left")

    # 3) Drop empty/duplicate reviews.
    df = df.dropna(subset=["body"])
    df = df[df["body"].astype(str).str.strip() != ""]
    df = df.drop_duplicates(subset="id")

    # 4) Sample.
    if len(df) > config.MAX_REVIEWS:
        df = df.sample(config.MAX_REVIEWS, random_state=42)
    df = df.reset_index(drop=True)
    print(f"Embedding {len(df)} reviews...")

    # 5) Build the text we actually embed: product name + comment title + body.
    def build_doc(row):
        parts = []
        if pd.notna(row.get("product_name")):
            parts.append("محصول: " + normalize(row["product_name"]))
        if pd.notna(row.get("title")):
            parts.append(normalize(row["title"]))
        parts.append(normalize(row["body"]))
        return "\n".join(parts)

    docs = df.apply(build_doc, axis=1).tolist()

    # 6) Embed. multilingual-e5 REQUIRES the 'passage:' prefix on stored text.
    #    First run downloads the model (~1GB) — keep your VPN on.
    model = SentenceTransformer(config.EMBED_MODEL)
    embeddings = model.encode(
        [config.PASSAGE_PREFIX + d for d in docs],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    # 7) Store in Chroma, in batches (Chroma limits how many you add at once).
    ids = [str(x) for x in df["id"].tolist()]
    metadatas = [
        {
            "product_name": str(row["product_name"]) if pd.notna(row.get("product_name")) else "",
            "rate": float(row["rate"]) if pd.notna(row.get("rate")) else 0.0,
            "recommendation": str(row.get("recommendation_status") or ""),
        }
        for _, row in df.iterrows()
    ]

    BATCH = 2000
    for i in range(0, len(ids), BATCH):
        collection.add(
            ids=ids[i:i + BATCH],
            embeddings=embeddings[i:i + BATCH].tolist(),
            documents=docs[i:i + BATCH],
            metadatas=metadatas[i:i + BATCH],
        )
        print(f"  stored {min(i + BATCH, len(ids))}/{len(ids)}")

    print(f"Done. Chroma now holds {collection.count()} reviews at {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
