"""
rag.py — the actual Retrieval-Augmented Generation.

answer(question):
  1. Embed the question with multilingual-e5 (note the 'query:' prefix).
  2. Find the most relevant reviews in Chroma.
  3. Hand those reviews to Gemini and ask it to answer, grounded ONLY in them.
"""
import os

from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import chromadb

import config

load_dotenv()

# --- load the slow things once, when this file is first imported ------------
_model = SentenceTransformer(config.EMBED_MODEL)
_collection = chromadb.PersistentClient(path=str(config.CHROMA_DIR)).get_collection("reviews")

_gen = config.GEN_PROVIDERS[config.GEN_PROVIDER]
_api_key = os.getenv(_gen["env"])
if not _api_key:
    raise RuntimeError(f"No {_gen['env']} found. Add it to your .env file.")
_llm = OpenAI(api_key=_api_key, base_url=_gen["base_url"])

TOP_K = 5   # how many reviews to retrieve per question

SYSTEM_PROMPT = (
    "You are a helpful shopping assistant for an Iranian e-commerce site. "
    "Answer the user's question using ONLY the customer reviews provided below. "
    "If the reviews don't contain enough information, say so honestly. "
    "Reply in the SAME language as the question (Persian or English). Be concise."
)


def retrieve(question: str):
    """Return the TOP_K most relevant reviews (and their metadata) for a question."""
    q_emb = _model.encode([config.QUERY_PREFIX + question], normalize_embeddings=True)
    res = _collection.query(query_embeddings=q_emb.tolist(), n_results=TOP_K)
    return res["documents"][0], res["metadatas"][0]


def answer(question: str) -> str:
    docs, metas = retrieve(question)
    if not docs:
        return "I couldn't find any relevant reviews."

    context = "\n\n---\n\n".join(
        f"[review {i + 1}] (rating: {m.get('rate')}, {m.get('recommendation')})\n{d}"
        for i, (d, m) in enumerate(zip(docs, metas))
    )
    user_prompt = (
        f"Customer reviews:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer using only the reviews above."
    )

    resp = _llm.chat.completions.create(
        model=_gen["model"],
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
    )
    return resp.choices[0].message.content


if __name__ == "__main__":
    # Quick manual test from the terminal:  python rag.py
    print(answer("کیفیت این محصولات چطوره؟"))
