# ParsiShop-RAG

Multilingual (Persian + English) Retrieval-Augmented Generation over real Digikala
product reviews. Ask a question about a product → the system finds the most relevant
reviews → an LLM answers, grounded in those reviews.

This is **Project 1** of a 12-week AI-engineering portfolio. Goal of v0: ship an
*ugly but live* system that actually works, then improve it.

## How it works
1. **Embed** (`embed.py`) — clean each Persian review with hazm, embed it with
   multilingual-e5, store it in a local Chroma vector database. Run once.
2. **Serve** (`app.py` → `rag.py`) — embed the user's question, retrieve the most
   relevant reviews, and ask an LLM to answer using only those reviews.

## Run it locally
```bash
# 1. install
python -m venv .venv
.venv\Scripts\activate          # Windows  (use: source .venv/bin/activate on Mac/Linux)
pip install -r requirements.txt

# 2. add your key  (copy .env.example to .env, then fill it in)
#    GROQ_API_KEY=...

# 3. build the embeddings, then launch
python embed.py                 # one-time; minutes for 5k, ~3.5h for 100k
python app.py                   # opens http://127.0.0.1:7860
```

## Getting the data
The reviews are **not** in this repo (large, third-party, regenerable). Download them:

1. Get the dataset from Kaggle:
   **https://www.kaggle.com/datasets/radeai/digikala-comments-and-products**
2. Unzip it so the two CSVs sit inside an `archive/` folder in the project root:
   ```
   parsishop-rag/archive/digikala-comments.csv   (reviews — has a "body" column)
   parsishop-rag/archive/digikala-products.csv    (products — has "title_fa")
   ```
   `embed.py` finds the files by their columns, so exact filenames don't matter.

## Two decisions locked for the whole project
1. **multilingual-e5 prefix convention:** queries are prefixed `query: `, stored
   reviews `passage: `. The model was trained this way; dropping the prefixes hurts
   retrieval silently.
2. **Persian normalizer = hazm** (handles yeh/kaf variants and ZWNJ spacing).

## Notes / status
- **Generation runs on Groq.** Gemini's free tier returns 0 quota for our account
  (region-blocked), so the provider is switched in `config.py` — one word to change.
- [x] Pipeline working locally on a 5k smoke-test sample
- [ ] Scaled to ~100k reviews (`embed.py` overnight)
- [ ] Live on a Hugging Face Space

## Temporary scaffolding (v0 only)
- Generation is single-provider for now (a multi-provider fallback router comes later).
- Retrieval is simple (hybrid BM25 + dense + reranking comes later).
- No quality evals yet.
