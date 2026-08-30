# ParsiShop-RAG

Multilingual (Persian + English) Retrieval-Augmented Generation over real Digikala
product reviews. Ask a question about a product → the system finds the most relevant
reviews → an LLM answers, grounded in those reviews.

Persian is a hard retrieval target: ZWNJ spacing, Arabic-vs-Persian character variants,
and rich inflection all degrade naive search silently. This project takes that problem
seriously and documents the choices it makes about it.

> **Status:** v0 - the pipeline works end to end on a 5k-review sample. Scaling to the
> full ~100k corpus and publishing retrieval evaluations are the active next steps.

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

## Known limitations

Stated plainly, because a retrieval system you cannot measure is a retrieval system you
cannot trust:

- **No quality evaluation yet.** There is no labelled question set, so no hit-rate or MRR
  number exists. Building a hand-labelled Persian/English golden set is the next
  milestone, ahead of any further feature work.
- **Dense retrieval only.** No BM25 lexical channel and no reranking, so rare tokens and
  exact model names retrieve worse than they should.
- **Single generation provider.** No fallback if Groq is unavailable.
