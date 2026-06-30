"""
app.py — a simple chat UI over the Digikala reviews.

Run:   python app.py
Then open the local URL it prints (usually http://127.0.0.1:7860).

No conversation memory yet (each question is answered fresh) — that's fine for v0.
This same file is what deploys to Hugging Face Spaces later.
"""
import os

# Our always-on VPN proxies ALL traffic — including localhost, which breaks
# Gradio's startup self-check. Tell the proxy to skip localhost. (Gemini and any
# other external calls still go through the VPN as normal.)
os.environ["NO_PROXY"] = "localhost,127.0.0.1," + os.environ.get("NO_PROXY", "")
os.environ["no_proxy"] = "localhost,127.0.0.1," + os.environ.get("no_proxy", "")

import gradio as gr

from rag import answer


def respond(message, history):
    # history is ignored on purpose — v0 has no memory, each question is independent.
    try:
        return answer(message)
    except Exception as e:
        return f"⚠️ {type(e).__name__}: {e}"


demo = gr.ChatInterface(
    fn=respond,
    title="🛍️ ParsiShop-RAG",
    description=(
        "Ask a question (Persian or English) about products — answers are grounded "
        "in real Digikala customer reviews."
    ),
    examples=[
        "کیفیت ساخت این محصولات چطوره؟",
        "Is the packaging usually good?",
        "مردم بیشتر از چه چیزی شکایت دارن؟",
    ],
)

if __name__ == "__main__":
    demo.launch()
