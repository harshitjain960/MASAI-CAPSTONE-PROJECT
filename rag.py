import json
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DEFAULT_KB = [
    "Airtel Care: Early closure fee on a two year contract is ₹1,500.",
    "Airtel Care: High billing charges can be resolved by checking data usage and plan overage details.",
    "Airtel Care: Network speed and latency issues can be fixed by resetting network settings or reporting local tower outages.",
    "Airtel Care: Subscriber cancellation requests require verifying active contract tenure and pending billing dues.",
]


def get_kb_chunks():
    for path in ("data/raw/tickets.csv", "data/clean/tickets.csv"):
        if os.path.isfile(path) and os.path.getsize(path) > 0:
            frame = pd.read_csv(path)
            if "text" in frame.columns:
                chunks = frame["text"].dropna().astype(str).str.strip()
                chunks = [value for value in chunks if value]
                if chunks:
                    return chunks
    return DEFAULT_KB.copy()


def get_chunks(query="", top_k=3):
    chunks = get_kb_chunks()
    if not query or not str(query).strip():
        return chunks[:max(0, top_k)]
    if top_k <= 0 or not chunks:
        return []

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(chunks + [str(query)])
    similarities = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked = np.argsort(similarities)[::-1][:top_k]
    return [chunks[index] for index in ranked if similarities[index] > 0]


def answer_question(query):
    retrieved = get_chunks(query, top_k=2)
    if not retrieved:
        return "I could not find relevant information in the available knowledge base. Please check the subscriber account dashboard or contact support."
    context = "\n".join(f"- {chunk}" for chunk in retrieved)
    return f"Relevant knowledge base information:\n{context}\n\nPlease verify account-specific details before taking action."


def run_rag_eval():
    os.makedirs("outputs", exist_ok=True)
    kb_texts = get_kb_chunks()
    queries = [
        "What is the early closure fee on a two year contract?",
        "How do I fix my high billing charge?",
        "Network connection is very slow and lagging",
        "Requesting cancellation of my postpaid plan",
    ]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(kb_texts + queries)
    similarities = cosine_similarity(matrix[len(kb_texts):], matrix[:len(kb_texts)])
    top_scores = similarities.max(axis=1) if len(kb_texts) else np.zeros(len(queries))
    threshold = 0.3
    metrics = {
        "retrieval_method": "tfidf_cosine_similarity",
        "total_queries": len(queries),
        "mean_top1_similarity": round(float(np.mean(top_scores)), 4),
        "fallback_rate": round(float(np.mean(top_scores < threshold)), 4),
        "fallback_threshold": threshold,
    }
    with open("outputs/rag_choice.json", "w", encoding="utf-8") as file:
        json.dump({"selected_model": "tfidf", "status": "active"}, file, indent=2)
    with open("outputs/rag_eval.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print("RAG evaluation complete.")


if __name__ == "__main__":
    run_rag_eval()
