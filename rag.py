"""TF-IDF retrieval over the project's actual knowledge-base articles."""
import json
import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _load_kb():
    path = "data/kb_articles.csv"
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(
            f"Knowledge base not found: {path}. Run generate_data.py or provide the KB CSV."
        )
    frame = pd.read_csv(path)
    required = {"article_id", "title", "text"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame = frame.dropna(subset=["title", "text"]).copy()
    frame["content"] = frame["title"].astype(str) + ". " + frame["text"].astype(str)
    frame = frame[frame["content"].str.strip().ne("")]
    if frame.empty:
        raise ValueError("Knowledge base contains no usable article text.")
    return frame.reset_index(drop=True)


def get_kb_chunks():
    return _load_kb()["content"].tolist()


def get_chunks(query="", top_k=3):
    if top_k <= 0:
        return []
    frame = _load_kb()
    if not str(query).strip():
        return frame["content"].head(top_k).tolist()
    corpus = frame["content"].tolist()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [str(query)])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked = np.argsort(scores)[::-1][:top_k]
    return [corpus[index] for index in ranked if scores[index] > 0]


def answer_question(query):
    retrieved = get_chunks(query, top_k=2)
    if not retrieved:
        return ("I could not find a relevant answer in the available knowledge base. "
                "Please contact customer support for confirmation.")
    context = "\n".join(f"- {chunk}" for chunk in retrieved)
    return f"Relevant knowledge base information:\n{context}\n\nPlease verify account-specific details before taking action."


def run_rag_eval():
    os.makedirs("outputs", exist_ok=True)
    articles = _load_kb()
    questions_path = "data/kb_questions.csv"
    if not os.path.isfile(questions_path):
        raise FileNotFoundError(f"RAG evaluation questions not found: {questions_path}")
    questions = pd.read_csv(questions_path)
    required = {"question", "gold_article_id"}
    missing = required.difference(questions.columns)
    if missing:
        raise ValueError(f"{questions_path} is missing columns: {sorted(missing)}")

    corpus = articles["content"].tolist()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(corpus + questions["question"].fillna("").astype(str).tolist())
    scores = cosine_similarity(matrix[len(corpus):], matrix[:len(corpus)])
    article_ids = articles["article_id"].astype(str).tolist()
    rows = []
    for index, question in questions.iterrows():
        ranking = np.argsort(scores[index])[::-1]
        best = int(ranking[0]) if len(ranking) else None
        gold = str(question["gold_article_id"]).strip()
        retrieved_id = article_ids[best] if best is not None else None
        score = float(scores[index, best]) if best is not None else 0.0
        has_gold = gold and gold.lower() != "nan"
        rows.append({
            "question_id": question.get("question_id", index),
            "question": question["question"],
            "gold_article_id": gold if has_gold else None,
            "retrieved_article_id": retrieved_id,
            "top1_similarity": score,
            "correct_top1": bool(has_gold and retrieved_id == gold),
            "no_answer_expected": not bool(has_gold),
        })
    evaluation = pd.DataFrame(rows)
    evaluation.to_csv("outputs/rag_eval_questions.csv", index=False)
    answerable = evaluation[evaluation["gold_article_id"].notna()]
    metrics = {
        "retrieval_method": "tfidf_cosine_similarity",
        "total_questions": int(len(evaluation)),
        "answerable_questions": int(len(answerable)),
        "top1_accuracy_on_answerable": (
            float(answerable["correct_top1"].mean()) if len(answerable) else None
        ),
        "mean_top1_similarity": float(evaluation["top1_similarity"].mean()) if len(evaluation) else None,
        "no_answer_questions": int(evaluation["no_answer_expected"].sum()),
        "note": "Similarity is not a calibrated confidence score; no-answer detection requires separate threshold validation.",
    }
    with open("outputs/rag_choice.json", "w", encoding="utf-8") as handle:
        json.dump({"selected_model": "tfidf", "status": "active"}, handle, indent=2)
    with open("outputs/rag_eval.json", "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    print("RAG evaluation complete using the supplied KB question set.")


if __name__ == "__main__":
    run_rag_eval()
