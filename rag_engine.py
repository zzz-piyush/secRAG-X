import ollama
import numpy as np
import re
from knowledge_base import load_knowledge


def embed(text):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text
    )
    return np.array(response["embedding"])


def similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def build_index():
    knowledge = load_knowledge()
    index = []

    for item in knowledge:
        vec = embed(item["text"])
        index.append({
            "text": item["text"],
            "vector": vec
        })

    return index


def retrieve(query, index, top_k=2):
    try:
        q_vec = embed(query)
    except Exception:
        q_vec = None
    scored = []

    if q_vec is not None:
        for item in index:
            try:
                score = similarity(q_vec, item["vector"])
                scored.append((score, item["text"]))
            except Exception:
                continue

    scored.sort(reverse=True, key=lambda x: x[0])
    texts = [item["text"] for item in index]

    terms = []
    for pattern in (
        re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE),
        re.compile(r"\bCWE-\d+\b", re.IGNORECASE),
        re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE),
    ):
        terms.extend(match.group(0) for match in pattern.finditer(query or ""))

    for match in re.findall(r"[`\"']([^`\"']{2,})[`\"']", query or ""):
        terms.append(match)

    normalized = re.sub(r"\s+", " ", (query or "").strip())
    if normalized:
        terms.append(normalized)

    exact = []
    seen_terms = set()
    seen_texts = set()
    for term in terms:
        term_key = term.lower()
        if term_key in seen_terms:
            continue
        seen_terms.add(term_key)
        for text in texts:
            if term.lower() in text.lower() and text not in seen_texts:
                seen_texts.add(text)
                exact.append(text)

    results = exact[:top_k]
    seen = set(results)
    for _, text in scored:
        if text not in seen:
            seen.add(text)
            results.append(text)
            if len(results) >= top_k:
                break

    return results