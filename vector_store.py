import faiss
import numpy as np
import ollama
import pickle
import os
import re

DB_PATH = "vector.index"
META_PATH = "metadata.pkl"


def embed(text):
    response = ollama.embeddings(
        model="nomic-embed-text",
        prompt=text,
    )
    return np.array(response["embedding"]).astype("float32")


def build_vector_db(texts):
    vectors = [embed(t) for t in texts]
    dim = len(vectors[0])

    index = faiss.IndexFlatL2(dim)
    index.add(np.array(vectors))

    faiss.write_index(index, DB_PATH)

    with open(META_PATH, "wb") as f:
        pickle.dump(texts, f)

    print("Vector DB built")


def load_vector_db():
    if not os.path.exists(DB_PATH):
        return None, None

    index = faiss.read_index(DB_PATH)

    with open(META_PATH, "rb") as f:
        texts = pickle.load(f)

    return index, texts


IDENTIFIER_PATTERNS = (
    re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE),
    re.compile(r"\bCWE-\d+\b", re.IGNORECASE),
    re.compile(r"\bT\d{4}(?:\.\d{3})?\b", re.IGNORECASE),
)


def extract_exact_terms(query):
    terms = []
    query = query or ""

    for pattern in IDENTIFIER_PATTERNS:
        terms.extend(match.group(0) for match in pattern.finditer(query))

    for match in re.findall(r"[`\"']([^`\"']{2,})[`\"']", query):
        terms.append(match)

    normalized = re.sub(r"\s+", " ", query.strip())
    if normalized:
        terms.append(normalized)

    unique = []
    seen = set()
    for term in terms:
        key = term.lower()
        if key not in seen:
            seen.add(key)
            unique.append(term)
    return unique


def exact_match_results(query, texts):
    if not texts:
        return []

    terms = extract_exact_terms(query)
    matches = []
    seen_texts = set()

    for term in terms:
        term_lower = term.lower()
        for text in texts:
            if not isinstance(text, str):
                continue
            if term_lower in text.lower() and text not in seen_texts:
                seen_texts.add(text)
                matches.append(text)

    return matches


def retrieve(query, index, texts, k=2):
    if not texts:
        return []

    k = max(0, int(k))
    if k == 0:
        return []

    exact = exact_match_results(query, texts)
    limit = min(k, len(exact))
    results = exact[:limit]
    seen = set(results)

    if len(results) >= k:
        return results

    if index is None:
        return (results + [text for text in texts if text not in seen])[:k]

    try:
        q_vec = embed(query).reshape(1, -1)
        candidate_count = min(len(texts), max(k, k + len(exact)))
        distances, indices = index.search(q_vec, candidate_count)
    except Exception:
        return results

    for position in indices[0]:
        if position < 0 or position >= len(texts):
            continue
        text = texts[position]
        if text not in seen:
            seen.add(text)
            results.append(text)
            if len(results) >= k:
                break

    return results
