import json
import os
import re
import sys

import numpy as np

QUERY_MODEL = "solar-embedding-2-query"   
INDEX_DIRS = {
    "ewha": os.environ.get("EWHA_INDEX_DIR", "indexes/ewha_article"),
    "mmlu": os.environ.get("MMLU_INDEX_DIR", "indexes/mmlu"),
}
TOP_K = 5
_indexes = {}
_client = None


def route_question(prompt):
    return "ewha" if re.search(r"[가-힣ㄱ-ㅎㅏ-ㅣ]", prompt) else "mmlu"


def _load_index(route):
    if route not in _indexes:
        directory = INDEX_DIRS[route]
        with open(os.path.join(directory, "chunks.json"), encoding="utf-8-sig") as f:
            chunks = json.load(f)
        vectors = np.load(os.path.join(directory, "embeddings.npy"), allow_pickle=False)
        with open(os.path.join(directory, "meta.json"), encoding="utf-8-sig") as f:
            meta = json.load(f)
        if meta.get("passage_model") != "solar-embedding-2-passage":
            raise ValueError(f"{route}: passage embedding model mismatch or missing metadata")
        if not isinstance(chunks, list) or not chunks or vectors.ndim != 2 or len(chunks) != len(vectors):
            raise ValueError(f"{route}: invalid index or chunk/vector count mismatch")
        if not np.isfinite(vectors).all() or vectors.shape[1] != 1024:
            raise ValueError(f"{route}: invalid vectors or unexpected embedding dimension")
        if any(not isinstance(c, dict) or any(k not in c for k in ("id", "source", "page", "text"))
               or not isinstance(c["text"], str) or not c["text"].strip() for c in chunks):
            raise ValueError(f"{route}: chunks must contain id, source, page, text")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError(f"{route}: zero embedding")
        matrix = vectors / np.clip(norms, 1e-12, None)
        _indexes[route] = (chunks, matrix)
    return _indexes[route]


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        api_key = os.environ["UPSTAGE_API_KEY"]
        _client = OpenAI(api_key=api_key, base_url="https://api.upstage.ai/v1")
    return _client


def embed_query(text):
    resp = _get_client().embeddings.create(model=QUERY_MODEL, input=[text],
                                           encoding_format="float")
    vec = np.array(resp.data[0].embedding, dtype=np.float32)
    return vec / max(np.linalg.norm(vec), 1e-12)


def question_stem(prompt):
    lines = [l for l in prompt.splitlines() if not re.match(r"^\s*\([A-J]\)", l)]
    stem = "\n".join(lines).strip()
    stem = re.sub(r"^QUESTION\s*\d+\)\s*", "", stem)
    return stem or prompt


def retrieve(prompt, k=TOP_K):
    route = route_question(prompt)
    chunks, matrix = _load_index(route)
    query_vec = embed_query(question_stem(prompt))
    scores = matrix @ query_vec
    top = np.argsort(-scores)[:k]
    return [
        {"id": chunks[i]["id"], "source": chunks[i]["source"], "page": chunks[i]["page"], "route": route,
         "url": chunks[i].get("url"), "field": chunks[i].get("field"),
         "title": chunks[i].get("title"), "score": round(float(scores[i]), 4), "text": chunks[i]["text"]}
        for i in top
    ]


def format_context(chunks):
    return "\n\n".join(
        f"[{n}] ({c['source']}, {'page' if c.get('route') == 'ewha' else 'page_id'} {c['page']})\n{c['text']}"
        for n, c in enumerate(chunks, start=1)
    )


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "휴학 신청 기한은 언제까지인가?"
    print("route:", route_question(q))
    for c in retrieve(q):
        print(f"{c['score']:.3f}  p.{c['page']}  {c['text'][:120]!r}")
