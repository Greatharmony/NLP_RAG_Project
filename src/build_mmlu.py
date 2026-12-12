import argparse
import json
import os
import re
import time

import numpy as np

PASSAGE_MODEL = "solar-embedding-2-passage"
CHUNK_SIZE = 500      
CHUNK_OVERLAP = 150
BATCH_SIZE = 32    

def clean_text(text):
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

#Chunking
def split_units(text):
    units = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        while len(line) > CHUNK_SIZE:
            units.append(line[:CHUNK_SIZE])
            line = line[CHUNK_SIZE - CHUNK_OVERLAP:]
        units.append(line)
    return units


def chunk_page(text):
    units = split_units(text)
    chunks, current = [], []
    for unit in units:
        if current and len("\n".join(current + [unit])) > CHUNK_SIZE:
            chunks.append("\n".join(current))
            carry, size = [], 0
            for u in reversed(current):
                if size + len(u) > CHUNK_OVERLAP:
                    break
                carry.insert(0, u)
                size += len(u)
            if len("\n".join(carry + [unit])) > CHUNK_SIZE:
                carry = []  
            current = carry
        current.append(unit)
    if current:
        chunks.append("\n".join(current))
    return chunks


def build_chunks(jsonl_path):
    chunks = []
    num_docs = 0
    with open(jsonl_path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            doc = json.loads(line)
            raw_text = doc["full_text"]
            if not isinstance(raw_text, str):
                raise ValueError(f"Invalid full_text at line {line_no}")
            text = clean_text(raw_text)
            num_docs += 1
            if not text:
                continue
            for j, chunk_text in enumerate(chunk_page(text)):
                chunks.append({
                    "id": f"wiki-{doc['field']}-{doc['page_id']}-r{line_no}-c{j}",
                    "source": doc.get("source_label") or f"Wikipedia: {doc['title']}",
                    "source_type": doc.get("source_type", "wikipedia"),
                    "page": doc["page_id"],
                    "page_id": doc["page_id"],
                    "title": doc["title"],
                    "url": doc["url"],
                    "field": doc["field"],
                    "keyword": doc["keyword"],
                    "revision_id": doc.get("revision_id"),
                    "retrieved_at": doc.get("retrieved_at"),
                    "search_rank": doc.get("search_rank"),
                    "scope_chars": doc.get("scope_chars"),
                    "text": chunk_text,
                })
    if not chunks:
        raise ValueError("No chunks produced")
    return chunks, num_docs


#embedding
def make_client():
    from openai import OpenAI
    api_key = os.environ["UPSTAGE_API_KEY"]
    return OpenAI(api_key=api_key, base_url="https://api.upstage.ai/v1")


def embed_texts(client, texts, model, retries=3):
    vectors = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]
        for attempt in range(retries):
            try:
                resp = client.embeddings.create(model=model, input=batch,
                                                encoding_format="float")
                break
            except Exception:  # noqa: BLE001
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** attempt)
        vectors.extend(item.embedding for item in sorted(resp.data, key=lambda d: d.index))
        print(f"  embedded {min(start + BATCH_SIZE, len(texts))}/{len(texts)}")
    return np.array(vectors, dtype=np.float32)

# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk-size", type=int, default=500)
    ap.add_argument("--overlap", type=int, default=150)
    ap.add_argument("--chunks-only", action="store_true")
    ap.add_argument("--reuse-index", default=None,
                    help="existing index folder (chunks.json + embeddings.npy): reuse vectors of identical chunk texts")
    args = ap.parse_args()
    global CHUNK_SIZE, CHUNK_OVERLAP
    CHUNK_SIZE, CHUNK_OVERLAP = args.chunk_size, args.overlap
    if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
        ap.error("Require 0 <= overlap < chunk-size")
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "embeddings.npy")):
        ap.error("Index already has embeddings. Use a new --out folder to avoid stale/mixed files.")
    source_name = os.path.basename(args.jsonl)
    chunks, num_docs = build_chunks(args.jsonl)
    lengths = [len(c["text"]) for c in chunks]
    print(f"documents: {num_docs}, chunks: {len(chunks)}, "
          f"avg len: {sum(lengths) / max(len(lengths), 1):.0f} chars")

    with open(os.path.join(args.out, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=1)

    if args.chunks_only:
        print("chunks.json만 저장했습니다.")
        return

    texts = [c["text"] for c in chunks]
    old = {}
    if args.reuse_index:
        with open(os.path.join(args.reuse_index, "chunks.json"), encoding="utf-8") as f:
            old_chunks = json.load(f)
        old_vecs = np.load(os.path.join(args.reuse_index, "embeddings.npy"))
        if len(old_chunks) != len(old_vecs):
            raise RuntimeError("reuse-index: chunks.json and embeddings.npy sizes differ")
        old = {c["text"]: old_vecs[i] for i, c in enumerate(old_chunks)}
    todo = sorted({t for t in texts if t not in old})
    print(f"reused vectors: {len(texts) - sum(t not in old for t in texts)} / {len(texts)} chunks, "
          f"new texts to embed: {len(todo)}")
    new = {}
    if todo:
        client = make_client()
        new = dict(zip(todo, embed_texts(client, todo, PASSAGE_MODEL)))
    vectors = np.array([old[t] if t in old else new[t] for t in texts], dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or not np.isfinite(vectors).all():
        raise RuntimeError("Invalid embedding matrix")
    np.save(os.path.join(args.out, "embeddings.npy"), vectors)

    meta = {
        "source": source_name,
        "passage_model": PASSAGE_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "num_chunks": len(chunks),
        "num_documents": num_docs,
        "scope_chars": 5000 if all(c.get("scope_chars") == 5000 for c in chunks) else None,
        "input_file": args.jsonl,
        "reused_from": args.reuse_index,
        "by_source_type": {k: sum(c.get("source_type") == k for c in chunks)
                           for k in sorted({c.get("source_type", "wikipedia") for c in chunks})},
        "dim": int(vectors.shape[1]),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"saved index to {args.out}/ ({vectors.shape[0]} x {vectors.shape[1]})")


if __name__ == "__main__":
    main()
