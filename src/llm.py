#LLM run.py
import argparse
import json
import os
import re
import time

import pandas as pd
Model = "solar-mini4-260922" 
max_tokens = 4096
temperature = 0
REASONING_EFFORT = "none"
agentic_limit = 5

system_prompt =(
    "You are answering a multiple-choice question. "
    "Use the supplied context when it is relevant. "
    "If no supporting context is supplied, use your own knowledge. "
    "Give a brief explanation, then end with exactly one line in the form "
    "[ANSWER]: (X) where X is the letter of the single best option."
)

answer_pattern = re.compile(r"\[ANSWER\]:\s*\(([A-J])\)")
option_pattern = re.compile(r"^\s*\(([A-J])\)", re.MULTILINE)

#input
def load_questions(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "question_id" in df.columns:
        ids = df["question_id"].astype(str).tolist()
    else:
        ids = [f"row-{i+1:04d}" for i in range(len(df))]
    prompts = df["prompts"].astype(str).tolist()
    return ids, prompts

def option_letters(prompt):
    line_start = list(dict.fromkeys(option_pattern.findall(prompt)))
    found = set(re.findall(r"\(([A-J])\)", prompt))
    anywhere = []
    for ch in "ABCDEFGHIJ":
        if ch not in found:
            break
        anywhere.append(ch)
    letters = max([line_start, anywhere], key=len)
    return letters if len(letters) >= 2 else list("ABCDEFGHIJ")

def save_responses(path, ids, responses):
    out = pd.DataFrame({"question_id": ids, "responses": responses})
    out.to_csv(path, index=False, encoding = "utf-8")

#call llm
def make_client():
    from openai import OpenAI
    api_key = os.environ["UPSTAGE_API_KEY"]
    return OpenAI(api_key = api_key, base_url="https://api.upstage.ai/v1", max_retries=0)

def call_llm(client, messages, retries = 1):
    kwargs = dict(
        model = Model,
        messages = messages,
        temperature = temperature,
        max_tokens = max_tokens
    )
    if REASONING_EFFORT is not None:
        kwargs["reasoning_effort"] = REASONING_EFFORT

    last_err = None
    for attempt in range(retries):
        try: 
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
            time.sleep(2**attempt)
    raise last_err

def build_messages(prompt, context=""):
    user = f"Questions:\n{prompt}"
    if context:
        user += f"\n\nContext:\n{context}"
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]

#답추출 정규화
def extract_letter(text, valid):
    tagged = [m for m in answer_pattern.findall(text) if m in valid]
    if tagged:
        return tagged[-1], "tag"
    loose = [m for m in re.findall(r"\(([A-J])\)", text) if m in valid]
    if loose:
        return loose[-1], "loose"
    return None, "failed"


def format_response(letter):
    return f"[ANSWER]: ({letter})"

#system별 답변 함수
def get_context(client, prompt, mode, rerank_mode):
    from retriever import retrieve, format_context, route_question
    from reranker import rerank, CANDIDATE_K, FINAL_K
    route = route_question(prompt)
    if mode == "llm_only":
        return "", [], {"status": "not_applicable", "llm_calls": 0}
    if mode != "rag":
        raise ValueError(f"unknown mode: {mode}")
    if route == "ewha":
        chunks = retrieve(prompt, k=FINAL_K)
        return format_context(chunks), chunks, {"status": "ewha_unchanged", "llm_calls": 0}
    candidates = retrieve(prompt, k=CANDIDATE_K)
    if rerank_mode == "cosine":
        chunks = candidates[:FINAL_K]
        info = {"status": "cosine_control", "candidates": candidates, "llm_calls": 0}
    else:
        chunks, info = rerank(client, prompt, candidates, k=FINAL_K)
    return format_context(chunks), chunks, info


def answer_one(client, prompt, mode, rerank_mode="relevance"):
    valid = option_letters(prompt)
    context, chunks, rerank_info = get_context(client, prompt, mode, rerank_mode)
    raw = call_llm(client, build_messages(prompt, context))
    letter, how = extract_letter(raw, valid)
    if letter is None:
        letter, how = valid[0], "fallback"
    from retriever import route_question
    return letter, {
        "route": route_question(prompt),
        "valid_options": valid,
        "retrieved": chunks,
        "rerank_mode": rerank_mode,
        "rerank": rerank_info,
        "raw_response": raw,
        "parsed": letter,
        "parse_method": how,
        "llm_calls": 1 + rerank_info["llm_calls"],
    }


# main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=["llm_only", "rag"], default="llm_only")
    ap.add_argument("--rerank-mode", choices=["relevance", "cosine"], default="relevance")
    ap.add_argument("--log", default=None, help="문제별 로그(jsonl) 경로")
    ap.add_argument("--limit", type=int, default=None, help="Pilot run: first N questions")
    ap.add_argument("--dry-run", action="store_true", help="API 호출 없이 형식 확인")
    args = ap.parse_args()

    ids, prompts = load_questions(args.input)
    if args.limit is not None:
        if args.limit < 1:
            ap.error("--limit must be positive")
        ids, prompts = ids[:args.limit], prompts[:args.limit]
    log_path = args.log or f"log_{args.mode}.jsonl"
    client = None if args.dry_run else make_client()

    responses = []
    with open(log_path, "w", encoding="utf-8") as log:
        for i, (qid, prompt) in enumerate(zip(ids, prompts)):
            try:
                if args.dry_run:
                    letter, info = "A", {"parse_method": "dry_run"}
                else:
                    letter, info = answer_one(client, prompt, args.mode, args.rerank_mode)
            except Exception as e:  # noqa: BLE001
                log.write(json.dumps({"question_id": qid, "mode": args.mode, "error": repr(e)}, ensure_ascii=False) + "\n")
                raise RuntimeError(f"API or retrieval failure at {qid}; aborting to avoid invalid accuracy") from e
            responses.append(format_response(letter))
            log.write(json.dumps({"question_id": qid, "mode": args.mode, **info},
                                 ensure_ascii=False) + "\n")
            print(f"[{i + 1}/{len(ids)}] {qid} -> ({letter})  {info.get('parse_method')}")

    assert len(responses) == len(prompts)
    save_responses(args.output, ids, responses)
    print(f"saved {len(responses)} responses to {args.output}, log: {log_path}")


if __name__ == "__main__":
    main()
