import argparse
import json
import os
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["EWHA_INDEX_DIR"] = str(ROOT / "indexes" / "ewha_table")
os.environ["MMLU_INDEX_DIR"] = str(ROOT / "indexes" / "mmlu")
os.environ["EWHA_READING_PROMPT"] = "regulation_v1"
os.environ["EWHA_CROSS_REF"] = "1"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

import llm  
from llm import load_questions, make_client, format_response, save_responses, option_letters, extract_letter 
from retriever import route_question, _load_index, embed_query, format_context, INDEX_DIRS  
from retrieval import build_all_options_query, select_near_duplicate, split_options, POOL_K 
from pipeline import get_final_context  
from reading import build_reading_messages, select_prompt 
from cross_reference import expand_cross_references, main_article_map 
import exp_methods as xm  

MODEL = "solar-mini4-260922"
MAX_TOKENS = 4096
REASONING_EFFORT = "none"
BUDGET = 5           
SHUFFLES = 3          # answers per MMLU question: original, reversed, fixed shuffled order
MARGIN = 0.25         # option-evidence threshold
CONTEXT_K = 5
COOLDOWN = 20         # seconds all workers pause after a rate-limit error
llm.max_tokens = MAX_TOKENS

#LLM requests with a per-question budget
_cool = {"until": 0.0}
_cool_lock = threading.Lock()


def _wait_cooldown():
    while True:
        with _cool_lock:
            wait = _cool["until"] - time.time()
        if wait <= 0:
            return
        time.sleep(min(wait, 5))


class Budget:
    def __init__(self):
        self.used, self.calls = 0, []

    def left(self):
        return BUDGET - self.used


def chat(client, budget, kind, messages):
    """One LLM request; transient API errors are retried while the budget allows (every request counts).
    Returns (text, finish_reason) or (None, reason)."""
    import openai
    retryable = (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError)
    for attempt in range(BUDGET):
        if budget.left() <= 0:
            return None, "budget"
        _wait_cooldown()
        budget.used += 1
        try:
            r = client.chat.completions.create(model=MODEL, messages=messages, temperature=0,
                                               max_tokens=MAX_TOKENS, reasoning_effort=REASONING_EFFORT)
        except retryable as e:
            budget.calls.append({"kind": kind, "error": type(e).__name__})
            if isinstance(e, openai.RateLimitError):
                with _cool_lock:
                    _cool["until"] = max(_cool["until"], time.time() + COOLDOWN)
            time.sleep(3 * (attempt + 1))
            continue
        ch = r.choices[0]
        usage = getattr(r, "usage", None)
        budget.calls.append({"kind": kind, "finish": ch.finish_reason,
                             "completion_tokens": getattr(usage, "completion_tokens", None)})
        return ch.message.content or "", ch.finish_reason
    return None, "api_failed"


#school route
def answer_school(client, prompt):
    b = Budget()
    context, chunks, info = get_final_context(client, prompt)       
    chunks, xref = expand_cross_references(chunks)
    context = format_context(chunks)
    messages, rinfo = build_reading_messages(prompt, context, "ewha")
    raw, fin = chat(client, b, "answer", messages)
    valid = option_letters(prompt)
    letter, how = extract_letter(raw, valid) if raw is not None else (None, fin)
    fallback = letter is None
    if fallback:
        letter = valid[0]
    return letter, {"route": "ewha", "llm_calls": b.used, "call_log": b.calls, "reading_prompt": rinfo["reading_prompt"],
                    "context_ids": [c["id"] for c in chunks], "cross_reference": xref, "parse": how,
                    "fallback": fallback}


#MMLU route
def dense_pool(query, k=POOL_K):
    v = embed_query(query)
    chunks, matrix = _load_index("mmlu")
    scores = matrix @ v
    return [dict(id=chunks[i]["id"], source=chunks[i]["source"], page=chunks[i]["page"], route="mmlu",
                 url=chunks[i].get("url"), field=chunks[i].get("field"), title=chunks[i].get("title"),
                 score=round(float(scores[i]), 4), text=chunks[i]["text"])
            for i in np.argsort(-scores)[:k]]


def answer_mmlu(client, qid, prompt):
    b = Budget()
    valid = option_letters(prompt)
    sel = select_near_duplicate(dense_pool(build_all_options_query(prompt)), k=CONTEXT_K)
    margin = xm.margin_gate(prompt, sel)
    ctx = sel if margin >= MARGIN else []
    context = format_context(ctx) if ctx else ""
    n = SHUFFLES if xm.can_shuffle(prompt) else 1
    _, options = split_options(prompt)
    answers = []
    for k in range(n):
        if b.left() <= 0:
            break
        if k == 0:
            p, back = prompt, {l: l for l in valid}
        else:
            p, back = xm.shuffled_prompt(prompt, xm.permutation(qid, k, len(options)))
        messages, rinfo = build_reading_messages(p, "", "mmlu")
        messages[1]["content"] = f"Questions:\n{p}" + (f"\n\nContext:\n{context}" if context else "")
        raw, fin = chat(client, b, f"answer{k}", messages)
        if raw is None:           # budget used up by retries: vote with the answers already collected
            break
        shown, how = extract_letter(raw, list(back))
        answers.append({"k": k, "shown": shown, "letter": back.get(shown) if shown else None, "how": how,
                        "finish": fin, "reading_prompt": rinfo["reading_prompt"]})
    final, votes = xm.vote([a["letter"] for a in answers])
    fallback = final is None
    if fallback:
        final = valid[0]
    return final, {"route": "mmlu", "llm_calls": b.used, "call_log": b.calls, "margin": margin,
                   "context_ids": [c["id"] for c in ctx], "shuffles_planned": n, "answers": answers, "votes": votes,
                   "parse": "vote" if n > 1 else (answers[0]["how"] if answers else "none"), "fallback": fallback}


def answer_one(client, qid, prompt):
    if route_question(prompt) == "ewha":
        return answer_school(client, prompt)
    return answer_mmlu(client, qid, prompt)


#main
def check(ids, prompts):
    routes = Counter(route_question(p) for p in prompts)
    for p in prompts:
        if route_question(p) == "mmlu":
            build_all_options_query(p)     
    for route in routes:
        chunks, _ = _load_index(route)
        print(f"index ({route}): {Path(INDEX_DIRS[route]).resolve()}  chunks {len(chunks)}")
        if route == "ewha":
            fixed = [c for c in chunks if c["id"] == "ewha-b0143-c001"]
            if len(fixed) != 1 or "A+ | 4" not in fixed[0]["text"]:
                raise SystemExit("indexes/ewha_table is not the table-repaired school index")
            print("  table repair confirmed; cross-reference articles:", len(main_article_map(chunks)[0]))
    mm = [p for p in prompts if route_question(p) == "mmlu"]
    shuf = sum(xm.can_shuffle(p) for p in mm)
    print(f"questions {len(prompts)}: school {routes['ewha']}, MMLU {routes['mmlu']} (shuffled {shuf})")
    print("MMLU reading prompts:", dict(Counter(select_prompt(p, "mmlu")[0] for p in mm)))
    print(f"expected LLM calls: {routes['ewha'] + shuf * SHUFFLES + (len(mm) - shuf)} "
          f"(max {BUDGET} per question including retries)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=False)
    ap.add_argument("--log", help="execution log (default: <output>.log.jsonl)")
    ap.add_argument("--workers", type=int, default=3, help="questions answered in parallel (1 = sequential)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    ids, prompts = load_questions(a.input)
    if not ids or len(set(ids)) != len(ids):
        ap.error("question ids must be unique")
    if a.limit:
        ids, prompts = ids[:a.limit], prompts[:a.limit]
    check(ids, prompts)
    if a.check_only:
        return
    if not a.output:
        ap.error("--output is required")
    if not os.environ.get("UPSTAGE_API_KEY"):
        ap.error("set the UPSTAGE_API_KEY environment variable")
    out = Path(a.output)
    log_path = Path(a.log) if a.log else out.with_name(out.name + ".log.jsonl")
    for t in (out, log_path):
        if t.exists():
            ap.error(f"refusing to overwrite {t}")
        t.parent.mkdir(parents=True, exist_ok=True)

    client = make_client()                 # max_retries=0: the SDK never retries on its own
    results = [None] * len(ids)
    lock = threading.Lock()
    done = [0]
    t0 = time.time()

    def work(i):
        letter, info = answer_one(client, ids[i], prompts[i])
        with lock:
            results[i] = (letter, info)
            done[0] += 1
            if done[0] % 25 == 0 or info.get("fallback"):
                print(f"  [{done[0]}/{len(ids)}] {ids[i]} -> ({letter}) calls={info['llm_calls']}"
                      f"{' FALLBACK' if info.get('fallback') else ''}  ({time.time() - t0:.0f}s)", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(work, range(len(ids))))

    with open(log_path, "x", encoding="utf-8") as f:
        for qid, (letter, info) in zip(ids, results):
            f.write(json.dumps({"question_id": qid, "answer": letter, **info}, ensure_ascii=False) + "\n")
    save_responses(out, ids, [format_response(letter) for letter, _ in results])
    calls = [info["llm_calls"] for _, info in results]
    print(f"saved {out} ({len(ids)} rows) and {log_path}")
    print(f"LLM calls: total {sum(calls)}, avg {np.mean(calls):.2f}, max {max(calls)} (limit {BUDGET}); "
          f"fallback rows {sum(info['fallback'] for _, info in results)}; "
          f"context used {sum(bool(info['context_ids']) for _, info in results)}/{len(ids)}")


if __name__ == "__main__":
    main()
