import argparse
import json
import re
import numpy as np
import unicodedata
from collections import Counter
from pathlib import Path
from llm import (load_questions, make_client, build_messages, call_llm,
                     option_letters, extract_letter, format_response, save_responses)
from retriever import _load_index, embed_query, format_context, route_question
from reranker import rerank, CANDIDATE_K, FINAL_K

POOL_K = 40
NGRAM_SIZE = 5
DUPLICATE_THRESHOLD = 0.7
TOP_K = 5

OPTION_PATTERN = re.compile(r"^[ \t]*\(([A-J])\)[ \t]*", re.MULTILINE)

def split_options(prompt):
    text = "\n".join(prompt.splitlines())
    text = re.sub(r"^QUESTION\s*\d+\)\s*", "", text)
    matches = list(OPTION_PATTERN.finditer(text))
    letters = [m.group(1) for m in matches]
    if len(matches) < 2 or letters != list("ABCDEFGHIJ"[:len(matches)]):
        raise ValueError("Cannot parse sequential multiple-choice options")
    stem = text[:matches[0].start()].strip()
    options = []
    for i, m in enumerate(matches):
        end = matches[i+1].start() if i+1 < len(matches) else len(text)
        option = text[m.end():end].strip()
        if not option:
            raise ValueError("Empty option")
        options.append((m.group(1), option))
    if not stem:
        raise ValueError("Empty question stem")
    return stem, options


def build_all_options_query(prompt):
    stem, options = split_options(prompt)
    return stem + "\n" + "\n".join(f"({letter}) {opt}" for letter, opt in options)


def retrieve_all_options(prompt, k=POOL_K):
    if route_question(prompt) != "mmlu":
        raise ValueError("All-option retrieval is only used for MMLU")
    query = build_all_options_query(prompt)
    chunks, matrix = _load_index("mmlu")
    scores = matrix @ embed_query(query)
    top = np.argsort(-scores)[:k]
    return [dict(id=chunks[i]["id"], source=chunks[i]["source"],
                 page=chunks[i]["page"], route="mmlu", url=chunks[i].get("url"),
                 field=chunks[i].get("field"), title=chunks[i].get("title"),
                 score=round(float(scores[i]), 4), text=chunks[i]["text"],
                 query_mode="all_options", query_count=1) for i in top]


def load_source(path, ids, prompts):
    with open(path, encoding='utf-8-sig') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if [r.get('question_id') for r in rows] != ids:
        raise ValueError('Source log IDs/order must exactly match input CSV. Use the full original R03-B log and input CSV.')
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate question IDs')
    for r, prompt in zip(rows, prompts):
        qid = r['question_id']
        if r.get('error') or r.get('mode') != 'rag' or r.get('route') != route_question(prompt):
            raise ValueError(f'{qid}: invalid source row or route mismatch')
        if r.get('parsed') not in option_letters(prompt):
            raise ValueError(f'{qid}: invalid source answer')
        if not isinstance(r.get('raw_response'), str) or not isinstance(r.get('retrieved'), list) or len(r['retrieved']) != 5:
            raise ValueError(f'{qid}: expected complete R03-B row with 5 retrieved chunks')
        info = r['rerank']
        if r['route'] == 'ewha':
            if info['status'] != 'ewha_unchanged' or r['llm_calls'] != 1:
                raise ValueError(f'{qid}: invalid school row')
        else:
            if info.get('version') != 'R03-B' or info['status'] not in ('ok','parse_fallback'):
                raise ValueError(f'{qid}: expected R03-B rerank status')
            if info['llm_calls'] not in (1,3) or r['llm_calls'] != 1+info['llm_calls']:
                raise ValueError(f'{qid}: inconsistent call count')
            if info['status'] == 'ok' and any(type(c.get('relevance_score')) is not int or not 0 <= c['relevance_score'] <= 3 for c in r['retrieved']):
                raise ValueError(f'{qid}: missing or invalid relevance scores')
    return rows


def char_ngrams(text, n=NGRAM_SIZE):
    normalized = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    if len(normalized) < n:
        return {normalized} if normalized else set()
    return {normalized[i:i+n] for i in range(len(normalized) - n + 1)}


def containment_similarity(a, b):
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def select_near_duplicate(candidates, k=TOP_K, threshold=DUPLICATE_THRESHOLD):
    if k < 1 or not 0 < threshold <= 1:
        raise ValueError("invalid k or threshold")
    selected = []
    selected_grams = []
    rejected = []
    for rank, candidate in enumerate(candidates, 1):
        grams = char_ngrams(candidate["text"])
        similarities = [containment_similarity(grams, g) for g in selected_grams]
        max_sim = max(similarities, default=0.0)
        if max_sim >= threshold:
            duplicate = selected[similarities.index(max_sim)]
            rejected.append({"id": candidate["id"], "dense_rank": rank,
                             "duplicate_of": duplicate["id"],
                             "containment_similarity": round(max_sim, 6)})
            continue
        selected.append({**candidate, "dense_rank": rank,
                         "max_containment_similarity": round(max_sim, 6)})
        selected_grams.append(grams)
        if len(selected) == k:
            break
    for c in selected:
        c.update(retrieval_mode="near_duplicate", candidate_count=len(candidates),
                 duplicate_threshold=threshold, duplicate_count=len(rejected),
                 retained_count=len(selected), rejected_duplicates=rejected)
    return selected


def answer_one(client, prompt, row, threshold):
    if row['route'] == 'ewha':
        info = dict(row, experiment='R05-B', generation_reused=True,
                    new_llm_calls=0, reused_llm_calls=1,
                    filtering={'status':'ewha_unchanged','threshold':threshold,
                               'before_count':5,'after_count':5})
        return row['parsed'], info
    pool = retrieve_all_options(prompt, k=POOL_K)
    if not pool or len(pool) > POOL_K:
        raise ValueError('Unexpected dense candidate count')
    if len({c['id'] for c in pool}) != len(pool):
        raise ValueError('Nonunique candidate IDs')
    selected = select_near_duplicate(pool, k=CANDIDATE_K)
    # R03-B records dense_rank relative to its input. Preserve original rank separately.
    candidates = [dict(c, original_dense_rank=c['dense_rank']) for c in selected]
    ranked, ri = rerank(client, prompt, candidates, k=FINAL_K)
    if ri['status'] == 'ok':
        kept = [c for c in ranked if c['relevance_score'] >= threshold]
        status = 'filtered' if kept else 'no_context'
    elif ri['status'] == 'parse_fallback':
        kept = ranked
        status = 'parse_fallback_keep_dedup_dense'
    else:
        raise ValueError('Unexpected rerank status')
    calls = 1 + ri['llm_calls']
    if not 2 <= calls <= 4:
        raise ValueError('Unexpected LLM call count')
    valid = option_letters(prompt)
    raw = call_llm(client, build_messages(prompt, format_context(kept)))
    letter, how = extract_letter(raw, valid)
    if letter is None:
        letter, how = valid[0], 'fallback'
    info = {'question_id':row['question_id'], 'experiment':'R05-B', 'mode':'rag',
            'route':'mmlu','valid_options':valid,'retrieved':kept,
            'retrieval_mode':'dense_near_duplicate','query_mode':'all_options',
            'search_query':build_all_options_query(prompt),'rerank_mode':'relevance',
            'dense_candidates':pool,
            'dedup':{'pool_count':len(pool),'retained_count':len(candidates),
                     'threshold':DUPLICATE_THRESHOLD,'duplicate_count':selected[0]['duplicate_count'],
                     'rejected_duplicates':selected[0]['rejected_duplicates'],
                     'retained_ids':[c['id'] for c in candidates]},
            'rerank':ri,'filtering':{'threshold':threshold,'status':status,
                     'before_count':len(ranked),'after_count':len(kept),
                     'before_ids':[c['id'] for c in ranked],
                     'after_ids':[c['id'] for c in kept]},
            'raw_response':raw,'parsed':letter,'parse_method':how,
            'generation_reused':False,'new_llm_calls':calls,'reused_llm_calls':0,'llm_calls':calls}
    return letter, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True)
    ap.add_argument('--source-log', required=True, help='Full original R03-B log')
    ap.add_argument('--output')
    ap.add_argument('--log')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--min-score',type=int,choices=[1,2,3],default=2)
    ap.add_argument('--check-only',action='store_true')
    args = ap.parse_args()
    ids,prompts = load_questions(args.input)
    rows = load_source(args.source_log, ids, prompts)
    if args.limit is not None:
        if args.limit < 1:
            ap.error('--limit must be positive')
        ids,prompts,rows=ids[:args.limit],prompts[:args.limit],rows[:args.limit]
    for prompt, row in zip(prompts, rows):
        if row['route'] == 'mmlu':
            build_all_options_query(prompt)
    routes = Counter(r['route'] for r in rows)
    print('MMLU query mode: all_options')
    print('Routes:',dict(routes))
    print('Reused school answers:',routes['ewha'])
    print('New MMLU generations:',routes['mmlu'])
    print('Expected new LLM calls:',2*routes['mmlu'],'to',4*routes['mmlu'])
    if args.check_only:
        return
    if not args.output or not args.log:
        ap.error('--output and --log required unless --check-only')
    protected = {Path(args.input).resolve(),Path(args.source_log).resolve()}
    targets = {Path(args.output).resolve(),Path(args.log).resolve()}
    if len(targets)!=2 or protected & targets:
        ap.error('Output/log must be distinct and not overwrite input files')
    for p in targets:
        p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists():
            ap.error(f'Refusing to overwrite existing file: {p}')
    client=make_client() if routes['mmlu'] else None
    answers=[]
    with open(args.log,'x',encoding='utf-8') as f:
        for i,(qid,prompt,row) in enumerate(zip(ids,prompts,rows),1):
            try:
                letter,info=answer_one(client,prompt,row,args.min_score)
            except Exception as exc:
                f.write(json.dumps({'question_id':qid,'error':repr(exc)},ensure_ascii=False)+'\n')
                raise RuntimeError(f'R05-B failed at {qid}; no final responses file written') from exc
            answers.append(format_response(letter))
            f.write(json.dumps(info,ensure_ascii=False)+'\n')
            print(f'[{i}/{len(ids)}] {qid} -> ({letter}) {info["filtering"]["status"]} calls={info["new_llm_calls"]}',flush=True)
    save_responses(args.output,ids,answers)
    print('Saved:',args.output,args.log)

if __name__=='__main__':
    main()
