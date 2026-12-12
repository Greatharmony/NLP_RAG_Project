import argparse
import json
from pathlib import Path
from collections import Counter

from llm import (load_questions, make_client, build_messages, call_llm,
                     option_letters, extract_letter, format_response, save_responses)
from retriever import retrieve, route_question, format_context, _load_index
from reranker import rerank, CANDIDATE_K, FINAL_K
from retrieval import (retrieve_all_options, build_all_options_query,
                      select_near_duplicate, POOL_K, DUPLICATE_THRESHOLD)


def get_final_context(client, prompt):
    route = route_question(prompt)
    if route == 'ewha':
        chunks = retrieve(prompt, k=FINAL_K)
        return format_context(chunks), chunks, {
            'route': route, 'llm_calls': 0,
            'rerank': {'status': 'ewha_unchanged', 'llm_calls': 0},
            'filtering': {'status': 'ewha_unchanged', 'after_count': len(chunks)}}
    pool = retrieve_all_options(prompt, k=POOL_K)
    if not pool or len(pool) > POOL_K or len({c['id'] for c in pool}) != len(pool):
        raise ValueError('Invalid dense candidate pool')
    selected = select_near_duplicate(pool, k=CANDIDATE_K)
    candidates = [dict(c, original_dense_rank=c['dense_rank']) for c in selected]
    ranked, ri = rerank(client, prompt, candidates, k=FINAL_K)
    if ri['status'] == 'ok':
        kept = [c for c in ranked if c['relevance_score'] >= 2]
        status = 'filtered' if kept else 'no_context'
    elif ri['status'] == 'parse_fallback':
        kept = ranked
        status = 'parse_fallback_keep_dedup_dense'
    else:
        raise ValueError('Unexpected rerank status')
    if ri['llm_calls'] not in (1, 3):
        raise ValueError('Unexpected rerank call count')
    return format_context(kept), kept, {
        'route': route, 'llm_calls': ri['llm_calls'],
        'query_mode': 'all_options', 'search_query': build_all_options_query(prompt),
        'dense_candidates': pool,
        'dedup': {'pool_count': len(pool), 'retained_count': len(candidates),
                  'threshold': DUPLICATE_THRESHOLD,
                  'duplicate_count': selected[0]['duplicate_count'],
                  'rejected_duplicates': selected[0]['rejected_duplicates'],
                  'retained_ids': [c['id'] for c in candidates]},
        'rerank': ri,
        'filtering': {'threshold': 2, 'status': status,
                      'before_count': len(ranked), 'after_count': len(kept),
                      'before_ids': [c['id'] for c in ranked],
                      'after_ids': [c['id'] for c in kept]}}


def answer_one(client, prompt):
    context, chunks, info = get_final_context(client, prompt)
    raw = call_llm(client, build_messages(prompt, context))
    valid = option_letters(prompt)
    letter, how = extract_letter(raw, valid)
    if letter is None:
        letter, how = valid[0], 'fallback'
    return letter, {**info, 'experiment': 'R05-B-fresh', 'mode': 'rag',
                    'retrieved': chunks, 'valid_options': valid,
                    'raw_response': raw, 'parsed': letter, 'parse_method': how,
                    'llm_calls': 1 + info['llm_calls']}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', required=True)
    ap.add_argument('--output')
    ap.add_argument('--log')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--check-only', action='store_true')
    args = ap.parse_args()
    ids, prompts = load_questions(args.input)
    if not ids or len(set(ids)) != len(ids):
        ap.error('Input must contain questions with unique IDs')
    if args.limit is not None:
        if args.limit < 1:
            ap.error('--limit must be positive')
        ids, prompts = ids[:args.limit], prompts[:args.limit]
    routes = Counter(route_question(p) for p in prompts)
    for p in prompts:
        if route_question(p) == 'mmlu':
            build_all_options_query(p)
    for route in routes:
        _load_index(route)
    print('Routes:', dict(routes))
    print('Expected LLM calls:', routes['ewha'] + 2*routes['mmlu'],
          'to', routes['ewha'] + 4*routes['mmlu'])
    if args.check_only:
        return
    if not args.output or not args.log:
        ap.error('--output and --log required unless --check-only')
    targets = {Path(args.output).resolve(), Path(args.log).resolve()}
    if len(targets) != 2 or Path(args.input).resolve() in targets:
        ap.error('Output/log must be distinct and not overwrite input')
    for path in targets:
        if path.exists():
            ap.error(f'Refusing to overwrite existing file: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
    client = make_client()
    answers = []
    with open(args.log, 'x', encoding='utf-8') as log:
        for i, (qid, prompt) in enumerate(zip(ids, prompts), 1):
            try:
                letter, info = answer_one(client, prompt)
            except Exception as e:
                log.write(json.dumps({'question_id': qid, 'error': repr(e)}, ensure_ascii=False)+'\n')
                raise RuntimeError(f'R05-B failed at {qid}; no final responses file written') from e
            answers.append(format_response(letter))
            log.write(json.dumps({'question_id': qid, **info}, ensure_ascii=False)+'\n')
            print(f'[{i}/{len(ids)}] {qid} -> ({letter}) calls={info["llm_calls"]}', flush=True)
    save_responses(args.output, ids, answers)
    print('Saved:', args.output, args.log)


if __name__ == '__main__':
    main()
