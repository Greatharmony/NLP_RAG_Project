import os
import re
from collections import defaultdict
from retriever import _load_index

ARTICLE = re.compile(r'제\s*(\d+)\s*조(?:\s*의\s*(\d+))?')
EXTERNAL = re.compile(r'[「『][^」』]*[」』]\s*$')
MAX_ADDED = 3
MAX_ADDED_CHARS = 5400

def enabled():
    value = os.environ.get('EWHA_CROSS_REF', '0')
    if value not in ('0', '1'):
        raise ValueError('EWHA_CROSS_REF must be 0 or 1')
    return value == '1'

def article_key(match):
    return f'제{int(match[1])}조' + (f'의{int(match[2])}' if match[2] else '')

def main_article_map(chunks):
    end = next((i for i,c in enumerate(chunks) if c['text'].lstrip().startswith('부칙')), None)
    if end is None:
        raise ValueError('Cannot locate first supplementary provision in Ewha index')
    by_article = defaultdict(list)
    by_id = {}
    for c in chunks[:end]:
        if c.get('kind') != 'article':
            continue
        m = ARTICLE.fullmatch(c.get('article') or '')
        if m:
            key = article_key(m)
            by_article[key].append(c)
            by_id[c['id']] = key
    if not by_article:
        raise ValueError('No main-body article metadata in Ewha index')
    return dict(by_article), by_id

def expand_cross_references(seeds, index_chunks=None):
    if index_chunks is None:
        index_chunks, _ = _load_index('ewha')
    article_map, main_ids = main_article_map(index_chunks)
    output = list(seeds)
    seen = {c['id'] for c in seeds}
    added, skipped = [], []
    used_chars = 0
    for seed in seeds:  # one hop, original dense rank order
        own = main_ids.get(seed['id'])
        if own is None:
            continue
        text = seed['text']
        for m in ARTICLE.finditer(text):
            target = article_key(m)
            if EXTERNAL.search(text[:m.start()]):
                skipped.append({'from_id':seed['id'], 'article':target, 'reason':'external_rule'})
                continue
            if target == own:
                continue
            targets = article_map.get(target, [])
            if not targets:
                skipped.append({'from_id':seed['id'], 'article':target, 'reason':'not_in_main_body'})
                continue
            missing = [c for c in targets if c['id'] not in seen]
            if not missing:
                continue
            if len(added) + len(missing) > MAX_ADDED or used_chars + sum(len(c['text']) for c in missing) > MAX_ADDED_CHARS:
                skipped.append({'from_id':seed['id'], 'article':target, 'reason':'budget'})
                continue
            for c in missing:
                row = {**c, 'route':'ewha', 'score':None, 'retrieval_type':'cross_reference',
                       'reference_from_id':seed['id'], 'reference_from_article':own}
                output.append(row)
                seen.add(c['id'])
                used_chars += len(c['text'])
                added.append({'id':c['id'], 'article':target, 'from_id':seed['id'], 'from_article':own})
    return output, {'enabled':True, 'base_count':len(seeds), 'added_count':len(added),
                    'final_count':len(output), 'added_chars':used_chars, 'max_added':MAX_ADDED,
                    'max_added_chars':MAX_ADDED_CHARS, 'added':added, 'skipped':skipped}
