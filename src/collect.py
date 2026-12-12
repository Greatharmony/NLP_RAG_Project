import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import requests

API = 'https://en.wikipedia.org/w/api.php'
TOP_K = 10
FIELDS = ('business', 'history', 'law', 'psychology', 'philosophy')


def save_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


class Wiki:
    def __init__(self, contact):
        self.session = requests.Session()
        self.session.headers['User-Agent'] = f'MMLU-RAG-UniversityProject/1.0 ({contact})'

    def call(self, **params):
        for attempt in range(5):
            delay = min(60, 2 ** (attempt + 1))
            try:
                time.sleep(0.5)
                r = self.session.get(API, params={
                    'action': 'query', 'format': 'json', 'formatversion': 2,
                    'maxlag': 5, **params}, timeout=(10, 60))
                if r.status_code in (429, 503):
                    retry = r.headers.get('Retry-After', '')
                    if retry.isdigit():
                        delay = max(delay, int(retry))
                r.raise_for_status()
                data = r.json()
                if 'error' in data:
                    raise RuntimeError(str(data['error']))
                if 'query' not in data:
                    raise RuntimeError('Missing query result')
                return data['query']
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                if attempt == 4:
                    raise RuntimeError(f'Wikipedia request failed: {exc}') from exc
                time.sleep(delay)

    def search(self, keyword):
        return self.call(list='search', srsearch=keyword, srnamespace=0,
                         srlimit=TOP_K, srsort='relevance', srprop='')['search']

    def document(self, page_id):
        # No exintro, exchars or exsentences: keep the full available text extract.
        page = self.call(pageids=page_id, prop='extracts|info|pageprops',
                         inprop='url', ppprop='disambiguation', explaintext=1,
                         exlimit=1, exsectionformat='wiki')['pages'][0]
        if page.get('missing') or not page.get('extract', '').strip():
            raise RuntimeError(f'Missing or empty full extract for {page_id}')
        if page.get('lastrevid') is None or not page.get('fullurl'):
            raise RuntimeError(f'Missing source metadata for {page_id}')
        text = page['extract']
        return dict(page_id=page_id, title=page['title'], url=page['fullurl'],
                    revision_id=page['lastrevid'],
                    retrieved_at=datetime.now(timezone.utc).isoformat(),
                    is_disambiguation='disambiguation' in page.get('pageprops', {}),
                    full_text=text, char_count=len(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--keywords', type=Path, default=Path('keywords.json'))
    parser.add_argument('--out', type=Path, default=Path('wiki_full_data'))
    parser.add_argument('--contact', required=True, help='Your email or Wikimedia user page URL for User-Agent')
    parser.add_argument('--limit-keywords', type=int, help='Optional number of keywords total for a pilot run')
    args = parser.parse_args()
    if args.limit_keywords is not None and args.limit_keywords < 1:
        parser.error('--limit-keywords must be positive')
    data = json.loads(args.keywords.read_text(encoding='utf-8-sig'))
    if set(data) != set(FIELDS):
        raise ValueError('Expected exactly the five MMLU fields')
    pairs = []
    for field in FIELDS:
        keys = data[field]['keywords']
        if len(keys) != 30 or any(not isinstance(k, str) or not k.strip() for k in keys) or len({k.strip().casefold() for k in keys}) != 30:
            raise ValueError(f'{field}: expected 30 distinct nonempty keywords')
        pairs.extend((field, k.strip()) for k in keys)
    if args.limit_keywords is not None:
        pairs = pairs[:args.limit_keywords]
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / 'full_text_cache'
    cache.mkdir(exist_ok=True)
    search_file = args.out / 'search_results.json'
    searches = json.loads(search_file.read_text(encoding='utf-8')) if search_file.exists() else {}
    wiki = Wiki(args.contact)
    rows_path = args.out / 'wikipedia_documents.jsonl'
    failures = []
    summaries = []
    unique_ids = set()
    counts = Counter()
    # Rebuild output from cached and newly fetched pages; caches survive interruption.
    with rows_path.open('w', encoding='utf-8') as out:
        for i, (field, keyword) in enumerate(pairs, 1):
            key = json.dumps([field, keyword], ensure_ascii=False)
            try:
                if key not in searches or len(searches[key]) < TOP_K:
                    searches[key] = wiki.search(keyword)
                    save_json(search_file, searches)
                hits = searches[key][:TOP_K]
            except RuntimeError as exc:
                failures.append(dict(field=field, keyword=keyword, stage='search', error=str(exc)))
                hits = []
            collected = 0
            for rank, hit in enumerate(hits, 1):
                page_id = hit['pageid']
                path = cache / f'{page_id}.json'
                try:
                    if path.exists():
                        doc = json.loads(path.read_text(encoding='utf-8'))
                    else:
                        doc = wiki.document(page_id)
                        save_json(path, doc)
                except (RuntimeError, requests.RequestException) as exc:
                    failures.append(dict(field=field, keyword=keyword, rank=rank,
                                         page_id=page_id, title=hit['title'], stage='document', error=str(exc)))
                    continue
                row = dict(field=field, keyword=keyword, search_rank=rank, **doc)
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                collected += 1
                unique_ids.add(page_id)
                counts[field] += 1
            out.flush()
            summaries.append(dict(field=field, keyword=keyword, requested=TOP_K,
                                  search_hits=len(hits), collected=collected))
            print(f'[{i}/{len(pairs)}] {field} | {keyword} | {collected}/{TOP_K}', flush=True)
            save_json(args.out / 'collection_summary.json', dict(
                content_type='full', planned_keywords=len(pairs), processed_keywords=i,
                target_records=len(pairs)*TOP_K, collected_records=sum(counts.values()),
                unique_documents=len(unique_ids), by_field={f: counts[f] for f in FIELDS},
                incomplete_keywords=[s for s in summaries if s['collected'] != TOP_K],
                per_keyword=summaries, failures=failures))
    print(f'Output: {rows_path} | records={sum(counts.values())} | unique={len(unique_ids)}')
    if any(s['collected'] != TOP_K for s in summaries):
        print('Some keywords have fewer than 10 documents. Check collection_summary.json.')


if __name__ == '__main__':
    main()
