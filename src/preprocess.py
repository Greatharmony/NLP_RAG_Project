import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

IPA_CHARS = "ˈˌːəɪʊʃʒθðŋɔɑæɛʌɒɜɐʔɹɾʎɲχʁ"
_paren = re.compile(r"\s*\(([^()]*)\)")


def clean_text(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\[(?:\d+|[a-z]|citation needed|note \d+|nb \d+)\]", "", text, flags=re.I)
    text = re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)

    def drop_paren(m):
        inner = m.group(1)
        if (any(ch in inner for ch in IPA_CHARS) or re.search(r"\b(listen|pronounced|pronunciation)\b", inner, re.I)
                or not re.sub(r"[\s;,:.\-–]", "", inner)):
            return ""
        return m.group(0)
    for _ in range(2):
        text = _paren.sub(drop_paren, text)
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1:", line.strip())
        if re.match(r"^coordinates\s*:", line, re.I):
            continue
        line = re.sub(r"\s*Coordinates:\s*[\d°′″'.\sNSEW,;/]+", " ", line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        line = re.sub(r"\s+([,.;:])", r"\1", line)
        if line:
            lines.append(line)
    return "\n".join(lines)


_bad_title = re.compile(r"^(list of|lists of|index of|outline of|glossary of|bibliography of)\b", re.I)
_media = re.compile(r"\((?:[^()]*\s)?(film|album|song|single|band|tv series|television series|novel|play|"
                    r"magazine|journal|episode|video game|soundtrack|ep|musical|opera)\)$", re.I)


def filter_reason(doc, min_chars):
    if _bad_title.search(doc["title"]):
        return "list_or_index"
    if re.match(r"^journal of\b", doc["title"], re.I) or re.search(r"\((academic )?journal\)$", doc["title"], re.I):
        return "publication"
    if _media.search(doc["title"]):
        return "media_work"
    if len(doc["full_text"]) < min_chars or not doc["full_text"].strip():
        return "too_short"
    return None


def rank(doc):
    try:
        value = int(doc.get("search_rank"))
        return value if value > 0 else float("inf")
    except (ValueError, TypeError):
        return float("inf")


def provenance(doc):
    return {k: doc.get(k) for k in ("field", "keyword", "search_rank", "page_id", "title", "url", "revision_id", "retrieved_at")}


def dedupe(docs):
    out, index = [], {}
    for d in sorted(docs, key=rank):
        pid = str(d.get("page_id") or "").strip()
        key = ("id", pid) if pid else ("title", d["title"].strip().casefold())
        if key in index:
            kept = out[index[key]]
            if d["field"] not in kept["domains"]:
                kept["domains"].append(d["field"])
            kept["provenance"].append(provenance(d))
            continue
        index[key] = len(out)
        out.append({**d, "domains": [d["field"]], "provenance": [provenance(d)]})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scope', type=int, default=5000)
    p.add_argument('--min-chars', type=int, required=True, help='Team document length filter threshold')
    a = p.parse_args()
    if a.scope <= 0 or a.min_chars < 0 or a.input.resolve() == a.output.resolve():
        p.error('Positive scope, nonnegative min-chars, distinct input and output required')
    if a.output.exists():
        p.error('Output already exists; use a new output file')
    docs, rejected, filtered = [], [], Counter()
    raw_count = raw_chars = cleaned_chars = 0
    with a.input.open(encoding='utf-8-sig') as src:
        for line_no, line in enumerate(src, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            text = d['full_text']
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f'Empty/invalid full_text at line {line_no}')
            if d.get('scope_chars') is not None:
                raise ValueError('Use original full-text JSONL, not a previously scoped file')
            raw_count += 1
            raw_chars += len(text)
            d['original_char_count'] = len(text)
            d['full_text'] = clean_text(text)
            d['cleaned_char_count'] = len(d['full_text'])
            cleaned_chars += d['cleaned_char_count']
            reason = filter_reason(d, a.min_chars)
            if reason:
                filtered[reason] += 1
                rejected.append({**provenance(d), 'reason': reason})
            else:
                docs.append(d)
    unique = dedupe(docs)
    if not unique:
        raise ValueError('No documents after preprocessing')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.output.with_suffix(a.output.suffix + '.tmp')
    retained = cut = 0
    counts, memberships = Counter(), Counter()
    with tmp.open('w', encoding='utf-8') as out:
        for d in unique:
            cut += len(d['full_text']) > a.scope
            d['full_text'] = d['full_text'][:a.scope]
            d['char_count'] = len(d['full_text'])
            d['scope_chars'] = a.scope
            retained += d['char_count']
            counts[d['field']] += 1
            memberships.update(d['domains'])
            out.write(json.dumps(d, ensure_ascii=False) + '\n')
    tmp.replace(a.output)
    summary = dict(input_records=raw_count, filtered_records=sum(filtered.values()),
                   filter_reasons=dict(filtered), duplicate_records=len(docs)-len(unique),
                   records=len(unique), original_chars=raw_chars, cleaned_chars=cleaned_chars,
                   cleaned_unique_chars=sum(d['cleaned_char_count'] for d in unique),
                   retained_chars=retained, truncated_records=cut, scope_chars=a.scope,
                   min_chars=a.min_chars, by_field=dict(counts), domain_memberships=dict(memberships),
                   processing_order=['clean', 'filter', 'dedupe', 'scope'])
    a.output.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    a.output.with_suffix('.rejected.jsonl').write_text(''.join(json.dumps(d, ensure_ascii=False)+'\n' for d in rejected), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print('Saved:', a.output)


if __name__ == '__main__':
    main()
