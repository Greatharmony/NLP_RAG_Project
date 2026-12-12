import argparse
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
from build_mmlu import PASSAGE_MODEL, make_client, embed_texts

# Match headings at the beginning of a line, not references inside a sentence.
ARTICLE = re.compile(r'^\s*제\s*\d+\s*조(?:\s*의\s*\d+)?(?=\s|\(|（|\[|<|$)')
SECTION = re.compile(r'^\s*(?:제\s*\d+\s*[장절편관](?=\s|$)|부\s*칙(?=\s|[<(（\[]|$)|(?:\[\s*)?별\s*표(?:\s*\d+)?(?=\s|\]|$)|(?:\[\s*)?별\s*지(?=\s|\]|$))')


def extract_pages(path):
    try:
        import fitz
    except ImportError:
        from pypdf import PdfReader
        return [p.extract_text() or '' for p in PdfReader(str(path)).pages]
    with fitz.open(str(path)) as pdf:
        return [page.get_text('text', sort=True) for page in pdf]


def split_articles(pages):
    blocks, current = [], []
    kind, article, n_articles = 'preamble', None, 0
    def flush():
        if current:
            blocks.append((kind, article, current.copy()))
            current.clear()
    for page, text in enumerate(pages, 1):
        text = unicodedata.normalize('NFC', text).replace('\u00a0', ' ')
        for line in text.splitlines():
            line = re.sub(r'[ \t]+', ' ', line).strip()
            if not line:
                continue
            match = ARTICLE.match(line)
            if match:
                flush()
                kind = 'article'
                article = re.sub(r'\s+', '', match.group())
                n_articles += 1
            elif SECTION.match(line):
                flush()
                kind, article = 'section', None
            current.append((page, line))
    flush()
    if not n_articles:
        raise ValueError('No article headings recognized. Check PDF text extraction and ARTICLE regex before embedding.')
    return blocks, n_articles


def build_chunks(pages, source, max_chars, overlap):
    blocks, n_articles = split_articles(pages)
    chunks = []
    for block_no, (kind, article, lines) in enumerate(blocks, 1):
        text = '\n'.join(line for _, line in lines)
        # Keep physical PDF page information even for sections spanning multiple pages.
        ranges, pos = [], 0
        for page, line in lines:
            ranges.append((pos, pos + len(line), page))
            pos += len(line) + 1
        start, part = 0, 0
        while start < len(text):
            prefix = f'{article}\n' if article and start else ''
            capacity = max_chars - len(prefix)
            end = min(len(text), start + capacity)
            if end < len(text):
                # Prefer a line boundary near the end, without making tiny chunks.
                boundary = text.rfind('\n', start + capacity * 3 // 4, end)
                if boundary >= 0:
                    end = boundary + 1
            actual_pages = [p for lo, hi, p in ranges if lo < end and hi > start]
            body = text[start:end].strip()
            if body:
                part += 1
                chunks.append(dict(id=f'ewha-b{block_no:04d}-c{part:03d}', source=source,
                                   page=min(actual_pages), page_end=max(actual_pages),
                                   title=article or kind, article=article, kind=kind,
                                   field='ewha', text=prefix + body))
            if end == len(text):
                break
            start = max(start + 1, end - overlap)
    return chunks, n_articles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('indexes/ewha_article'))
    p.add_argument('--max-chars', type=int, default=1800)
    p.add_argument('--overlap', type=int, default=150)
    p.add_argument('--chunks-only', action='store_true')
    p.add_argument('--allow-empty-pages', action='store_true', help='Use only after checking blank pages are intentional')
    a = p.parse_args()
    if not a.pdf.is_file():
        p.error(f'PDF not found: {a.pdf}')
    if a.max_chars < 100 or not 0 <= a.overlap < a.max_chars // 2:
        p.error('Require max-chars >= 100 and 0 <= overlap < max-chars / 2')
    if (a.out / 'embeddings.npy').exists():
        p.error('Index already has embeddings. Use a different --out directory.')
    pages = extract_pages(a.pdf)
    empty = [i for i, text in enumerate(pages, 1) if not text.strip()]
    if empty and not a.allow_empty_pages:
        p.error(f'No extracted text on PDF pages {empty}; inspect PDF before continuing. --allow-empty-pages only for intentionally blank pages.')
    chunks, articles = build_chunks(pages, a.pdf.name, a.max_chars, a.overlap)
    if not chunks:
        raise RuntimeError('No chunks produced')
    a.out.mkdir(parents=True, exist_ok=True)
    def write_json(name, data):
        (a.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    write_json('chunks.json', chunks)
    meta = dict(source=a.pdf.name, input_file=str(a.pdf), source_sha256=hashlib.sha256(a.pdf.read_bytes()).hexdigest(),
                passage_model=PASSAGE_MODEL, chunking='article_aware_with_long_block_split',
                chunk_size=None, max_chars=a.max_chars, chunk_overlap=a.overlap, scope_chars=None,
                num_documents=1, num_pages=len(pages), empty_pages=empty, num_articles=articles,
                num_chunks=len(chunks), max_chunk_length=max(len(c['text']) for c in chunks),
                created=time.strftime('%Y-%m-%d %H:%M:%S'))
    write_json('chunking_summary.json', meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    if a.chunks_only:
        print('Chunks only: inspect chunks.json before embedding.')
        return
    vectors = embed_texts(make_client(), [c['text'] for c in chunks], PASSAGE_MODEL)
    if vectors.shape != (len(chunks), 1024) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) <= 1e-12):
        raise RuntimeError(f'Invalid embedding matrix: {vectors.shape}')
    np.save(a.out / 'embeddings.npy', vectors)
    write_json('meta.json', {**meta, 'dim': int(vectors.shape[1])})
    print(f'Saved index: {a.out} ({len(chunks)} chunks)')


if __name__ == '__main__':
    main()
