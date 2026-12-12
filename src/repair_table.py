import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from build_mmlu import PASSAGE_MODEL, embed_texts
from llm import make_client

SOURCE_SHA = '2fd1a611a2ffa793e645e5380659cfd8ba7f59f47166f84a8ca59085f3e7851d'
# Transcribed from the bracket groups on physical PDF page 20.
# Retain the surrounding 1981 addendum and its admission-year condition.
OLD = '\n'.join(['등 급 성적점'] + [s for g,v in zip('ABCD','4321') for s in (f'{g}+ '+ '\uf000'*3, f'{g} '+ '\uf000'*2+' '+v, f'{g}- '+ '\uf000'*3)] + ['F '+ '\uf000'*4+' 0'])
NEW = '\n'.join(['등급 | 성적점'] + [f'{g}{suffix} | {v}' for g,v in zip('ABCD','4321') for suffix in ('+','','-')] + ['F | 0'])

def load_and_repair(pdf, base):
    sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    meta = json.loads((base/'meta.json').read_text(encoding='utf-8-sig'))
    if sha != SOURCE_SHA or meta.get('source_sha256') != sha or meta.get('passage_model') != PASSAGE_MODEL:
        raise ValueError('Expected the verified ewha.pdf and its original article-aware index')
    chunks = json.loads((base/'chunks.json').read_text(encoding='utf-8-sig'))
    vectors = np.load(base/'embeddings.npy', allow_pickle=False)
    if vectors.shape != (len(chunks),1024) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors,axis=1)<=1e-12):
        raise ValueError('Invalid baseline embeddings')
    if len({c['id'] for c in chunks}) != len(chunks):
        raise ValueError('Duplicate chunk IDs')
    matches = [i for i,c in enumerate(chunks) if c['page'] <= 20 <= c.get('page_end',c['page']) and OLD in c['text']]
    if len(matches)!=1: raise ValueError(f'Expected exactly one original page-20 grade table; found {len(matches)}')
    i = matches[0]; c = chunks[i]
    if c['text'].count(OLD)!=1 or '1980학년도 이전 입학생' not in c['text']:
        raise ValueError('Unexpected table or missing applicability clause')
    repaired = c['text'].replace(OLD,NEW,1)
    if len(repaired)>meta['max_chars']: raise ValueError('Repair exceeds chunk limit')
    chunks[i] = {**c, 'text':repaired}
    return chunks,vectors,meta,i

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf',type=Path,required=True)
    p.add_argument('--base-index',type=Path,default=Path('indexes/ewha_article'))
    p.add_argument('--out',type=Path,default=Path('indexes/ewha_table'))
    p.add_argument('--check-only',action='store_true')
    a=p.parse_args()
    if a.base_index.resolve()==a.out.resolve(): p.error('Use a new index directory')
    chunks,vectors,meta,i=load_and_repair(a.pdf,a.base_index)
    print('Total chunks:',len(chunks),'| unchanged:',len(chunks)-1,'| repaired: 1')
    print('Repaired chunk:',chunks[i]['id'],'| PDF page: 20')
    print(chunks[i]['text'])
    if a.check_only:return
    if a.out.exists(): p.error('Output directory already exists; use a new directory')
    new=embed_texts(make_client(),[chunks[i]['text']],PASSAGE_MODEL,retries=1)
    if new.shape!=(1,1024) or not np.isfinite(new).all() or np.linalg.norm(new[0])<=1e-12:
        raise ValueError('Invalid repaired chunk embedding')
    vectors[i]=new[0]
    a.out.mkdir(parents=True,exist_ok=False)
    summary={**meta,'table_repair':'verified_grade_table_page20_v1','repaired_chunk_ids':[chunks[i]['id']],
        'reused_embedding_count':len(chunks)-1,'new_embedding_count':1,
        'max_chunk_length':max(len(c['text']) for c in chunks)}
    for name,obj in [('chunks.json',chunks),('meta.json',summary),('chunking_summary.json',summary),('table_repair.json',{'page':20,'chunk_id':chunks[i]['id'],'before':OLD,'after':NEW,'method':'Manual source transcription; original PDF bracket groups verified; no QA data used'})]:
        (a.out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    np.save(a.out/'embeddings.npy',vectors)
    print('Saved:',a.out)

if __name__=='__main__':main()
