"""Pin SciQ question IDs and checksum prompt files without distributing raw texts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

HERE = Path(__file__).parent
REV = '2c94ad3e1aafab77146f384e23536f97a4849815'
HASH = {
    'test': '3a719356a29b127fc54ef3c7f51a034db4bd105d5717215e8c85d2aa58d60667',
    'validation': '455dd9f1d725cd3ecbce369799a2fbbdbbfecf51ab84a86d56ba3370dc847b8a',
    'train': '19644360954006d06e9ad3df07bddb34f8535c081b831d48f604603c713ac167',
}
SYSTEM = ("Answer the science question in one complete, self-contained English sentence. "
          "Do not repeat the question.")
EXCLUDE = re.compile(r'\b(following|below|above|figure|diagram|insert|shown|pictured|passage|chart|image|table)\b|[<>]|__|\b[A-D]\.',re.I)


def normalize(s):
    return ' '.join(re.findall(r'[^_\W]+',unicodedata.normalize("NFKC",s).casefold()))


def read(root,split):
    import pyarrow.parquet as pq
    import requests
    path = root / (split+'.parquet')
    if not path.exists():
        url = f'https://huggingface.co/datasets/allenai/sciq/resolve/{REV}/data/{split}-00000-of-00001.parquet'
        r = requests.get(url,timeout=90)
        r.raise_for_status()
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(r.content)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=HASH[split]:
        raise ValueError(f'SciQ source mismatch: {path.name}')
    return pq.read_table(path,use_threads=False).to_pylist()


def eligible(rows,split,questions,supports):
    selected = []
    for i,r in enumerate(rows):
        q,a = r['question'].strip(),r['correct_answer'].strip()
        if not (q.endswith('?') and 5<=len(q.split())<=24 and 1<=len(a.split())<=8) or EXCLUDE.search(q):
            continue
        x,y = normalize(q), normalize(r['support'] or '')
        if x in questions or (y and y in supports):
            continue
        questions.add(x)
        if y:
            supports.add(y)
        selected.append(dict(source=f'sciq/{split}/{i}',prompt=q,answer=a))
    return selected


def make(root,dest):
    dest.mkdir(parents=True,exist_ok=True)
    questions, supports = set(),set()
    groups = {}
    counts = {}
    for j,split in enumerate(HASH):
        rows = eligible(read(root,split),split,questions,supports)
        rng = np.random.default_rng(411003+j)
        picked = [rows[i] for i in rng.permutation(len(rows))]
        counts[split]=len(rows)
        if split=='train':
            groups['tune']=picked[:48]
            groups['pilot']=picked[48:432]
            n = min(9216,(len(rows)-432)//96*96)
            groups['reserve'] = picked[432:432+n]
        else:
            groups[split] = picked[:768]
    meta = dict(commit=REV,available=counts,files={})
    for k,rows in groups.items():
        n=len(rows)
        if n<48 or n%48 or (k in ('test','validation') and n!=768):
            raise ValueError(k)
        raw=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows).encode()
        meta['files'][k] = dict(rows=n,sha256=hashlib.sha256(raw).hexdigest())
        (dest/(k+'.jsonl')).write_bytes(raw)
    return meta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--freeze',action='store_true')
    a=p.parse_args()
    record=make(a.root,a.dest)
    summary=HERE/'sources.json'
    if a.freeze:
        summary.write_text(json.dumps(record,indent=2)+'\n')
    elif json.loads(summary.read_text())!=record:
        raise ValueError("Check input version and NumPy permutation")
    print(record)
