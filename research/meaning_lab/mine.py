"""Estimate local paraphrase support from repeated bilingual pivots, off-line."""
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import argparse
import hashlib
import re
import json

import pyarrow.parquet as pq

REPO = "fyaronskiy/ru-paraphrase-NMT-Leipzig-cleaned"
REV = "c3556fbb55ea7b9d27aa56cec2c985d3481bd0ff"
DIGEST = "d2f59c343b79ab073b280352ddc3acbd644555bd36215e1928bca15c31ab192d"
URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/data/train-00000-of-00001.parquet"

WORDS = re.compile(r"[а-яё]+(?:-[а-яё]+)*")
TOKEN = re.compile(r"\w+(?:-\w+)*|[^\s]")
def spans(a, b):
    a, b = [TOKEN.findall(v.casefold().replace("ё", "е")) for v in (a, b)]
    if not 4 <= min(len(a),len(b)) or max(len(a),len(b)) > 68:
        return
    for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        if op != 'replace' or max(j-i,l-k) > 4:
            continue
        if not all(map(WORDS.fullmatch, a[i:j]+b[k:l])):
            continue
        if not ((i == k == 0 or i*k and a[i-1] == b[k-1]) and
                (j==len(a) and l==len(b) or (j<len(a) and l<len(b) and a[j]==b[l]))):
            continue
        yield ' '.join(a[i:j]),' '.join(b[k:l])


def mine(source, target):
    with source.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest() == DIGEST
    file = pq.ParquetFile(source)
    stats = defaultdict(lambda: [0,0,0,0])
    rows = 0
    for n,b in enumerate(file.iter_batches(20000, columns=['original','ru','forward_entailment','backward_entailment','p_good'])):
        for a,b,x,y,p in zip(*map(lambda c:c.to_pylist(),b.columns)):
            if p < .33 or min(x,y) < .3:
                continue
            rows += 1
            for u,v in set(spans(a,b)):
                cur = stats[(u,v) if u < v else (v,u)]
                cur[int(u>v)] += 1
                cur[2] += int(min(x,y)>=.85 and p>=.8)
                cur[3] += min(x,y)
        if n%10 == 0:
            print(n,rows,len(stats),flush=True)
    records = sorted([(u,v,a,b,h,round(avg/(a+b),4))
                       for (u,v),(a,b,h,avg) in stats.items() if a+b >= 3],
                     key=lambda z: (-(z[2]+z[3]),z[0],z[1]))
    target.write_text(json.dumps(records,ensure_ascii=False,indent=None,separators=(',',':'))+'\n')
    print(rows,len(stats),len(records),hashlib.sha256(target.read_bytes()).hexdigest())

if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('source',type=Path)
    cli.add_argument('output',type=Path)
    options = cli.parse_args()
    mine(options.source,options.output)
