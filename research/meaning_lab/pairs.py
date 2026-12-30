"""Private batch for scoring ordinary changes. Only licensed development prose."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from scripts.pack_kernel import build
from wassermark.meaning_text import words

def pairs(work, docs):
    seen = set()
    rows = []
    def add(doc, i, t, mode):
        s = docs[doc][i]
        if (s,t) in seen or len(t.split())<3 or len(t)>620 or (words(s)==words(t) and s!=t):return
        if sorted(re.findall(r"\d+",s))!=sorted(re.findall(r"\d+",t)):return
        seen.add((s,t))
        rows.append(dict(doc=doc,i=i,s=s,t=t,kind=mode))
    for doc, sentences in docs.items():
        for i,s in enumerate(sentences):
            add(doc,i,s,'control')
    for r in map(json.loads,(work/'koutput/rewrites/outputs.jsonl').read_text().splitlines()):
        doc,i,k=r['id'].split('/')
        if doc in docs:add(doc,int(i),r['text'].strip(),'q'+k)
    for r in map(json.loads,(work/'beams.jsonl').read_text().splitlines()):
        for v in r['alts']:
            add(r['doc'],r['i'],v['s'],'beam')
    for r in json.loads((work/'lexical.json').read_bytes()):
        add(r['doc'],r['i'],r['s'][:r['start']]+r['b']+r['s'][r['end']:],'lex')
    return rows

def pack(out,dest,account,slug='wassermark-meaning-judge'):
    config = json.loads(Path('research/rewriter4/gpu.json').read_bytes())
    config['entry']='research/meaning_lab/gpu_judge.py'
    config['args']=['/kaggle/temp/wassermark/pairs.jsonl',hashlib.sha256(out.read_bytes()).hexdigest()]
    print(config['args'][1])
    build(dest,account,slug,data={'pairs.jsonl':out},**config)

if __name__=='__main__':
    work,corpus,dest = map(Path,sys.argv[1:4])
    docs = {d['id']:d['sentences'] for d in json.loads(corpus.read_bytes())[:6]}
    rows = pairs(work,docs)
    print(len(rows))
    file=work/'judge.jsonl'
    file.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    pack(file,dest,sys.argv[4])
