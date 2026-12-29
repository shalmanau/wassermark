"""Private intermediate files for the six fixed Wikinews windows.

These files include text from third parties and local transformations.
Reconstruct under the CC BY 2.5 attribution noted in NEWS_PLAN, outside Git.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import resource
from time import process_time

from research.prose_topics.measure import BAD
from research.prose_model.trees import ATOM
from wassermark.wordcode import words
from .morph import Editor, MODES, fragments
from .reader import Option
from .search import dimensions

SHA = "b03da8d71ada96779e860e29a523a7e9f8bf5de3b595b45fd3c12d53b81958fa"
URL = ("https://huggingface.co/datasets/Fumika/Wikinews-multilingual/resolve/"
       "a77f72fe12cdba09b1d5819876520671706a1529/en_and_linked_multilingual_wikinews-v1.jsonl")
ORDER = "897c3935924d1e00d8c67e93b20a9cee16741dfefa92e1a8ebd255c8a4bab213"


def check(path,sha):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:
            raise ValueError("different revision")


def selection(path):
    check(path,SHA)
    k = 0
    with path.open() as f:
        for index,line in enumerate(f):
            r = json.loads(line)
            if r["lang"]!="ru":
                continue
            for i in range(len(r["text"])-3):
                blocks = r["text"][i:i+4]
                sizes = [len(words(b)) for b in blocks]
                if (320<=sum(sizes)<=400 and min(sizes)>=25 and
                    not any(BAD.search(b) for b in blocks)):
                    k += 1
                    text = "\n\n".join(blocks)
                    yield dict(id=k,index=index,begin=i,sizes=sizes,text=text,
                               url=r["url"],dataset=URL,licence="CC BY 2.5")
                    break
    if k!=6:
        raise ValueError("expected six windows")


def comparable(a,b):
    """Only initial case transfer may differ in the inventory of spellings."""
    if a==b:
        return True
    left,right = ATOM.findall(a),ATOM.findall(b)
    if not left or not right or len(left)!=len(right):
        return False
    if [x for x in left if x.isdecimal()]!=[x for x in right if x.isdecimal()]:
        return False
    if re.findall(r"\s+",a)!=re.findall(r"\s+",b):
        return False
    def punctuation(seq):
        return [(i,x) for i,x in enumerate(seq) if not x[0].isalnum()]
    if punctuation(left)!=punctuation(right):
        return False
    if left[0][:1].isalpha() and right[0][:1].isalpha() and left[0][:1].isupper()!=right[0][:1].isupper():
        return False
    if Counter(left)==Counter(right):
        return True
    def initial_lower(chunk):
        c = Counter(chunk)
        if chunk[0] and chunk[0][0].isupper() and (len(chunk[0])==1 or not chunk[0].isupper()):
            c.subtract([chunk[0]])
            c.update([chunk[0][:1].lower()+chunk[0][1:]])
        return c
    return (Counter(left)==initial_lower(right) or initial_lower(left)==Counter(right)
            or initial_lower(left)==initial_lower(right))


def valid(source,after):
    a,b = fragments(source),fragments(after)
    return (len(a)==len(b) and all(comparable(l,r) for l,r in zip(a,b))
            and Counter(words(source))==Counter(words(after)))


def serial(rows):
    return [[[v.text,v.edits] for v in group] for group in rows]


def unserial(data):
    return [[Option(tuple(words(t)),t,d) for t,d in group] for group in data]


def records(home,mode="F"):
    """Provider for independent S79. Join texts with NO additional separators."""
    if mode not in MODES:
        raise ValueError("unknown mode")
    for record in json.loads((Path(home)/"private.json").read_text()):
        yield record["id"],record["text"],unserial(record["variants"][mode])


def prepare(editor,source):
    stats = []
    private = []
    for r in selection(source):
        start = process_time()
        tables,counts = editor.document(r["text"])
        elapsed = process_time()-start
        n = len(words(r["text"]))
        assert n==sum(r["sizes"])
        summary = {}
        for mode,groups in tables.items():
            first = [g[0].text for g in groups]
            assert "".join(first)==r["text"]
            assert all(len(set(v.seq for v in g))==len(g) for g in groups)
            assert all(comparable(g[0].text,v.text) for g in groups for v in g)
            info = dimensions(groups,n//4)
            summary[mode] = dict(widths=list(map(len,groups)),**info)
        digest = hashlib.sha256(r["text"].encode()).hexdigest()
        stats.append(dict(id=r["id"],index=r["index"],begin=r["begin"],sizes=r["sizes"],
            digest=digest,n=n,rows=len(tables["F"]),counts=counts,modes=summary,cpu=round(elapsed,4)))
        private.append(dict(**r,variants={k:serial(v) for k,v in tables.items()}))
        print(r['id'],n,[summary[m]['n'] for m in MODES],round(elapsed,2),flush=True)
    return private,stats


def save(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("natasha","udpipe","home"):
        cli.add_argument(name,type=Path)
    args = cli.parse_args()
    base = args.home
    check(base/"order.json",ORDER)
    start = process_time()
    editor = Editor(args.natasha,args.udpipe,base/"order.json")
    cold = process_time()-start
    private,stats = prepare(editor,base/"wikinews.jsonl")
    save(base/"private.json",private)
    save(base/"windows.json",dict(load_cpu=round(cold,4),total_cpu=round(process_time()-start,3),
        max_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,documents=stats))
