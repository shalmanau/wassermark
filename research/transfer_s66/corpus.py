"""S66 disjoint sampling. No source text is emitted into project artifacts."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from scipy.sparse import csr_matrix
from research.conditional_pivot_s62.beta.partition import load,Partition
from research.pivot_overlap.corpus import groups
from research.word_calibration.data import fingerprint
from research.word_pivots.controls import inputs,HALF
from wassermark.lexical_pivot import Lexicon
from wassermark.wordcode import words, MIN_WORDS
from .fetch import SOURCES,path

HERE=Path(__file__).parent
N=4096


def feed(folder,name):
    import pyarrow.parquet as pq
    source=path(folder,name)
    expected=json.loads((HERE/"sources.json").read_bytes())[name]
    if hashlib.sha256(source.read_bytes()).hexdigest()!=expected["sha256"]:
        raise ValueError("control checksum mismatch")
    dataset=pq.ParquetFile(source)
    if expected["rows"]!=dataset.metadata.num_rows:
        raise ValueError("unexpected source size")
    for group in dataset.iter_batches(columns=[expected["column"]],batch_size=1024,use_threads=False):
        for row in group.column(0).to_pylist():
            if not isinstance(row,str):
                raise ValueError("nontext control")
            yield row


def subsample(candidates,blocked,seed,n=N):
    stats={"short":0,"prior":0,"repeated":0}
    selected={}
    for i,full in enumerate(candidates):
        v=words(full)[:160]
        if len(v)<48:
            stats["short"]+=1
            continue
        text=" ".join(v)
        marker=hashlib.sha256(text.encode()).digest()
        if marker in blocked:
            stats["prior"]+=1
            continue
        if marker in selected:
            stats["repeated"]+=1
            continue
        selected[marker]=(i,text)
    blocked.update(selected)
    stats["available"]=len(selected)
    ids=np.random.default_rng(seed).permutation(len(selected))[:n]
    options=list(selected.values())
    rows=[options[i] for i in ids]
    stats["n"]=len(rows)
    stats["index_sha256"]=hashlib.sha256(np.array([r[0] for r in rows],dtype="<i8").tobytes()).hexdigest()
    stats["content_sha256"]=hashlib.sha256(b"".join(fingerprint(t) for i,t in rows)).hexdigest()
    return [t for i,t in rows],stats


def datasets(folder,controls,lang,limit=N):
    blocked=set()
    fourth=HALF[lang]//2
    for name,all_rows in inputs(controls,lang):
        blocked.update(map(fingerprint,all_rows))
        keep=all_rows[fourth:2*fourth]
        if limit!=N:
            keep=keep[:limit]
        yield "fit_"+name,keep,dict(n=len(keep))
    for j,(name,meta) in enumerate(SOURCES.items()):
        if meta[-1]==lang:
            keep,info=subsample(feed(folder,name),blocked,660301+j,limit)
            yield name,keep,info


@dataclass
class Corpus:
    profile: Partition
    index: dict
    frequent: csr_matrix
    rare: csr_matrix
    parts: dict
    n: np.ndarray
    examples: list
    meta: dict


def compile_rows(profile,source,head):
    index=dict(profile.index)
    common=len(index)
    col=[]
    ptr=[0]
    offset=0
    parts={}
    selections={}
    examples=[]
    for name,documents,metadata in source:
        counts=[]
        for i,text in enumerate(documents):
            count=len(words(text))
            if count<MIN_WORDS:
                raise ValueError("unexpected short control")
            counts.append(count)
            visible=groups(text,head)
            for tag in sorted(visible):
                col.append(index.setdefault(tag,len(index)))
            ptr.append(len(col))
            if i in (0,1,2,len(documents)-1):
                examples.append((offset+i,text))
        parts[name]=slice(offset,offset+len(documents))
        offset+=len(documents)
        selections[name]=dict(metadata,lengths=np.quantile(counts,[0,.5,1.]).tolist())
    x=csr_matrix((np.ones(len(col),np.int32),np.asarray(col,np.int32),np.asarray(ptr,np.int64)),
                 shape=(offset,len(index)))
    x.sort_indices()
    digest=hashlib.sha256()
    for word,h in index:
        data=word.encode()
        digest.update(struct.pack('<II',len(data),h))
        digest.update(data)
    if not x.has_canonical_format:
        raise ValueError("duplicate or unordered memberships")
    meta=dict(parts=selections,frequent=common,rare=len(index)-common,
              n=offset,nnz=int(x.nnz),label_order=digest.hexdigest())
    return Corpus(profile,index,x[:,:common],x[:,common:],parts,np.diff(x.indptr),examples,meta)


def compile_data(lang,folder,controls,profiles,tok,limit=N):
    lex=Lexicon(tok)
    head=lru_cache(maxsize=256000)(lambda term:lex.path(term)[0])
    profile=load(profiles,lang)
    ref=HERE.parent/'conditional_pivot_s62'/'beta'/(lang+'.json')
    meta=json.loads(ref.read_bytes())
    if meta['partition']!=hashlib.sha256((profiles/(lang+'_leaves.json')).read_bytes()).hexdigest():
        raise ValueError('partition fingerprint mismatch')
    source=datasets(folder,controls,lang,limit)
    return compile_rows(profile,source,head)
