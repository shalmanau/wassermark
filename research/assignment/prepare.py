"""Reproducible, source-disjoint flashcard and FAQ sets for H5c.

Only ID pairs and checksums are published. Raw texts and embedding caches
remain outside the repository. Run as python -m research.assignment.prepare.
"""
from __future__ import annotations

import argparse
import bz2
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).parent
LIMITS = {"bel":4800,"rus":144000,"deu":28800,"fra":28800,"eng":24000,"qqp":36000}
QQP = "https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/train-00000-of-00001.parquet"
QSHA = "4d6f02e643f7c36e9a4f7d4971a5ee9bd74063a319452fe6c87850c739774cd7"


def norm(s):
    return " ".join(re.findall(r"[^_\W]+",unicodedata.normalize("NFKC",s).casefold()))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def ensure(root, allow_new=False):
    import requests
    items = [(root/"qqp/train.parquet",QQP,QSHA)]
    for line in (HERE/"tatoeba.sha256").read_text().splitlines():
        expected,name = line.strip().split()
        url = f"https://downloads.tatoeba.org/exports/per_language/{name[:3]}/{name}"
        items.append((root/"tatoeba"/name,url,expected))
    for path,url,expected in items:
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            with requests.get(url,timeout=120,stream=True) as resp:
                resp.raise_for_status()
                tmp=path.with_suffix(".partial")
                with tmp.open("wb") as file:
                    for part in resp.iter_content(2**19):
                        file.write(part)
                tmp.replace(path)
        if digest(path)!=expected:
            if allow_new and path.suffix==".bz2":
                print("New snapshot. Will verify selected ID/text pairs instead.",path.name,flush=True)
            else:
                raise ValueError(f"{path.name}: snapshot mismatch. Reuse archived files or --replay-ids.")


def sentences(folder,lang,needed=None):
    out={}
    with bz2.open(folder/f"{lang}_sentences.tsv.bz2","rt",encoding="utf-8") as file:
        for line in file:
            item,language,text = line.rstrip("\r\n").split("\t",2)
            if language!=lang:
                raise ValueError("unexpected Tatoeba language")
            if needed is None or int(item) in needed:
                out[int(item)] = text.strip()
    return out


def components(a,b,size):
    # An entire connected component of translation/paraphrase edges is one source.
    mat=coo_matrix((np.ones(len(a),dtype=np.int8),(a,b)),shape=(size,size)).tocsr()
    return connected_components(mat,directed=False,return_labels=True)[1]


def allowed(a,b,seen):
    if re.search(r"https?://|www\.|@",a+b,flags=re.I):
        return False
    s,t=norm(a),norm(b)
    if not (5<=len(s.split())<=30 and 3<=len(t.split())<=45):
        return False
    if not s or not t or s==t or s in seen or t in seen:
        return False
    seen.update([s,t])
    return True


def qqp_rows(path, rng, seen):
    import pyarrow.parquet as pq
    rows=pq.read_table(path,use_threads=False).to_pylist()
    rows=[r for r in rows if r["label"]==1]
    vertex={}
    def vid(text):
        return vertex.setdefault(norm(text),len(vertex))
    a=np.asarray([vid(r["question1"]) for r in rows])
    b=np.asarray([vid(r["question2"]) for r in rows])
    comp=components(a,b,len(vertex))
    used=set()
    out=[]
    for i in rng.permutation(len(rows)):
        row=rows[i]
        key=int(comp[a[i]])
        if key in used:
            continue
        x,y=row["question1"].strip(),row["question2"].strip()
        if allowed(x,y,seen):
            used.add(key)
            out.append((row["idx"],row["idx"],x,y))
        if len(out)==LIMITS["qqp"]:
            break
    return out


def tatoeba_rows(folder,rng,seen):
    import pandas as pd
    links={}
    for lang in LIMITS:
        if lang=="qqp":
            continue
        p=folder/f"eng-{lang}_links.tsv.bz2"
        links[lang]=pd.read_csv(p,sep="\t",header=None,quoting=csv.QUOTE_NONE,dtype=np.int32).to_numpy()
    all_links=np.concatenate(list(links.values()),axis=0)
    ids=np.unique(all_links)
    a,b=np.searchsorted(ids,all_links).T
    comp=components(a,b,len(ids))
    print("Graph",len(all_links),"edges,",len(ids),"vertices,",int(comp.max()+1),"components",flush=True)
    del all_links,a,b
    eng=sentences(folder,"eng")
    used=set()
    for lang,pairs in links.items():
        tgt=eng if lang=="eng" else sentences(folder,lang)
        labels=comp[np.searchsorted(ids,pairs[:,0])]
        out=[]
        for i in rng.permutation(len(pairs)):
            key=int(labels[i])
            if key in used:
                continue
            j,k=map(int,pairs[i])
            x,y=eng.get(j,""),tgt.get(k,"")
            if allowed(x,y,seen):
                used.add(key)
                out.append((j,k,x,y))
            if len(out)==LIMITS[lang]:
                break
        del tgt
        yield lang,out


def write_rows(dest,lang,rows,ids_dir,*,replay=False):
    keep=len(rows)//96*96
    rows=rows[:keep]
    assert len(set(q[0] for q in rows))==len(rows)>0 and len(set(q[1] for q in rows))==len(rows)
    dest.mkdir(parents=True,exist_ok=True)
    ids_dir.mkdir(parents=True,exist_ok=True)
    raw="".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows).encode()
    file=dest/f"{lang}.jsonl"
    record=dict(lang=lang,pairs=len(rows),per_split=keep//2,
                sha256=hashlib.sha256(raw).hexdigest(),
                lists_per_split={str(k):keep//2//k for k in (8,12,16)})
    if replay:
        reference=json.loads((ids_dir/f"{lang}.json").read_text())
        if reference!=record:
            raise ValueError(f"{lang}: changed/removed sentence. Use the archived 2026-12-26 export.")
    else:
        body="".join(f"{r[0]}\t{r[1]}\n" for r in rows).encode()
        (ids_dir/f"{lang}.tsv.gz").write_bytes(gzip.compress(body,mtime=0))
        (ids_dir/f"{lang}.json").write_text(json.dumps(record,indent=2)+"\n")
    file.write_bytes(raw)
    print(record,flush=True)


def replay(root,dest,ids_dir):
    import pyarrow.parquet as pq
    for lang in LIMITS:
        ids=[tuple(map(int,s.split())) for s in gzip.decompress((ids_dir/f"{lang}.tsv.gz").read_bytes()).splitlines()]
        keys={i for i,j in ids}
        if lang=="qqp":
            pairs={r["idx"]:r for r in pq.read_table(root/"qqp/train.parquet").to_pylist() if r["idx"] in keys}
            rows=[(i,j,pairs[i]["question1"].strip(),pairs[j]["question2"].strip()) for i,j in ids]
        else:
            eng=sentences(root/"tatoeba","eng",keys)
            target=sentences(root/"tatoeba",lang,{j for i,j in ids})
            rows=[(i,j,eng.get(i,""),target.get(j,"")) for i,j in ids]
        write_rows(dest,lang,rows,ids_dir,replay=True)


def select(root,dest,ids_dir):
    rng=np.random.default_rng(110702)
    seen=set()
    for lang,rows in tatoeba_rows(root/"tatoeba",rng,seen):
        write_rows(dest,lang,rows,ids_dir)
    write_rows(dest,"qqp",qqp_rows(root/"qqp/train.parquet",rng,seen),ids_dir)


def encode(dest,ids_dir,model,languages):
    from research.semantic.prepare import MiniLM
    encoder=MiniLM(model)
    for lang in languages:
        source=dest/f"{lang}.jsonl"
        parent=dest/lang
        parent.mkdir(exist_ok=True)
        record=json.loads((ids_dir/f"{lang}.json").read_text())
        if digest(source)!=record["sha256"]:
            raise ValueError("input rows do not match frozen manifest")
        record["encoder"]="quint8-avx2-single-v1"
        manifest=parent/"manifest.json"
        if manifest.exists() and json.loads(manifest.read_text())!=record:
            raise ValueError("cache content mismatch, choose a fresh cache")
        manifest.write_text(json.dumps(record,indent=2)+"\n")
        rows=[json.loads(line) for line in source.read_text().splitlines()]
        start=time.perf_counter()
        block=768
        for offset in range(0,len(rows),block):
            file=parent/f"vectors-{offset:06}.npy"
            if file.exists():
                continue
            items=rows[offset:offset+block]
            x=np.stack([[encoder.encode(a),encoder.encode(b)] for _,_,a,b in items])
            assert x.shape==(len(items),2,384) and np.allclose(np.linalg.norm(x,axis=2),1.,atol=1e-5)
            tmp=parent/f"pending-{offset:06}.npy"
            np.save(tmp,x)
            tmp.replace(file)
            if offset%(block*4)==0:
                print(lang,offset+len(items),"/",len(rows),"s",round(time.perf_counter()-start,1),flush=True)
        print(lang,"complete",len(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,help="external directory for Tatoeba and QQP")
    p.add_argument("dest",type=Path,help="external cache")
    p.add_argument("--ids",type=Path,default=HERE/"ids")
    p.add_argument("--replay-ids",action="store_true",help="verify published ID/text checksums on an updated snapshot")
    p.add_argument("--select",action="store_true",help="rebuild selection on exact source files")
    p.add_argument("--model",type=Path,help="MiniLM folder to compute embeddings")
    p.add_argument("--languages",nargs="+",default=["rus","qqp","bel","deu","fra","eng"])
    args=p.parse_args()
    if args.select or args.replay_ids:
        ensure(args.root,args.replay_ids)
        (replay if args.replay_ids else select)(args.root,args.dest,args.ids)
    if args.model:
        encode(args.dest,args.ids,args.model,args.languages)
