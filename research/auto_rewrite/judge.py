"""S24a. Filter entire alternatives before any use of a code or payload."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import math
from pathlib import Path
import re
import time

import numpy as np

from research.rewriting.evaluate import distance
from wassermark.sentence_payload import BOUNDARY
from wassermark.wordcode import words
from .drafts import HERE,dump,fingerprint,load

FROZEN = frozenset(("no none never not neither nor without nobody nothing nowhere few rarely hardly "
                    "sometimes usually always often only must can could may might should would shall "
                    "will cannot possible possibly typically generally unlikely likely possibly unlikely").split())
NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)*%?")
WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
TAIL = re.compile(r"(?:[!?…]|(?<!\d)\.|\.(?!\d))+$")
BIT = (0,4,8,16)


def protected(text):
    tokens = WORD.findall(text.replace("’","'"))
    special = [t.casefold() for t in tokens if t.casefold() in FROZEN or t.lower().endswith("n't")]
    capital = [t for j,t in enumerate(tokens) if any(c.isupper() for c in t[(not j):])]
    return NUMBER.findall(text),Counter(special),Counter(capital)


def lexical(slot,s):
    if not s["complete"]:
        return None,"cut"
    source = slot["body"]
    body = TAIL.sub("",s["text"].strip()).strip()
    if not body or BOUNDARY.search(body) or not words(body):
        return None,"boundary"
    if body[-1] in ",;:" or body.count("(")!=body.count(")") or re.search(r"\s+[,;:]",body):
        return None,"surface"
    if protected(source)!=protected(body):
        return None,"anchors"
    x,y = words(source),words(body)
    if not .70<=len(y)/len(x)<=1.35:
        return None,"length"
    edit = distance(x,y)
    if edit/len(x)>.55:
        return None,"distance"
    return dict(body=body,edit=edit),None


def alternatives(slot):
    seen = {tuple(words(slot["body"]))}
    viable = []
    issues = Counter()
    for i,generated in enumerate(slot["generated"]):
        y = tuple(words(generated["text"]))
        if y in seen:
            issues["repeat"] += 1
            continue
        seen.add(y)
        opt,issue = lexical(slot,generated)
        if issue:
            issues[issue] += 1
        else:
            viable.append(dict(sample=i,**opt))
    assert len(viable)+sum(issues.values())==len(slot["generated"])
    slot["issues"] = dict(issues)
    slot["eligible"] = viable


class Judge:
    def __init__(self,root):
        from tokenizers import Tokenizer
        import onnxruntime as rt
        manifest = load(HERE/"nli.json")
        name = "onnx/model_quint8_avx2.onnx"
        for file in ("tokenizer.json","config.json",name):
            if fingerprint(root/file)!=manifest["files"][file]:
                raise ValueError(f"{file} differs from pinned NLI files")
        config = load(root/"config.json")
        if config["label2id"]!={"contradiction":0,"entailment":1,"neutral":2}:
            raise ValueError("unexpected label order")
        o = rt.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        self.model = rt.InferenceSession(str(root/name),o,providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(root/"tokenizer.json"))
        self.tok.enable_padding(pad_id=config["pad_token_id"],pad_token="[PAD]")

    def scores(self,batch):
        tok = self.tok.encode_batch(batch)
        x = np.asarray([t.ids for t in tok],dtype=np.int64)
        if x.shape[1]>512:
            raise ValueError("pair too long")
        mask = np.asarray([t.attention_mask for t in tok],dtype=np.int64)
        raw, = self.model.run(["logits"],{"input_ids":x,"attention_mask":mask})
        v = np.exp(raw.astype(np.float64)-np.max(raw,axis=1,keepdims=True))
        return v/np.sum(v,axis=1,keepdims=True)

    def label(self,documents):
        pairs = []
        for doc in documents:
            for slot in doc["slots"]:
                alternatives(slot)
                mark = slot["terminator"]
                for option in slot["eligible"]:
                    x,y = slot["body"]+mark,option["body"]+mark
                    pairs.append((x,y,option))
        for i in range(0,len(pairs),8):
            group = pairs[i:i+8]
            data = [z for x,y,_ in group for z in ((x,y),(y,x))]
            arr = self.scores(data).reshape(len(group),2,3)
            for (_,_,opt),row in zip(group,arr,strict=True):
                ent = float(np.min(row[:,1]))
                contra = float(np.max(row[:,0]))
                opt.update(entail=ent,contra=contra,keep=ent>=.85 and contra<=.05)
        return len(pairs)


def widths(n,alpha):
    d = math.ceil(math.log2((1+31*n)/alpha))
    return {b:d+2+b if d+2+b<=n*5 else None for b in BIT}


def availability(k):
    n = len(k)
    total = sum(math.log2(a) for a in k)
    typical = sum(math.log2(32*(1-(31/32)**a)) for a in k)
    upper = {}
    for alpha in (.001,.01):
        upper[alpha] = {}
        for b,w in widths(n,alpha).items():
            upper[alpha][b] = dict(width=w,raw=0 if w is None else min(1.,2**(total-w)),
                                   limit=0 if w is None else min(1.,2**(typical-w)))
    return dict(counts=k,log2=total,effective_log2=typical,upper=upper)


def summarize(docs,stage):
    report = []
    for doc in docs:
        n = len(doc["slots"])
        kept = [1+sum(opt["keep"] for opt in slot["eligible"]) for slot in doc["slots"]]
        lexical_only = [1+len(slot["eligible"]) for slot in doc["slots"]]
        per = dict(original=[1]*n,pair=[min(2,c) for c in kept],lexical=lexical_only,full=kept)
        values = {k:availability(v) for k,v in per.items()}
        record = dict(id=doc["id"],model=doc["model"],source=doc["source"],n=n,
                      attempted=sum(len(s["generated"]) for s in doc["slots"]),methods=values)
        report.append(record)
        print(doc["id"],n,kept,round(values["lexical"]["log2"],2),round(values["full"]["log2"],2),
              {b:round(val["limit"],4) for b,val in values["full"]["upper"][.001].items()},flush=True)
    threshold = .1 if stage=="pilot" else .5
    b = 0 if stage=="pilot" else 8
    above = sum(r["methods"]["full"]["upper"][.001][b]["limit"]>=threshold for r in report)
    required = 1 if stage=="pilot" else 4
    return {"stage":stage,"above":above,"needed":required,"continue":above>=required,"rows":report}


def run(stage,model,folder):
    start,cpu = time.monotonic(),time.process_time()
    src = load(folder/f"{stage}_paws.json")
    docs = src["documents"]
    pairs = Judge(model).label(docs)
    info = dict(editor_cpu_s=src["cpu_s"],editor_wall_s=src["wall_s"],pairs=pairs,
                nli_cpu_s=time.process_time()-cpu,nli_wall_s=time.monotonic()-start,
                nli_versions={p:importlib.metadata.version(p) for p in ("onnxruntime","tokenizers")})
    dump(folder/f"{stage}_scored.json",dict(**info,documents=docs))
    if stage=="rest":
        docs = load(folder/"pilot_scored.json")["documents"]+docs
    summary = summarize(docs,stage)
    if stage=="pilot" and (src["cpu_s"]+info["nli_cpu_s"])>1200:
        summary["continue"] = False
        summary["stop"] = "cpu"
    print(info,summary["continue"],flush=True)
    dump(folder/f"{stage}_summary.json",dict(**summary,**info))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("pilot","rest"))
    p.add_argument("model",type=Path)
    p.add_argument("folder",type=Path)
    run(**vars(p.parse_args()))
