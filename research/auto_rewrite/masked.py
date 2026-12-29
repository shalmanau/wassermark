"""S24b. Enumerate local sentence edits before drawing any payload or key."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path
import re
import time
from zipfile import ZipFile

import numpy as np

from .drafts import HERE,load,fingerprint,dump,spans
from .internal import compact,material
from .judge import FROZEN,availability
from wassermark.wordcode import words


STOP = FROZEN | set("""
the an a of in by and or for but so these this those that then therefore hence as thus by via
there here have had has be are was is were been being able all some most many much every each
any one two three four five six seven eight nine ten zero once twice double less more
least last first second third both other another former latter yet too also such very
with about after before behind above below over under through near far past into
against next within from among down across beyond out until while when where what why how
their its our yours her his then than them they own he she who whom whose which person
someone anything everything others everyone if though because since enough size
made does doing did been directly indirectly either else even now still again back
between around whether along almost largely partly approximately
""".split())
WORD = re.compile(r"[A-Za-z]+")
FORM = re.compile("Ġ([a-z]{3,})")


def word_pairs(path):
    pairs = set()
    for line in path.read_text().splitlines():
        p = line.strip().lower().split()
        if len(p)==2:
            pairs.update((tuple(p),tuple(p[::-1])))
    return pairs


class Lexicon:
    def __init__(self,path):
        constraints = path/"linguistic_constraints"
        self.synonyms = word_pairs(constraints/"ppdb_synonyms.txt")
        self.antonyms = set()
        for source in ("ppdb_antonyms.txt","wordnet_antonyms.txt"):
            self.antonyms |= word_pairs(constraints/source)
        self.vectors = {}
        with ZipFile(path/"word_vectors/counter-fitted-vectors.txt.zip") as z:
            with z.open("counter-fitted-vectors.txt") as f:
                for line in f:
                    word,values = line.strip().split(maxsplit=1)
                    x = np.fromstring(values,dtype=np.float32,sep=" ")
                    if len(x)!=300:
                        raise ValueError("unexpected lexical dimension")
                    self.vectors[word.decode()] = x/max(1e-8,np.linalg.norm(x))

    def compare(self,old,new):
        if (old,new) in self.antonyms:
            return None
        direct = (old,new) in self.synonyms
        sim = float(self.vectors[old] @ self.vectors[new]) if (
            old in self.vectors and new in self.vectors) else 0.
        if not direct and sim<.60:
            return None
        return direct,sim


@dataclass(frozen=True)
class Patch:
    loc: int
    start: int
    stop: int
    replacement: str
    price: float
    direct: bool


def compatible(old,new):
    if old==new or new in STOP:
        return False
    return all(old.endswith(s)==new.endswith(s) for s in ("ing","ed","ly","s"))


def locations(body):
    for i,m in enumerate(WORD.finditer(body)):
        w = m.group()
        if not w.islower() or len(w)<3 or w in STOP:
            continue
        if not m.start() or body[m.start()-1]!=" ":
            continue
        if m.end()<len(body) and body[m.end()] not in " ,;)?:.!":
            continue
        yield i,m.start(),m.end(),w


def produce(body,patches):
    result,pos = [],0
    for p in patches:
        result.extend((body[pos:p.start],p.replacement))
        pos = p.stop
    return "".join(result)+body[pos:]


def variants(body,patches):
    units = []
    for p in patches:
        units.append((p,))
    for a,b in combinations(patches,2):
        if b.loc>=a.loc+3 and a.replacement!=b.replacement:
            units.append((a,b))
    units.sort(key=lambda xs:(len(xs),sum(x.price for x in xs),
                              tuple((x.loc,x.replacement) for x in xs)))
    return [dict(body=produce(body,xs),edits=[p.__dict__ for p in xs]) for xs in units[:32]]


class Masked:
    def __init__(self,path):
        import onnxruntime as rt
        from tokenizers import Tokenizer
        for p,meta in load(HERE/"mask.json").items():
            if fingerprint(path/p)!=meta["sha256"]:
                raise ValueError("lexicon or model differs from manifest")
        self.lex = Lexicon(path)
        self.tok = Tokenizer.from_file(str(path/"tokenizer.json"))
        self.mask = self.tok.token_to_id("<mask>")
        opt = rt.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        self.model = rt.InferenceSession(str(path/"onnx/model_quantized.onnx"),opt,
                                         providers=["CPUExecutionProvider"])
        self.predict = {}
        for token,i in self.tok.get_vocab().items():
            match = FORM.fullmatch(token)
            if match:
                self.predict[i] = match[1]

    def _masked(self,items):
        for j in range(0,len(items),8):
            group = items[j:j+8]
            n = max(len(x[0]) for x in group)
            x = np.full((len(group),n),self.tok.token_to_id("<pad>"),dtype=np.int64)
            for i,(ids,_,_,_) in enumerate(group):
                x[i,:len(ids)] = ids
            logits, = self.model.run(["logits"],{"input_ids":x,
                "attention_mask":(x!=self.tok.token_to_id("<pad>")).astype(np.int64)})
            for i,(_,k,record,orig) in enumerate(group):
                v = logits[i,k].astype(np.float64)
                v = np.exp(v-v.max())
                v /= v.sum()
                yield record,v,float(v[orig]) if orig is not None else None

    def propose(self,slot):
        body = slot["body"]
        tokens = words(body)
        if not 3<=len(tokens)<=40:
            return []
        obs = self.tok.encode(body+slot["terminator"])
        starts = {a:k for k,(a,b) in enumerate(obs.offsets) if a!=b}
        ends = {b:k+1 for k,(a,b) in enumerate(obs.offsets) if a!=b}
        items = []
        for record in locations(body):
            _,a,b,_ = record
            if a not in starts or b not in ends:
                continue
            left,right = starts[a],ends[b]
            ids = obs.ids[:left]+[self.mask]+obs.ids[right:]
            orig = obs.ids[left] if right==left+1 else None
            if len(ids)<=512:
                items.append((ids,left,record,orig))
        options = []
        for (i,a,b,old),p,p0 in self._masked(items):
            good = []
            for v in np.argpartition(p,-128)[-128:]:
                if p[v]<.0005 or (p0 and p0>=.0001 and p0>500*p[v]):
                    continue
                new = self.predict.get(int(v))
                if not new or new in tokens or not compatible(old,new):
                    continue
                match = self.lex.compare(old,new)
                if match is None:
                    continue
                direct,sim = match
                cost = -math.log(p[v])-4*sim-int(direct)
                good.append(Patch(i,a,b,new,cost,direct))
            options.extend(sorted(good,key=lambda t:(t.price,t.replacement))[:3])
        return variants(body,options)


def generate(model,docs):
    start,cpu = time.monotonic(),time.process_time()
    engine = Masked(model)
    result = []
    for d in docs:
        row = dict(d,slots=spans(d["text"]))
        for s in row["slots"]:
            s["choices"] = engine.propose(s)
        result.append(row)
        print(d["id"],[len(s["choices"]) for s in row["slots"]],
              round(time.process_time()-cpu,1),flush=True)
    return result,dict(cpu=time.process_time()-cpu,wall=time.monotonic()-start)


def availability_table(docs,field="choices"):
    records = []
    for d in docs:
        methods = {}
        for name in ("direct","single","all"):
            k = []
            for s in d["slots"]:
                cand = s[field]
                if field=="eligible":
                    cand = [o for o in cand if o["keep"]]
                if name=="direct":
                    cand = [o for o in cand if all(p["direct"] for p in o["edits"])]
                if name=="single":
                    cand = [o for o in cand if len(o["edits"])==1]
                k.append(1+len(cand))
            methods[name] = availability(k)
        records.append(dict(id=d["id"],methods=methods))
    return records


def run(model,folder):
    docs = material(HERE/"internal.jsonl")
    proposed,t = generate(model,docs)
    compact(folder/"mask.jsonl",proposed)
    before = availability_table(proposed)
    above = sum(d["methods"]["all"]["upper"][.001][0]["limit"]>=.3 for d in before)
    print("gate",above,t)
    dump(folder/"mask-counts.json",dict(time=t,rows=before,above=above))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("folder",type=Path)
    run(**vars(p.parse_args()))
