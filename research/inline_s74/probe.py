"""Score a fixed candidate catalog with a local, pinned BERT masked-word head."""
from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
from math import sqrt
from pathlib import Path
import resource
from statistics import mean
from time import process_time

from research.phrase_s65.patches import sentences
from research.prose_model.trees import ATOM
from .catalog import load, save, ORIGIN
from .contexts import collect, get_corpus

FILES = {
    "config.json":"adee8b3e344bcb8379f44d0b3577c267d52881341e05d973c43e49974778dfff",
    "model.safetensors":"26ebb6db2a68593c54c74902d7a74f332da66297693f965cc9f1b0af4abf3894",
    "special_tokens_map.json":"303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "tokenizer.json":"45cc9f974145661db6bc020795839d1dc371adc19a9c78b910393209b4fe5efc",
    "tokenizer_config.json":"74aab51b71a8d116c035464df96c600770f9844696b8965e397b2b1649010686",
    "vocab.txt":"f056a69b097422652053bf87565c35543e5d81540ca4b7dddd28de4157a969e0"
}


class Probe:
    def __init__(self,path):
        for name,digest in FILES.items():
            with (path/name).open("rb") as stream:
                h = sha256()
                for part in iter(lambda:stream.read(1<<20),b""):
                    h.update(part)
                if h.hexdigest() != digest:
                    raise ValueError(f"unverified {name}")
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        from transformers import BertForMaskedLM, BertTokenizerFast
        self.torch = torch
        self.tokenizer = BertTokenizerFast.from_pretrained(path,local_files_only=True)
        self.model, info = BertForMaskedLM.from_pretrained(
            path, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
            raise ValueError("incomplete prediction head")
        self.model.eval()
        self.calls = self.masks = 0

    @lru_cache(maxsize=16384)
    def pieces(self,word):
        seq = self.tokenizer.encode(word,add_special_tokens=False)
        if not seq:
            raise ValueError("empty token")
        return tuple(seq)

    def inputs(self,words,i,probe=False):
        tok = self.tokenizer
        before = (tok.cls_token_id,) + sum((self.pieces(w) for w in words[:i]),())
        after = sum((self.pieces(w) for w in words[i+1:]),()) + (tok.sep_token_id,)
        if probe:
            yield before+(tok.mask_token_id,)+after,len(before),None
            return
        target = self.pieces(words[i])
        if tok.unk_token_id in target:
            raise ValueError("unknown target token")
        for j,t in enumerate(target):
            row = before+target[:j]+(tok.mask_token_id,)*(len(target)-j)+after
            yield row,len(before)+j,t

    def predict(self,rows):
        # Build vocabulary logits only at the queried subtoken of each row.
        torch = self.torch
        with torch.inference_mode():
            self.calls += 1
            self.masks += len(rows)
            width = max(len(row) for row,_,_ in rows)
            data = torch.tensor([list(row)+[self.tokenizer.pad_token_id]*(width-len(row))
                                 for row,_,_ in rows],dtype=torch.long)
            attention = torch.tensor([[1]*len(row)+[0]*(width-len(row)) for row,_,_ in rows])
            hidden = self.model.bert(input_ids=data,attention_mask=attention).last_hidden_state
            query = hidden[torch.arange(len(rows)),[i for _,i,_ in rows]]
            return torch.log_softmax(self.model.cls(query),dim=-1)

    def likelihoods(self,queries):
        total = [0.]*len(queries)
        queue = []
        def flush():
            mat = self.predict([row for _,row in queue])
            for j,(k,(_,_,target)) in enumerate(queue):
                total[k] += float(mat[j,target])
            queue.clear()
        for k,(words,i) in enumerate(queries):
            for row in self.inputs(words,i):
                queue.append((k,row))
                if len(queue)==24:
                    flush()
        if queue:
            flush()
        return total

    def distance(self,variants,indices):
        if not indices:
            return [1.]*len(variants)
        rows = [next(self.inputs(s,i,True)) for s in variants for i in indices]
        roots = self.predict(rows).mul(0.5).exp().reshape(len(variants),len(indices),-1)
        return (0.5*(roots-roots[:1]).square().sum(-1)).sqrt().max(-1).values.tolist()


def changed(words,i,new):
    return (*words[:i],new,*words[i+1:])


def measures(loss,cosine,drift,transfer):
    a = min(1.,max(0.,loss/8))
    b = min(1.,max(0.,(1-cosine)/2))
    d = .5 if transfer is None else min(1.,max(0.,transfer/12))
    return dict(A=round(a,7),B=round(b,7),D=round(d,7),E=round(drift,7))


def score(m,catalog,contexts):
    docs = {d["id"]:sentences(d["text"]) for d in load("source.json",ORIGIN)}
    cache = {}
    def external(x,y,pos):
        key = (x,y,pos)
        if key not in cache:
            examples = contexts.get(key,())
            queries = []
            for _,_,words,i,new in examples:
                queries.extend(((words,i),(changed(words,i,new),i)))
            ll = m.likelihoods(queries)
            cache[key] = [dict(line=j,word=i,gap=round(ll[2*k]-ll[2*k+1],6))
                          for k,(j,i,_,_,_) in enumerate(examples)]
        return cache[key]

    results = []
    for row in catalog:
        line = docs[row["doc"]][row["sentence"]].strip()
        words = tuple(t.group() for t in ATOM.finditer(line))
        i = row["position"]
        assert words[i]==row["original"]
        variants = [words]+[changed(words,i,c["word"]) for c in row["choices"]]
        ll = m.likelihoods([(v,i) for v in variants])
        dist = m.distance(variants,row["probes"])
        entries = []
        for j,c in enumerate(row["choices"],1):
            x, y = row["lemma"], c["lemma"]
            ab = external(x,y,row["pos"])
            ba = external(y,x,row["pos"])
            J = mean(e["gap"] for e in ab)+mean(e["gap"] for e in ba) if ab and ba else None
            entries.append(dict(word=c["word"],ll=round(ll[j],6),forward=ab,backward=ba,
                                **measures(ll[0]-ll[j],c["cosine"],dist[j],J)))
        results.append(dict(ll=round(ll[0],6),choices=entries))
    return results


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("out",type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--corpus",type=Path)
    g.add_argument("--download-ud",action="store_true")
    args = p.parse_args()
    start = process_time()
    table = load("catalog.json")
    contexts = collect(table,get_corpus(args.corpus))
    print("occurrences",sum(map(len,contexts.values())),"cpu",round(process_time()-start,2),flush=True)
    model = Probe(args.model)
    rows = score(model,table,contexts)
    save(args.out,rows)
    print("passes",model.calls,"queries",model.masks,"cpu",round(process_time()-start,2),
          "KiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
