"""S78-B: constrained one-word hypotheses and reciprocal teacher forcing.

This writer has no access to judge files, NLI, a key or a decoding objective.
Only the marked position and the original sentence enter model calls.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import re
import resource
from time import perf_counter

import numpy as np

from .audit import sample
from .batch import LETTERS, WORD
from .source import HERE, read, save, checksum

BEAM, MAX_PIECES = 8, 6


def normalize(word):
    return word.casefold().replace("ё","е")


@dataclass(frozen=True)
class Site:
    doc: str
    sentence: int
    start: int
    stop: int
    src: str

    @property
    def old(self):
        return self.src[self.start:self.stop]

    def render(self,word):
        if not WORD.fullmatch(word):
            raise ValueError("Not a single word")
        return self.src[:self.start]+word+self.src[self.stop:]


def sites(folder):
    rows = read(folder/"pairs.json")
    docs = read(folder/"docs.json")
    if checksum(folder/"pairs.json")!=read(folder/"cost.json")["nli_sha"]:
        raise ValueError("Pair order changed")
    by_doc={d["doc"]:d["sentences"] for d in docs}
    for record in sample(rows,docs,[True]*len(rows)):
        row=rows[record["pair_ids"]["P"]]
        start,=row["locations"]
        src=by_doc[row["doc"]][row["sentence"]]
        m=LETTERS.match(src,start)
        if not m or row["src"]!=src:
            raise ValueError("Cannot recover original source site")
        yield Site(row["doc"],row["sentence"],start,m.end(),src)


def path_score(xx,xy,yx,yy):
    """Keep row and column nuisance offsets out of the crossed matching score."""
    return float((xy-xx)+(yx-yy))


def choose(variants):
    if not variants:
        return dict.fromkeys(("L","F","J","JT"))
    best={k:min(range(len(variants)),key=lambda i:(-variants[i][k],variants[i]["word"]))
          for k in ("L","F","J")}
    j=variants[best["J"]]
    best["JT"]=best["J"] if min(j["xy"]-j["xx"],j["yx"]-j["yy"])>=-math.log(20) else None
    return best


def masks(seqs):
    import torch
    max_len=max(map(len,seqs))
    lengths=torch.tensor([len(s) for s in seqs])
    pad=torch.tensor([list(s)+[0]*(max_len-len(s)) for s in seqs])
    attend=(torch.arange(max_len)[None,:]<lengths[:,None]).long()
    return pad,attend


def forced_input(labels):
    import torch
    return torch.cat((torch.zeros_like(labels[:,:1]),labels[:,:-1]),dim=1)


class Whole:
    def __init__(self, models):
        import torch
        import transformers
        from research.rewriting.generate import Paraphraser
        from research.rewriting.weights import MANIFEST
        torch.set_num_threads(1)
        if transformers.__version__!="4.57.6":
            raise ValueError("Changed transformers version")
        path=Path(models)/"ru-t5"
        manifest=read(MANIFEST)["ru-t5"]
        if manifest["revision"]!="9577830daa0775b14330b110a30376f5988ecd4f":
            raise ValueError("Changed model revision")
        for name, info in manifest["files"].items():
            if checksum(path/name)!=info["sha256"]:
                raise ValueError(f"Unverified model file {name}")
        net=Paraphraser(path,"ru")
        self.tok,self.net=net.tok,net.model
        if self.net.config.tie_word_embeddings or self.net.config.decoder_start_token_id!=0:
            raise ValueError("Unsupported head or decoding conventions")
        self.pieces=[self.tok.sp_model.id_to_piece(i) for i in range(len(self.tok.sp_model))]
        self.start=[i for i,t in enumerate(self.pieces) if re.fullmatch("▁[а-яё]*",t)]
        self.inner=[i for i,t in enumerate(self.pieces) if re.fullmatch("[а-яё]+",t)]

    def ids(self,text):
        return tuple(self.tok.encode(text,add_special_tokens=False))

    def split(self,site):
        full=self.ids(site.src)
        p,w=self.ids(site.src[:site.start].rstrip()),self.ids(site.old)
        if not w or p+w!=full[:len(p)+len(w)] or len(full)>=256:
            return None
        return p,w,full[len(p)+len(w):]+(self.tok.eos_token_id,)

    def decode(self,tokens):
        return "".join(self.pieces[t] for t in tokens).lstrip("▁")

    def options(self,site,p,w,r,enc):
        import torch
        cache=None
        paths=[()]
        sums=np.array([0.])
        data=torch.tensor([[0,*p]])
        found={}
        for depth in range(MAX_PIECES+1):
            decoded=self.net.decoder(input_ids=data,encoder_hidden_states=enc.expand(len(paths),-1,-1),
                                    use_cache=True,past_key_values=cache)
            cache=decoded.past_key_values
            logits=self.net.lm_head(decoded.last_hidden_state[:,-1]).float()
            logp=logits.log_softmax(-1).cpu().numpy()
            if depth:
                for i,t in enumerate(paths):
                    word=self.decode(t)
                    if not WORD.fullmatch(word) or normalize(word)==normalize(site.old):
                        continue
                    if self.ids(site.render(word))+(self.tok.eos_token_id,)!=p+t+r:
                        continue
                    key=normalize(word)
                    val=(-float(sums[i]+logp[i,r[0]]),word,t)
                    if key not in found or val<found[key]:
                        found[key]=val
            if depth==MAX_PIECES:
                break
            pool=self.start if depth==0 else self.inner
            costs=logp[:,pool]+sums[:,None]
            cutoff=np.partition(costs.ravel(),-BEAM)[-BEAM]
            next_paths=[]
            for row,col in zip(*np.where(costs>=cutoff)):
                path=paths[row]+(pool[col],)
                next_paths.append((-float(costs[row,col]),self.decode(path),path,int(row)))
            keep=sorted(next_paths)[:BEAM]
            paths=[rec[2] for rec in keep]
            sums=np.array([-rec[0] for rec in keep])
            data=torch.tensor([[q[-1]] for q in paths])
            cache.reorder_cache(torch.tensor([z[3] for z in keep]))
        return sorted(found.values())[:BEAM]

    def cross(self,p,word_pieces,r):
        """One encoding per distinct input. Reuse it for all required directions."""
        import torch
        seqs=[p+v+r for v in word_pieces]
        if max(map(len,seqs))>264:
            raise ValueError("Unexpected token budget")
        tokens,attn=masks(seqs)
        enc=self.net.encoder(input_ids=tokens,attention_mask=attn).last_hidden_state
        pairs=[(0,0)]
        for idx in range(1,len(seqs)):
            pairs.extend(((0,idx),(idx,0),(idx,idx)))
        table={}
        for start in range(0,len(pairs),6):
            sub=pairs[start:start+6]
            a,b=map(list,zip(*sub))
            hidden=self.net.decoder(input_ids=forced_input(tokens[b]),attention_mask=attn[b],
                            encoder_hidden_states=enc[a],encoder_attention_mask=attn[a],
                            use_cache=False).last_hidden_state
            mask=attn[b].bool()
            mask[:,:len(p)]=False
            target=tokens[b][mask]
            selected=hidden[mask]
            values=[]
            for u in range(0,len(selected),48):
                prev=selected[u:u+48]
                logits=self.net.lm_head(prev).float()
                values.append(-torch.nn.functional.cross_entropy(logits,target[u:u+48],reduction="none"))
            losses=torch.cat(values).double()
            offset=0
            for src,dst in sub:
                size=len(word_pieces[dst])+len(r)
                span=losses[offset:offset+size]
                table[src,dst]=(span.sum().item(),span[:len(word_pieces[dst])+1].sum().item())
                offset+=size
            if offset!=len(losses):
                raise ValueError("Label alignment failed")
        return table

    def process(self,site):
        import torch
        parts=self.split(site)
        if not parts:
            return "alignment",[],0.
        p,w,r=parts
        inp=torch.tensor([list(p+w+r)])
        enc=self.net.encoder(input_ids=inp).last_hidden_state
        options=self.options(site,p,w,r,enc)
        if not options:
            return "none",[],0.
        spans=[w]+[q[2] for q in options]
        cross=self.cross(p,spans,r)
        out=[]
        gap=0.
        for i,(neg_l,word,ids) in enumerate(options,1):
            xx,xy,yx,yy=[cross[q][0] for q in ((0,0),(0,i),(i,0),(i,i))]
            delta=abs(cross[0,i][1]+neg_l)
            if delta>0.005:
                raise ValueError("Cached and direct teacher forcing disagree")
            gap=max(gap,delta)
            out.append(dict(word=word,bpe=len(ids),L=-neg_l,F=xy,J=path_score(xx,xy,yx,yy),
                            xx=xx,xy=xy,yx=yx,yy=yy))
        return "ok",out,gap


def run(models,folder):
    import torch
    tasks=list(sites(folder))
    if len(tasks)!=32:
        raise ValueError("Wrong screen")
    dst=folder/"whole"
    if (dst/"run.json").exists():
        raise ValueError("Output already present")
    start=perf_counter()
    scorer=Whole(models)
    stats=dict(load_s=perf_counter()-start,source=checksum(folder/"pairs.json"),
               implementation=checksum(Path(__file__)),threads=1,torch=torch.__version__)
    print("ready",stats["load_s"],flush=True)
    records=[]
    with torch.inference_mode():
        for i,site in enumerate(tasks):
            beginning=perf_counter()
            filename=dst/f"{i:02d}.json"
            if filename.exists():
                result=read(filename)
                if (result["site"]!=vars(site) or result["implementation"]!=stats["implementation"]
                        or result["source"]!=stats["source"]):
                    raise ValueError("Incompatible checkpoint")
            else:
                status,options,delta=scorer.process(site)
                result=dict(implementation=stats["implementation"],source=stats["source"],site=vars(site),
                            status=status,variants=options,choice=choose(options),max_delta=delta,
                            seconds=perf_counter()-beginning,
                            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
                save(filename,result)
            print(i,site.doc,result["status"],len(result["variants"]),round(result["seconds"],2),
                  result["rss_kib"],flush=True)
            records.append(result)
    stats["generation_s"]=sum(r["seconds"] for r in records)
    stats["peak_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    stats["max_delta"]=max(r["max_delta"] for r in records)
    save(dst/"run.json",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    if args.folder.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Keep texts outside the repository")
    run(args.models,args.folder)
