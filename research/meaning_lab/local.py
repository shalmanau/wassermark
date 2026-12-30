"""S87/T. Short, in-context alternatives from a neural paraphraser."""
import argparse
from pathlib import Path
import json
from time import perf_counter
from functools import lru_cache
import re
import collections

import torch

from research.rewriting.generate import Paraphraser

WORD = re.compile(r"[а-яёА-ЯЁ]+")
FREQ = .003

class Local:
    def __init__(self, base, spans):
        import pymorphy3
        self.m = pymorphy3.MorphAnalyzer()
        self.freq = collections.defaultdict(list)
        for u,v,a,b,h,s in json.loads(spans.read_bytes()):
            if h>=2 and min(a,b)>=1 and s>=.65:
                self.freq[u].append((v,a+b))
                self.freq[v].append((u,a+b))
        pipe = Paraphraser(base / 'ru-t5', 'ru')
        self.tok, self.model = pipe.tok,pipe.model
        self.encode = lru_cache(maxsize=16384)(lambda s: tuple(self.tok.encode(s, add_special_tokens=False)))

    def tag(self, s):
        return self.m.parse(s)[0]

    def clean(self, a, b):
        if not WORD.fullmatch(a) or not WORD.fullmatch(b):return False
        x,y = self.tag(a), self.tag(b)
        if x.tag.POS not in ('ADJF','ADVB','VERB','INFN','ADJS','NOUN','GRND','PRTF','PRTS','COMP'):return False
        if x.tag.POS!=y.tag.POS or x.normal_form==y.normal_form:return False
        if {'Name','Geox','Patr','Surn','Orgn','Abbr','Init','UNKN','Infr','Slng'} & (x.tag.grammemes|y.tag.grammemes):return False
        if (x.tag.grammemes ^ y.tag.grammemes)-{'Qual','tran','intr','Subx'}:return False
        return True

    @torch.inference_mode()
    def logits(self, source, target):
        x = self.tok(source, padding=True, return_tensors='pt')
        y = self.tok(target, padding=True, return_tensors='pt')
        pred = self.model(input_ids=x.input_ids, attention_mask=x.attention_mask,
                          decoder_input_ids=self.model._shift_right(y.input_ids),
                          use_cache=False).logits
        return y.input_ids, pred.log_softmax(-1)

    def totals(self, x, y):
        ids, pred = self.logits(x,y)
        ll = pred.gather(2,ids.unsqueeze(-1)).squeeze(-1)
        return (ll*(ids!=self.tok.pad_token_id)).sum(1).tolist()

    def candidates(self, s):
        ids, pred = self.logits([s],[s])
        vals, indices = pred[0].topk(20)
        orig = ids[0].tolist()
        seen = set()
        for w in WORD.finditer(s):
            a = w.group()
            if len(a)<3 or a!=a.lower() or any(z in '‐‑-–' for z in s[max(0,w.start()-1):w.start()]+s[w.end():w.end()+1]):
                continue
            offset = len(self.encode(s[:w.start()]))
            pieces = self.encode(a)
            if tuple(orig[offset:offset+len(pieces)])!=pieces: continue
            probs = dict(zip(indices[offset].tolist(),vals[offset].exp().tolist()))
            options = {}
            for v,n in self.freq.get(a.replace('ё','е'),[])[:18]:
                if ' 'in v or not self.encode(v):continue
                if probs.get(self.encode(v)[0],0) >= .001:
                    options[v]=n
            for key,pr in probs.items():
                if pr < FREQ or key in pieces: continue
                v = self.tok.decode([key],skip_special_tokens=True).strip()
                if self.encode(v)==(key,) and v.islower():
                    options.setdefault(v,0)
            for v,f in options.items():
                if a==v or not self.clean(a,v):continue
                t=s[:w.start()]+v+s[w.end():]
                if t in seen:continue
                seen.add(t)
                yield dict(start=w.start(),a=a,b=v,src=f,p=round(probs[self.encode(v)[0]],4),alt=t)

    def run(self,s):
        rows = list(self.candidates(s))
        if not rows:return []
        ref = self.totals([s],[s])[0]
        for k in range(0,len(rows),8):
            batch=rows[k:k+8]
            x = [r['alt'] for r in batch]
            y = [s]*len(x)
            n = len(x)
            scores = self.totals(x+x+y,x+y+x)
            for i,r in enumerate(batch):
                r.update(fwd=round(scores[2*n+i]-ref,3),rev=round(scores[n+i]-scores[i],3))
        return rows

if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    for arg in ('models','spans','corpus','out'): cli.add_argument(arg,type=Path)
    opt = cli.parse_args()
    torch.set_num_threads(1)
    model = Local(opt.models,opt.spans)
    begin = perf_counter()
    with opt.out.open('w') as stream:
        for doc in json.loads(opt.corpus.read_bytes())[:6]:
            c=0
            start=perf_counter()
            for i,s in enumerate(doc['sentences']):
                rows = model.run(s)
                c+=len(rows)
                stream.write(json.dumps(dict(doc=doc['id'],i=i,s=s,rows=rows),ensure_ascii=False)+'\n')
                stream.flush()
            print(doc['id'],c,round(perf_counter()-start,2),round(perf_counter()-begin,2),flush=True)
