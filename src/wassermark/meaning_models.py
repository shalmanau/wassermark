"""Local CPU models for the writer. The reader never imports this module.

The T5 model supplies two conditional scores. A small frozen BERT backbone
with different trained heads ranks permutations and lexical choices. Exact
model specifications and experiments are under research/meaning_*.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import time

from .meaning_text import Edit, WORD_RE
KEEP = {'ADJF','ADVB','VERB','INFN','ADJS','NOUN','GRND','PRTF','PRTS','COMP'}
PROTECT = frozenset('Name Surn Patr Geox Orgn UNKN Erro Abbr Init Slng Infr Arch Trad Prdx Apro Anum Poss Ques Dmns Prnt Coll V-be Af-p'.split())
RUS = re.compile(r"[а-яё]{3,}")


def norm(word):
    return word.casefold().replace("ё","е")


WORD = re.compile(r"[а-яё]{3,}",re.I)

class Graph:
    def __init__(self,path):
        import pymorphy3
        self.m = pymorphy3.MorphAnalyzer()
        self.graph = defaultdict(list)
        for row in json.loads(Path(path).read_bytes()):
            x,y = row['a'],row['b']
            self.graph[x].append((y,row))
            self.graph[y].append((x,row))
        self.parse=lru_cache(maxsize=24000)(self.m.parse)

    def form(self, tag, base):
        features = ('case','number','gender','tense','person','mood')
        req = {getattr(tag,k) for k in features if getattr(tag,k) is not None}
        if tag.case=='accs' and tag.animacy:
            req.add(tag.animacy)
        for other in self.parse(base):
            if (norm(other.normal_form)!=base or other.tag.grammemes & PROTECT or
                    other.tag.POS!= {'VERB':'INFN','ADJS':'ADJF','PRTF':'INFN',
                                     'PRTS':'INFN','GRND':'INFN'}.get(tag.POS,tag.POS)):
                continue
            if (other.tag.aspect!=tag.aspect or
                    tag.transitivity and tag.transitivity!=other.tag.transitivity):
                continue
            if tag.POS=='NOUN' and (tag.gender!=other.tag.gender or tag.animacy!=other.tag.animacy):
                continue
            if tag.POS in ('GRND','PRTF','PRTS','ADJS'):
                req.add(tag.POS)
            q = other.inflect(req) if req else other
            if q and q.tag.POS==tag.POS and all(getattr(tag,k)==getattr(q.tag,k) for k in features):
                return q.word
        return None

    def edits(self,s,limit=5):
        allowed = True
        barriers = re.compile(r'[«»“”"\[\]()]')
        offset = 0
        for match in WORD_RE.finditer(s):
            w = match.group()
            for b in barriers.findall(s[offset:match.start()]):
                allowed = b in '»”)]' or (b=='"' and not allowed)
            offset = match.end()
            if (not allowed or not WORD.fullmatch(w) or w[:1].isupper() and match.start()
                or w.isupper() or any(c in '-'+'‐–' for c in s[max(0,match.start()-1):match.start()]+s[match.end():match.end()+1])):
                continue
            x = self.parse(norm(w))[0]
            key = norm(x.normal_form)
            if (x.tag.POS not in KEEP or x.tag.grammemes & PROTECT or x.score<.36
                    or x.tag.animacy == "anim" or x.tag.POS in ("COMP","GRND","PRTS","PRTF")
                    or x.tag.POS=="NOUN" and len(w)<5):
                continue
            options = []
            for alt,r in self.graph.get(key,()):
                if alt.startswith('не')!=key.startswith('не'):continue
                if key.endswith(('ся','сь'))!=alt.endswith(('ся','сь')):continue
                y = self.form(x.tag,alt)
                if not y or not self.m.word_is_known(y) or norm(y)==norm(w) or min(len(y),len(w))<3:
                    continue
                conf = (r['shared']+r['syn']*.45+min(1,r['n']/30)*.5+r['q']+r['high']/r['n']*.6)
                if w[0].isupper():y=y.capitalize()
                options.append((Edit(match.start(),match.end(),y,5-conf*.8,'lex'),r))
            yield from sorted(options,key=lambda z:z[0].cost)[:limit]


import torch
from torch import nn
from transformers import BertModel,BertTokenizerFast


class Ranker(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.bert = BertModel.from_pretrained(base,add_pooling_layer=False,
                local_files_only=True,use_safetensors=True,trust_remote_code=False)
        self.bert.embeddings.requires_grad_(False)
        dim=self.bert.config.hidden_size
        self.classifier=nn.Sequential(nn.LayerNorm(2*dim),nn.Linear(2*dim,192),nn.GELU(),
                                      nn.Dropout(.10),nn.Linear(192,2))

    def forward(self,ids,mask,area,head):
        x=self.bert(input_ids=ids,attention_mask=mask,token_type_ids=area).last_hidden_state
        weights=area.unsqueeze(-1).float()
        y=(x*weights).sum(dim=1)/weights.sum(dim=1).clamp(min=1)
        features=torch.cat([x[:,0],y],-1)
        return self.classifier(features).gather(1,head[:,None]).squeeze(1).float()

    def restore(self,path):
        from safetensors.torch import load_file
        data=load_file(str(path))
        names={n for n,p in self.named_parameters() if p.requires_grad}
        if set(data)!=names:
            raise ValueError('incompatible ranking model')
        self.load_state_dict(data,strict=False)


def tokenizer(base):
    return BertTokenizerFast.from_pretrained(base,local_files_only=True,trust_remote_code=False)


def batch(tok,records,device):
    views = [(s,a,b,k) for s,t,a,b,c,d,k in records]+[(t,c,d,k) for s,t,a,b,c,d,k in records]
    enc=tok([r[0] for r in views],return_offsets_mapping=True,return_token_type_ids=False,
            padding=True,truncation=False,return_tensors="pt")
    spans=enc["offset_mapping"]
    pos=torch.tensor([v[1:] for v in views],dtype=torch.long)
    area=((spans[:,:,0]<pos[:,1:2])&(spans[:,:,1]>pos[:,0:1])).long()
    if not area.sum(dim=1).min():
        raise ValueError('empty focus')
    return tuple(x.to(device) for x in (enc.input_ids,enc.attention_mask,area,pos[:,2]))


def focus(s,t,head):
    a,b=list(re.finditer(r"\w+",s)),list(re.finditer(r"\w+",t))
    if not a or not b:return (s,t,0,len(s),0,len(t),head)
    k,j=0,0
    while k+1<min(len(a),len(b)) and a[k].group().lower()==b[k].group().lower():
        k+=1
    while k+j+1<min(len(a),len(b)) and a[-1-j].group().lower()==b[-1-j].group().lower():
        j+=1
    return (s,t,a[k].start(),a[-1-j].end(),b[k].start(),b[-1-j].end(),head)



TOKEN = re.compile(r"\w+(?:-\w+)*|[^\s]")

def context(s,begin,end,alt):
    def tokens(text):
        return [w.lower().replace("ё","е") for w in TOKEN.findall(text)]
    return (' '.join(tokens(s[:begin])[-10:]),' '.join(tokens(s[begin:end])),
            ' '.join(tokens(s[end:])[:10]),' '.join(tokens(alt)))
def transfer_batch(tok,records,device):
    texts=[' '.join([l,u,r]).strip() for l,u,r,v in records]
    options=[v for l,u,r,v in records]
    spans=[(len(l)+(1 if l else 0),len(l)+(1 if l else 0)+len(u)) for l,u,r,v in records]
    z=tok(texts,options,return_offsets_mapping=True,return_token_type_ids=True,
          padding=True,truncation=False,return_tensors="pt")
    x=z['offset_mapping']
    pos=torch.tensor(spans,dtype=torch.long)
    area=(((x[:,:,0]<pos[:,1:2])&(x[:,:,1]>pos[:,0:1]))|(z.token_type_ids==1)).long()
    head=torch.tensor([int(len(u.split())+len(v.split())>2) for l,u,r,v in records])
    return tuple(v.to(device) for v in (z.input_ids,z.attention_mask,area,head))


class Models:
    def __init__(self, path:Path, threads=2):
        import ctranslate2
        from sentencepiece import SentencePieceProcessor
        torch.set_num_threads(threads)
        self.graph = Graph(path/'graph.json')
        self.piece=SentencePieceProcessor(model_file=str(path/'spiece.model'))
        self.t5=ctranslate2.Translator(str(path/'rut5-ct2'),compute_type='int8',
                                       device='cpu',intra_threads=threads)
        self.ranker=Ranker(path/'tiny2')
        self.ranker.restore(path/'rank.safetensors')
        self.ranker.eval()
        self.tok=tokenizer(path/'tiny2')
        self.transfer = None
        if (path/'transfer.safetensors').is_file():
            self.transfer=Ranker(path/'tiny2')
            self.transfer.restore(path/'transfer.safetensors')
            self.transfer.eval()

    @torch.inference_mode()
    def compare(self, edits, deadline=float('inf')):
        items=sorted(edits,key=lambda r:len(r.s))
        for i in range(0,len(items),20):
            if time.monotonic()>=deadline:
                break
            block=items[i:i+20]
            inputs=[focus(r.s,r.t,int(r.mode=='lex')) for r in block]
            a,b=self.ranker(*batch(self.tok,inputs,'cpu')).chunk(2)
            for rec,score in zip(block,(b-a).tolist(),strict=True):
                rec.fluency=score
            if self.transfer is None:continue
            local=[r for r in block if r.mode=='lex']
            if not local:continue
            xs=[]
            for r in local:
                begin=r.edit.start-r.offset
                end=r.edit.end-r.offset
                xs.append(context(r.s,begin,end,r.edit.text))
                xs.append(context(r.t,begin,begin+len(r.edit.text),r.s[begin:end]))
            z=self.transfer(*transfer_batch(self.tok,xs,'cpu')).view(-1,2).tolist()
            for r,(a,b) in zip(local,z,strict=True):
                r.align=min(a,b)
                r.alignment=(a+b)/2

    def conditional(self, edits, deadline=float('inf')):
        """Score the original, edit and reverse, caching only within a request."""
        samples = {}
        cache = {}
        def encode(t):
            if t not in samples:
                samples[t]=self.piece.encode(t,out_type=str)
            return samples[t]
        items=sorted(edits,key=lambda r:len(r.s))
        for i in range(0,len(items),6):
            if time.monotonic()>=deadline:
                break
            block=items[i:i+6]
            need={}
            for r in block:
                for pair in ((r.s,r.s),(r.s,r.t),(r.t,r.s)):
                    if pair not in cache:need[pair]=None
            x,y=[],[]
            for s,t in need:
                x.append(encode(s)+['</s>'])
                y.append(encode(t))
            if x:
                scores=self.t5.score_batch(x,y,max_input_length=0)
                for pair,result,t in zip(need,scores,y,strict=True):
                    if result.tokens!=t+['</s>']:
                        raise RuntimeError('invalid score boundaries')
                    cache[pair]=sum(result.log_probs)
            for r in block:
                orig=cache[r.s,r.s]
                r.direct=cache[r.s,r.t]-orig
                r.reverse=cache[r.t,r.s]-orig
