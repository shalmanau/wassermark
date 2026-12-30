"""One marked span and its local context. No knowledge of a downstream message."""
from difflib import SequenceMatcher
import hashlib
from pathlib import Path
import re
import random

import sentencepiece as spm

WORD = re.compile(r"[а-яё]+(?:-[а-яё]+)*")
TOKEN = re.compile(r"\w+(?:-\w+)*|[^\s]")
BLOCK = set("не ни нет без или но никогда всегда только уже почти менее более раньше позже все никто все-то ли якобы будто чтобы нельзя возможно".split())


class Pieces:
    def __init__(self,path):
        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        self.begin,self.end=(self.sp.piece_to_id('▁<extra_id_'+str(i)+'>') for i in range(2))
        if min(self.begin,self.end)<=2 or self.begin==self.end:
            raise ValueError('missing task symbols')
        self.eos=self.sp.eos_id()

    def input(self,left,fragment,right):
        left,fragment,right=(self.sp.encode(z.strip()) for z in (left,fragment,right))
        return left[-20:]+[self.begin]+fragment+[self.end]+right[:20]+[self.eos]

    def target(self,text):
        return self.sp.encode(text.strip())+[self.eos]


def examples(s,t,rng):
    a,b=(TOKEN.findall(z) for z in (s,t))
    if not (5<=len(a)<=60 and 5<=len(b)<=60):return
    ac,bc=[[w.lower().replace("ё","е") for w in seq] for seq in (a,b)]
    edits=[]
    unchanged=[]
    for op,i,j,k,l in SequenceMatcher(None,ac,bc,autojunk=False).get_opcodes():
        if op=='equal':
            unchanged.extend(h for h in range(i,j) if len(ac[h])>=3 and WORD.fullmatch(a[h]))
        if op!='replace' or j-i>3 or l-k>3:continue
        if not (i==k==0 or i*k and ac[i-1]==bc[k-1]):continue
        if not (j==len(a) and l==len(b) or j<len(a) and l<len(b) and ac[j]==bc[l]):continue
        if any(not WORD.fullmatch(w) or w in BLOCK for w in ac[i:j]+bc[k:l]):continue
        if any(w[0].isupper() for w in a[max(1,i):j]+b[max(1,k):l]):continue
        if min(sum(map(len,ac[i:j])),sum(map(len,bc[k:l])))<3:continue
        edits.append((i,j,k,l))
    def item(words,i,j,tgt):
        return tuple(' '.join(tks) for tks in (words[max(0,i-12):i],words[i:j],words[j:j+12],tgt))
    rng.shuffle(edits)
    for i,j,k,l in edits[:2]:
        yield item(ac,i,j,bc[k:l])
        yield item(bc,k,l,ac[i:j])
    if unchanged and (edits or rng.random()<.25):
        i=rng.choice(unchanged)
        yield item(ac,i,i+1,ac[i:i+1])


def corpus(source,sp,target,seed):
    import pyarrow.parquet as pq
    rng=random.Random(seed)
    train,valid=[],[]
    seen=set()
    used=0
    for block in pq.ParquetFile(source).iter_batches(12000,columns=['original','ru','forward_entailment','backward_entailment','p_good']):
        for x,y,p,q,r in zip(*[c.to_pylist() for c in block.columns]):
            if r<.75 or min(p,q)<.75:continue
            val=int.from_bytes(hashlib.blake2s(x.encode(),digest_size=2).digest(),'little')%36==0
            bank=valid if val else train
            if len(bank)>=(2048 if val else target):continue
            used+=1
            for record in examples(x,y,rng):
                if record in seen:continue
                seen.add(record)
                a=sp.input(*record[:3])
                b=sp.target(record[3])
                if len(a)>60 or len(b)>12 or 2 in a+b:continue
                bank.append((a,b,record[1]==record[3]))
        if len(train)>=target and len(valid)>=min(1024,target//48):break
    print('examples',len(train),len(valid),'sources',used,'copy',sum(r[2] for r in train),flush=True)
    rng.shuffle(train)
    rng.shuffle(valid)
    return train[:target],valid[:2048]
