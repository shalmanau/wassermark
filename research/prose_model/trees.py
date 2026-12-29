"""Directed Russian syntax candidates for S56-M4, not a live-service endpoint.

All input-dependent caches belong to a single TreeEditor and one document.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product, islice
import re

from .syntax import _morph, upper, distance
from .combine import compose, PATTERNS
from wassermark.wordcode import words
from wassermark.prose_variants import collect

ATOM=re.compile(r"[а-яёА-ЯЁ]+(?:-[а-яёА-ЯЁ]+)*|[0-9]+|[^\s]")
SIMPLE=re.compile(r"[а-яёА-ЯЁ0-9 ,.!?\-]+")
SCOPE=re.compile(r"\b(?:лишь|только|уже|ни|не|всего|даже|именно|или|либо|бы|если|раньше|после того|"
                 r"подряд|между|пока|хотя|может|вместо|разве|прежде чем)\b",re.I)


@dataclass(frozen=True)
class Node:
    text:str
    lemma:str
    pos:str
    feats:str
    head:int
    rel:str

    @property
    def finite(self):
        return "VerbForm=Fin" in self.feats

    @property
    def nom(self):
        return "Case=Nom" in self.feats


def descendants(tree,index,skip=()):
    reach={index}
    while True:
        extra={i for i,n in enumerate(tree) if i not in skip and n.head in reach}
        if extra<=reach:
            return tuple(sorted(reach))
        reach.update(extra)


def contiguous(span):
    return span and span[-1]-span[0]+1==len(span)


def _run(tree,v):
    """Top-level arguments may move as intact adjacent subtrees in one clause."""
    blocks={v:(v,)}
    for j,n in enumerate(tree):
        if n.head!=v or n.rel not in ("nsubj","obj","iobj","advmod","obl"):
            continue
        if n.rel=="nsubj" and not n.nom:
            continue
        span=descendants(tree,j)
        if contiguous(span) and all(tree[i].pos!="PUNCT" and not tree[i].finite for i in span):
            blocks[j]=span
    connected={v}
    while True:
        left=min(blocks[j][0] for j in connected)
        right=max(blocks[j][-1] for j in connected)
        new={j for j,span in blocks.items() if span[0]==right+1 or span[-1]==left-1}
        if not new:
            break
        connected.update(new)
    return {i:blocks[i] for i in sorted(connected)}


def _clause_moves(tree,v):
    blocks=_run(tree,v)
    if not 2<=len(blocks)<=5:
        return None
    ids=tuple(i for key in blocks for i in blocks[key])
    if not contiguous(ids):
        return None
    # Keep focus adverbs and function-word compounds with their arguments.
    if any(SCOPE.search(tree[i].text) for i in ids):
        return None
    options=[]
    subjects=[j for j in blocks if tree[j].rel=="nsubj"]
    for perm in permutations(blocks):
        order=tuple(i for key in perm for i in blocks[key])
        moved=order!=ids
        inversion=any((s<v)!=(order.index(s)<order.index(v)) for s in subjects)
        late_pronoun=any(tree[s].pos=="PRON" and order.index(s)>order.index(v) for s in subjects)
        # Stylistic guard against constructions such as "чаще она оставалась".
        marked=any(perm.index(s)>0 and tree[s].pos=="PRON" and
                   tree[perm[perm.index(s)-1]].pos=="ADV" for s in subjects)
        options.append((order,not moved or not(inversion or late_pronoun or marked)))
    return ids[0],ids[-1]+1,options


def _nominal_moves(tree):
    for j,n in enumerate(tree):
        if n.pos!="NOUN" or n.rel not in ("nsubj","obj","obl"):
            continue
        group=(j,)+tuple(k for k,t in enumerate(tree) if t.head==j and t.rel=="conj")
        if not 2<=len(group)<=3 or tuple(sorted(group))!=group:
            continue
        case=lambda t: next((s for s in t.feats.split("|") if s.startswith("Case=")),None)
        if not case(n) or not all(tree[k].pos=="NOUN" and case(tree[k])==case(n) for k in group):
            continue
        chunks=[]
        for k in group:
            ids=descendants(tree,k,set(group)-{k})
            span=tuple(i for i in ids if tree[i].pos not in ("PUNCT","CCONJ"))
            if not contiguous(span) or any(tree[i].pos in ("PROPN","ADP","NUM","VERB") for i in span):
                break
            chunks.append(span)
        if len(chunks)!=len(group):
            continue
        separators=[tuple(range(u[-1]+1,w[0])) for u,w in zip(chunks[:-1],chunks[1:])]
        if not all([tree[k].text for k in sep] in ([","],["и"]) for sep in separators):
            continue
        if [tree[k].text for k in separators[-1]]!=["и"]:
            continue
        start,stop=chunks[0][0],chunks[-1][-1]+1
        for perm in permutations(chunks):
            if list(perm)==chunks:
                continue
            order=[]
            for item,sep in zip(perm,separators+[()],strict=True):
                order.extend(item)
                order.extend(sep)
            out=tuple(range(start))+tuple(order)+tuple(range(stop,len(tree)))
            if sorted(out)==list(range(len(tree))):
                yield out,True,group


def moves(tree):
    """Sources can be coordinated. Never reorder different predicates."""
    basic=tuple(range(len(tree)))
    yield basic,True,()
    yield from _nominal_moves(tree)
    chunks=[]
    for j,t in enumerate(tree):
        if t.pos=="VERB" and t.finite:
            block=_clause_moves(tree,j)
            if block and all(b<=block[0] or a>=block[1] for a,b,_ in chunks):
                chunks.append(block)
    for choices in product(*(block[2] for block in chunks)):
        ids=list(basic)
        for (start,stop,_),(order,_) in zip(chunks,choices,strict=True):
            ids[start:stop]=order
        if tuple(ids)!=basic:
            yield tuple(ids),all(ok for _,ok in choices),()


def render(tree,order):
    parts=[]
    for k,i in enumerate(order):
        t=tree[i]
        word=t.text
        if i==0 and k and t.pos!="PROPN":
            word=word[:1].lower()+word[1:]
        if k==0:
            word=upper(word)
        if t.pos=="PUNCT" and word in (",",".","!","?") and parts:
            parts[-1]+=word
        else:
            parts.append(word)
    return " ".join(parts)


def same_tree(old,new,order,group=()):
    """Map new token indices back to the original syntax, including punctuation."""
    if len(old)!=len(new) or sorted(order)!=list(range(len(old))):
        return False
    def up(j):
        return order[j] if j>=0 else -1
    leader=group[0] if group else None
    new_first=next((k for k in order if k in group),None)
    for i,was in enumerate(order):
        n,o=new[i],old[was]
        if (n.text.lower(),n.lemma,n.pos,n.feats)!=(o.text.lower(),o.lemma,o.pos,o.feats):
            return False
        head=up(n.head)
        if was in group:
            if was==new_first:
                if n.rel!=old[leader].rel or head!=old[leader].head:
                    return False
            elif n.rel!="conj" or head!=new_first:
                return False
        elif n.rel!=o.rel:
            return False
        elif o.head!=head and not(n.rel in ("cc","punct") and o.head in group and head in group):
            return False
    return True


def _named(word,tag):
    if not word.istitle():
        return False
    return any(tag in p.tag and "nomn" in p.tag for p in _morph().parse(word))


class TreeEditor:
    def __init__(self,parser):
        # SWIG Pipeline borrows the model. Keep its owning Python object alive.
        self.parser=parser
        self.pipe=parser.pipe
        self.cache={}
        self.attempted=0
        self.accepted=0
        self.truncated=0
        self.forms=0

    def parse(self,text):
        if text in self.cache:
            return self.cache[text]
        from ufal.udpipe import ProcessingError
        tokens=ATOM.findall(text)
        if len(tokens)>55:
            return ()
        err=ProcessingError()
        data=self.pipe.process(" ".join(tokens),err)
        if err.occurred():
            raise ArithmeticError("UDPipe could not parse one synthetic input")
        parsed=[]
        for line in data.splitlines():
            if line and not line.startswith("#"):
                row=line.split("\t")
                if not row[0].isdecimal() or int(row[0])!=len(parsed)+1:
                    return ()
                parsed.append(Node(row[1],row[2].casefold(),row[3],row[5],int(row[6])-1,row[7]))
        result=tuple(parsed)
        if tokens!=[n.text for n in result] or any(n.head>=len(tokens) for n in result):
            return ()
        self.cache[text]=result
        return result

    def names(self,sentences):
        indices={}
        for i,s in enumerate(sentences):
            if not SIMPLE.fullmatch(s):
                continue
            tree=self.parse(s)
            for x,y in zip(tree[:-1],tree[1:]):
                if (x.pos==y.pos=="PROPN" and x.nom and y.nom and
                    _named(x.text,"Name") and _named(y.text,"Surn")):
                    for part in (x.text,y.text):
                        key=x.text,y.text
                        indices.setdefault(part,{}).setdefault(key,i)
        return {part:next(iter(records.items())) for part,records in indices.items() if len(records)==1}

    def expand(self,text,names,index):
        yield text,0
        tree=self.parse(text)
        positions=list(ATOM.finditer(text))
        for i,n in enumerate(tree):
            if n.text not in names or n.pos!="PROPN" or n.rel!="nsubj" or not n.nom:
                continue
            if (i and tree[i-1].pos=="PROPN") or (i+1<len(tree) and tree[i+1].pos=="PROPN"):
                continue
            parts,first=names[n.text]
            if first>=index:
                continue
            for repl in (*parts," ".join(parts)):
                if repl==n.text:
                    continue
                new=text[:positions[i].start()]+repl+text[positions[i].end():]
                result=self.parse(new)
                group=result[i:i+len(repl.split())]
                if (len(group)==len(repl.split()) and all(x.nom and x.pos=="PROPN" for x in group)
                    and sum(x.rel=="nsubj" for x in group)==1):
                    yield new,int(" " in repl)

    def permutations(self,text):
        yield text,True
        if not SIMPLE.fullmatch(text) or PATTERNS.search(text) or SCOPE.search(text):
            return
        tree=self.parse(text)
        if not tree:
            return
        protected=[i for i,t in enumerate(tree) if t.pos=="PROPN" or t.text.isdigit() or t.finite]
        for j,(order,safe,group) in enumerate(moves(tree)):
            if j==0:
                continue
            if j>=256:
                self.truncated+=1
                break
            self.attempted+=1
            if [x for x in order if x in protected]!=protected:
                continue
            value=render(tree,order)
            if same_tree(tree,self.parse(value),order,group):
                self.accepted+=1
                yield value,safe

    def sets(self,source):
        sentences=re.split(r"(?<=[.!?])\s+",source.strip())
        names=self.names(sentences)
        grids={k:[] for k in ("D","N","W")}
        for i,s in enumerate(sentences):
            income=words(s)
            if not income:
                raise ValueError("unexpected wordless fragment")
            unique={k:{} for k in grids}
            for form,safe in self.permutations(s):
                named=self.expand(form,names,i) if SIMPLE.fullmatch(form) and not PATTERNS.search(form) else [(form,0)]
                for v,penalty in named:
                    if v!=form:
                        self.forms+=1
                    slots=collect(v) if not PATTERNS.search(v) else ()
                    for w in compose(v,slots):
                        seq=tuple(words(w))
                        if not seq or re.findall(r"\d+",s)!=re.findall(r"\d+",w):
                            continue
                        cost=distance(income,seq)
                        for k in grids:
                            if k=="D" and form!=v or k=="W" and not safe:
                                continue
                            weight=cost+penalty+2*int(not safe)
                            old=unique[k].get(seq)
                            if old is None or old["weight"]>weight:
                                unique[k][seq]=dict(text=w,cost=cost,weight=weight)
            for k,table in unique.items():
                values=sorted(table.values(),key=lambda v:v["weight"])
                if not values or values[0]["text"]!=s:
                    raise ArithmeticError("original missing")
                if len(values)>128:
                    self.truncated+=1
                grids[k].append(values[:128])
        return grids
