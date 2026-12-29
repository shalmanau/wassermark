"""One local substitution chart from two packed, forced continuations per chunk."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import re
import resource
import time

import numpy as np

from .source import HERE, checksum, public_info, read, save

LIMIT = 112
TOP_K = 64
KEEP = 3
LETTERS = re.compile(r"(?<![\w‐‑–—-])[а-яё]{3,}(?![\w‐‑–—-])")
WORD = re.compile("[а-яё]{3,}")
CATEGORIES = frozenset({"VERB","INFN","ADJF","ADJS","NOUN","PRTF","PRTS","GRND","ADVB"})
NAME = {"Name","Surn","Patr","Geox","Orgn","Trad","Abbr","Anum","NUMB","NUMR"}
SYSTEM = "Ты редактор русского текста."
TASK = ("Перефразируй текст, заменяя отдельные слова близкими по смыслу. "
        "Сохрани все факты, имена и числа. Верни только текст.\n\n")
CAP = math.log(20)


def prompt(text):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{TASK}{text}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def gain(p, q):
    return p + max(-CAP, min(CAP, p-q))


def allowed_shape(old, new):
    # No dropping/adding a negative prefix or changing a visible lexical negation.
    return (WORD.fullmatch(new) is not None
            and old.replace("ё","е") != new.replace("ё","е")
            and not old.startswith(("не","ни","без","бес"))
            and not new.startswith(("не","ни","без","бес"))
            and old.endswith(("ся","сь")) == new.endswith(("ся","сь")))


class Filter:
    def __init__(self):
        import pymorphy3
        self.model = pymorphy3.MorphAnalyzer()

    @lru_cache(maxsize=16384)
    def tags(self, word):
        if not self.model.word_is_known(word):
            return frozenset()
        src = self.model.parse(word)
        if any(NAME & p.tag.grammemes for p in src):
            return frozenset()
        return frozenset(
            (z.POS,z.animacy,z.gender,z.number,z.case,z.aspect,z.transitivity,z.person,
             z.tense,z.mood,z.voice,z.involvement)
            for x in src[:3] if x.score >= 0.1 for z in [x.tag] if z.POS in CATEGORIES)


@dataclass(frozen=True)
class Patch:
    sentence: int
    start: int
    stop: int
    new: str
    i: int
    j: int
    token: int
    p: float
    q: float

    @property
    def g(self):
        return gain(self.p,self.q)


def rank(patches, arm):
    """Deduplicate by normalized reading before taking the best three."""
    if arm not in ("P","G"):
        raise ValueError(arm)
    ordered = sorted(patches, key=lambda a: (-(a.g if arm=="G" else a.p),
                                             a.new, a.start, a.stop, a.i, a.j, a.token))
    unique = {}
    for a in ordered:
        unique.setdefault(a.new.replace("ё","е"),a)
    return list(unique.values())


def fragments(sentences, encode, limit=LIMIT):
    """Pack complete sentences. Split an overlong sentence only at whitespace."""
    units = []
    for sid, sent in enumerate(sentences):
        left = 0
        while len(encode(sent[left:])) > limit:
            viable = [x.start() for x in re.compile(r"\s+").finditer(sent,left)
                      if 0 < x.start()-left and len(encode(sent[left:x.start()])) <= limit]
            if not viable:
                raise ValueError("A single word exceeds the chunk budget")
            right = viable[-1]
            units.append((sid, left, sent[left:right]))
            left = right + len(sent[right:]) - len(sent[right:].lstrip())
        if sent[left:]:
            units.append((sid,left,sent[left:]))
    packed = []
    start = ""
    for sid, left, text in units:
        nxt = (start + " " + text) if start else text
        if start and len(encode(nxt)) > limit:
            yield start, packed
            start, packed = "", []
            nxt = text
        packed.append((sid,left,len(nxt)-len(text),text))
        start = nxt
    if start:
        yield start,packed


def candidate_positions(chunk, packed, pieces, grammar):
    b = chunk.encode()
    if b"".join(pieces) != b:
        raise ValueError("Tokenizer is not lossless")
    borders = [0]
    for part in pieces:
        if not part:
            raise ValueError("Empty BPE")
        borders.append(borders[-1] + len(part))
    for sid, sent_at, chunk_at, text in packed:
        for m in LETTERS.finditer(text):
            word = m.group()
            sig = grammar.tags(word)
            if not sig:
                continue
            begin = len(chunk[:chunk_at+m.start()].encode())
            end = begin+len(word.encode())
            left = begin-1 if begin and b[begin-1:begin]==b" " else begin
            for i, first in enumerate(borders[:-1]):
                if first < left or first >= end:
                    continue
                for j in range(i+1, len(borders)):
                    last = borders[j]
                    if last > end:
                        break
                    if last > begin:
                        yield sid,sent_at+m.start(),word,sig,begin,end,first,last,i,j


def normalized(logits, ids):
    top = float(logits.max())
    partition = float(np.exp(logits-top).sum(dtype=np.float64))
    return logits[ids].astype(np.float64) - top - math.log(partition)


def top_ids(logits, k=TOP_K):
    # Break ties at the cutoff by the smaller token id.
    cut = np.partition(logits, -k)[-k]
    ids = np.flatnonzero(logits > cut)
    return np.concatenate([ids, np.flatnonzero(logits==cut)[:k-len(ids)]])


class Packed:
    def __init__(self, base, threads):
        import llama_cpp
        from wassermark.live_ar import SOURCES
        name, digest = SOURCES["ar"][2:]
        path = base / name
        if checksum(path) != digest or llama_cpp.__version__ != "0.3.38":
            raise ValueError("Unexpected local model or runtime")
        self.llm = llama_cpp.Llama(model_path=str(path), n_ctx=384, n_batch=32,
                                   n_threads=threads, n_threads_batch=threads,
                                   n_gpu_layers=0, verbose=False)
        self.sha256 = digest
        self.prefill = 0

    def encode(self, text):
        return self.llm.tokenize(text.encode(),add_bos=False,special=False)

    @lru_cache(maxsize=16384)
    def piece(self, idx):
        # The model's byte fallback may split the UTF-8 of a single letter.
        return self.llm.detokenize([idx],special=True)

    def evaluate(self, fragment, targets, needed, ids=None):
        net=self.llm
        # The user text was tokenized as ordinary content, never as chat tokens.
        whole=prompt("")
        marker=whole.index("<|im_end|>",whole.index("<|im_start|>user"))
        lead=net.tokenize(whole[:marker].encode(),add_bos=False,special=True)
        suffix=net.tokenize(whole[marker:].encode(),add_bos=False,special=True)
        before=lead+self.encode(fragment)+suffix
        if net.detokenize(before,special=True)!=prompt(fragment).encode():
            raise ValueError("Chat template mismatch")
        if len(before)+len(targets)>net.n_ctx():
            raise ValueError("Prompt exceeds context")
        net.reset()
        net.eval(before[:-1])
        seq=[before[-1]]+targets[:-1]
        self.prefill+=len(before)-1+len(seq)
        rows={}
        for offset in range(0,len(seq),net.n_batch):
            cur=seq[offset:offset+net.n_batch]
            net._batch.set_batch(batch=cur,n_past=net.n_tokens,logits_all=True)
            net._ctx.decode(net._batch)
            net.n_tokens+=len(cur)
            raw=np.ctypeslib.as_array(net._ctx.get_logits(),shape=(len(cur),net.n_vocab()))
            for j,logits in enumerate(raw):
                i=offset+j
                if i not in needed:
                    continue
                choices=top_ids(logits) if ids is None else ids[i][0]
                rows[i]=(choices,normalized(logits,choices))
        if set(rows)!=needed:
            raise ValueError("Missing position")
        return rows


def proposals(net, grammar, fragment, packed):
    raw = fragment.encode()
    targets = net.encode(fragment)
    parts = [net.piece(t) for t in targets]
    slots = list(candidate_positions(fragment,packed,parts,grammar))
    needed = {x[-2] for x in slots}
    if not needed:
        return [],0
    direct=net.evaluate(fragment,targets,needed)
    neutral=net.evaluate("",targets,needed,direct)
    found=[]
    for sid,start,word,sig,begin,end,first,last,i,j in slots:
        lead = min(begin, first)
        prefix = raw[lead:first]
        tail = raw[last:end]
        ids, pp = direct[i]
        qq = neutral[i][1]
        for tid,p,q in zip(ids,pp,qq,strict=True):
            token = int(tid)
            if token>=151643 or (j==i+1 and token==targets[i]):
                continue
            middle = prefix+net.piece(token)+tail
            if middle[:begin-lead] != raw[lead:begin]:
                continue
            try:
                new = middle[begin-lead:].decode()
            except UnicodeDecodeError:
                continue
            if not allowed_shape(word,new) or not (grammar.tags(new) & sig):
                continue
            alt = (raw[:begin]+new.encode()+raw[end:]).decode()
            if net.encode(alt) != targets[:i]+[token]+targets[j:]:
                continue
            found.append(Patch(sid,start,start+len(word),new,i,j,token,float(p),float(q)))
    return found,len(needed)


def payload(document, patches):
    sites = defaultdict(list)
    for patch in patches:
        sites[patch.sentence,patch.start].append(patch)
    rows = {}
    pairs = defaultdict(list)
    source = document["sentences"]
    for k in sorted(sites):
        sid,start = k
        src = source[sid]
        for mode in ("P","G"):
            ranked = rank(sites[k],mode)
            for pos,patch in enumerate(ranked[:KEEP], 1):
                alt=src[:start]+patch.new+src[patch.stop:]
                item=rows.setdefault((sid,alt),dict(doc=document["doc"],sentence=sid,src=src,alt=alt,
                    locations=[start],ranks={},p=patch.p,q=patch.q,g=patch.g))
                item["ranks"][mode] = pos
                if pos==1:
                    pairs[sid, mode].append(patch)
    for (sid,mode),group in sorted(pairs.items()):
        chosen = sorted(group,key=lambda p:(-(p.p if mode=="P" else p.g),p.new,p.start))[:2]
        if len(chosen)<2:
            continue
        src=alt=source[sid]
        for patch in sorted(chosen, key=lambda a:-a.start):
            alt=alt[:patch.start]+patch.new+alt[patch.stop:]
        item=rows.setdefault((sid,alt), dict(doc=document["doc"],sentence=sid,src=src,alt=alt,
                            locations=sorted(p.start for p in chosen),ranks={}))
        item["ranks"][mode]=1
    return list(rows.values())


def screen(models, directory, threads):
    data=read(directory/"docs.json")
    t=time.perf_counter()
    grammar=Filter()
    net=Packed(models,threads)
    stats=dict(threads=threads,model=net.sha256,load_s=time.perf_counter()-t,
               script=checksum(Path(__file__)),docs=[])
    print("ready", round(stats["load_s"],2), flush=True)
    total=[]
    for doc in data:
        t=time.perf_counter()
        used=net.prefill
        choices=[]
        chunks=positions=0
        for fragment,packed in fragments(doc["sentences"],net.encode):
            patches,count=proposals(net,grammar,fragment,packed)
            chunks+=1
            positions+=count
            choices.extend(patches)
        rows=payload(doc,choices)
        stats["docs"].append(dict(**public_info(doc),seconds=time.perf_counter()-t,
             prefill=net.prefill-used,fragments=chunks,positions=positions,patches=len(choices),
             retained=len(rows),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        print(stats["docs"][-1],flush=True)
        total.extend(rows)
    save(directory/"pairs.json",total)
    stats["nli_sha"]=checksum(directory/"pairs.json")
    save(directory/"cost.json",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("models",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    args=p.parse_args()
    if args.folder.resolve().is_relative_to(HERE.parents[1]):
        raise ValueError("Raw examples must stay outside the code repository")
    screen(args.models,args.folder,args.threads)
