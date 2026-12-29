"""S32c: bracket robust coverage by a public finite subfamily and a proven lower bound.

Checks always include the original. Only aggregate levels leave the verifier.
"""
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np

from wassermark.local_race import LocalRace
from wassermark.prose_generate import vocabulary
from wassermark.word_heads import HeadReader,Head,upper
from wassermark.wordcode import words,MIN_WORDS
from .bridge import certify
from .bridge_eval import examples
from .trial import HERE,LEVELS

PROBES=tuple("и в с на от у за а не он по до да но для как a the and of to at no in is it on as by or an but".split())
KINDS=("deletion","substitution","insertion")


def finite(reader,text,extra=PROBES):
    """Compute each maximum without per-candidate tokenization or floating comparisons."""
    seq=words(text)
    w,rows=reader.rows(text)
    m=len(rows)
    clean=reader.detect(text)
    answer=dict.fromkeys(KINDS,clean)
    if w<MIN_WORDS:
        return answer
    # Insertion before the first term makes that term a new first head.
    # This is covered by inserting it in the gap after itself. Removing
    # the first term equals removal of the earliest head. Replacing the
    # first term keeps every observation. Rows j thus use lexical site j+1.
    bank={}
    for word in dict.fromkeys(seq+list(extra)):
        _,(row,)=reader.rows("a "+word)
        bank.setdefault((row.token,row.next),word)

    @lru_cache(maxsize=16384)
    def z(i,k,j):
        return 0 if j is None else reader.z(Head(i,k,j,False))

    scores=[reader.z(h) for h in rows]
    original=sum(scores)
    by_length={kind:{} for kind in KINDS}

    def retain(kind,size,s,cut,token=None):
        d=by_length[kind]
        if size not in d or d[size][0]>s:
            d[size]=(s,cut,token)

    prefix=Counter(r.token for r in rows)
    minus,plus=defaultdict(int),defaultdict(int)
    # Right to left: after each round, prefix excludes row cut
    # and the two shift tables include that row if it exists.
    for cut in range(m,-1,-1):
        a=rows[cut-1] if cut and rows[cut-1].whole else None
        before=original-(scores[cut-1] if a else 0)
        if cut<m:
            old=rows[cut]
            prefix[old.token]-=1
            keep=before-scores[cut]
            right=rows[cut+1].token if cut+1<m else None
            changed=keep+minus[old.token]
            if a:
                changed+=z(a.token,a.count,right)
            lost=(a is not None) if cut+1==m else rows[-1].whole
            retain("deletion",m-1-int(lost),changed,cut)
            for (g,t),word in bank.items():
                bridge=z(a.token,a.count,g) if a else 0
                own=z(g,prefix[g],right if t is None else t)
                ds=0 if g==old.token else minus[old.token]+plus[g]
                lost=(t is None) if cut+1==m else rows[-1].whole
                retain("substitution",m-int(lost),keep+ds+own+bridge,cut,word)
            if old.count:
                minus[old.token]+=reader.z(old,-1)-scores[cut]
            plus[old.token]+=reader.z(old,1)-scores[cut]
        right=rows[cut].token if cut<m else None
        for (g,t),word in bank.items():
            bridge=z(a.token,a.count,g) if a else 0
            own=z(g,prefix[g],right if t is None else t)
            lost=(t is None) if cut==m else rows[-1].whole
            retain("insertion",m+1-int(lost),before+plus[g]+own+bridge,cut,word)

    # Recheck each selected subcase with the original text-only detector.
    for kind,levels in by_length.items():
        for size,(value,cut,word) in levels.items():
            x=seq.copy()
            if kind=="deletion":
                del x[cut+1]
            elif kind=="substitution":
                x[cut+1]=word
            elif kind=="insertion":
                x.insert(cut+1,word)
            else:
                raise ValueError(kind)
            p=upper(size,value) if len(x)>=MIN_WORDS else 1.
            actual=reader.detect(" ".join(x))
            if actual!=p:
                raise ArithmeticError((kind,size,value,p,actual))
            answer[kind]=max(answer[kind],actual)
    return answer


def small_check(path):
    vocab=vocabulary(path)
    count=0
    docs=("a", "cat cat cat cat the forest moon the",
          "a an a the a an a a a a", "мы шли по полю а поле было в тумане",
          "мы шли по полю а поле было в тумане и моросило",
          "my космонавт на moon энциклопедия ананасы a и а алфавит",
          "new new новинка новинка new запчасти new одним дрожание",
          "переподписывание"*29+" дни дни кошки кошки ананасы мы вы яблоко")
    for seed in (634931,634933):
        reader=HeadReader(LocalRace(vocab,np.random.default_rng(seed).bytes(32)))
        for text in docs:
            seq=words(text)
            values=dict.fromkeys(KINDS,reader.detect(text))
            for j in range(len(seq)+1):
                for v in set(seq+list(PROBES)):
                    for kind in KINDS:
                        if j==len(seq) and kind!="insertion":
                            continue
                        x=seq.copy()
                        if kind=="deletion":
                            del x[j]
                        elif kind=="substitution":
                            x[j]=v
                        else:
                            x.insert(j,v)
                        values[kind]=max(values[kind],reader.detect(" ".join(x)))
                        count+=1
            assert values==finite(reader,text),(seed,values,finite(reader,text))
    print("short texts OK",len(docs)*2,"checks including repeats",count,flush=True)
    return count


def analyse(root,tok):
    count=small_check(tok)
    data=json.loads((HERE/"bridge_eval.json").read_text())["rows"]
    vocab=vocabulary(tok)
    rows=[]
    readers={}
    for (name,family,text,seed),known in zip(examples(root),data,strict=True):
        digest=sha256(text.encode()).hexdigest()
        assert (name,family,seed,digest)==tuple(known[k] for k in ("corpus","model","seed","sha"))
        if seed not in readers:
            readers[seed]=HeadReader(LocalRace(vocab,np.random.default_rng([8,seed]).bytes(32)))
        reader=readers[seed]
        cert=certify(reader,text)
        actual=finite(reader,text)
        assert cert.clean==reader.detect(text)
        for k in (*KINDS,"clean","worst"):
            assert getattr(cert,k)==known["methods"]["full"][k]
        for k in KINDS:
            assert actual[k]<=getattr(cert,k)
        assert actual["deletion"]==cert.deletion
        rows.append(dict(corpus=name,model=family,sha=digest,seed=seed,
                         clean=cert.clean,finite=actual,minimum=max(actual.values()),
                         maximum=cert.worst))
    assert len(rows)==84
    summary={}
    rus=[r for r in rows if r["corpus"]=="R4" and r["model"]=="ar4"]
    assert len(rus)==6
    for name,panel in [("all",rows),("trial",rows[:60]),("transfer",rows[60:]),("russian",rus)]:
        summary[name]=dict(n=len(panel),equal=sum(r["minimum"]==r["maximum"] for r in panel))
        for alpha in LEVELS:
            result={side:sum(r[key]<=alpha for r in panel)
                    for side,key in (("protected","maximum"),("possible","minimum"),("clean","clean"))}
            result["fails_after_deletion"]=sum(r["clean"]<=alpha<r["finite"]["deletion"] for r in panel)
            result["additional_gap"]=result["possible"]-result["protected"]
            summary[name][str(alpha)]=result
        print(name,summary[name],flush=True)
    f=HERE/"interval.json"
    f.write_text(json.dumps(dict(short_checks=count,summary=summary,rows=rows),indent=2)+"\n")


if __name__=="__main__":
    analyse(*map(Path,sys.argv[1:]))
