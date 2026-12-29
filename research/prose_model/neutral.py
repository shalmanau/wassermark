"""A deliberately narrow subset of already validated M5 transformations."""
from __future__ import annotations


from wassermark.prose_variants import collect
from .combine import PATTERNS,compose
from .order import case
from .trees import SIMPLE,SCOPE,contiguous,descendants,moves,render,same_tree


ADVERBS={"зимой","весной","летом","осенью","теперь","позднее","позже","тогда","здесь",
       "однажды","вскоре","сейчас","ежегодно","сначала"}


def temporal_or_local(tree,j,chunk):
    first=tree[chunk[0]].text.casefold()
    if len(chunk)==1:
        return first in ADVERBS
    if first in ("в","во","на","при") and case(tree[j])=="Loc":
        return True
    if first=="после":
        return True
    time={"год","лет","месяц","век","день","час","неделя","вечер","сезон","детство","юность"}
    return first in {"в","к","с","через"} and any(tree[i].lemma in time for i in chunk)


def neutral_move(tree,order,coordinated):
    if coordinated:
        # Keep bare enumerations and intact adjective+noun groups only.
        for j in coordinated:
            for i in descendants(tree,j,set(coordinated)-{j}):
                if i==j:
                    continue
                t=tree[i]
                if not (t.pos in ("PUNCT","CCONJ") or t.pos=="ADJ" and t.rel=="amod"):
                    return False
        return True
    # Permit moving a single contiguous adjunct to or from a sentence edge.
    if not tree or tree[-1].pos!="PUNCT" or any(t.pos=="PUNCT" for t in tree[:-1]):
        return False
    verbs=[j for j,t in enumerate(tree) if t.finite]
    if len(verbs)!=1 or order[-1]!=len(tree)-1:
        return False
    v=verbs[0]
    if order[-2]==v and v!=len(tree)-2:
        return False
    base=tuple(range(len(tree)-1))
    seq=order[:-1]
    for j,node in enumerate(tree):
        if node.head!=v or node.rel not in ("obl","advmod"):
            continue
        chunk=descendants(tree,j)
        if not contiguous(chunk) or not 1<=len(chunk)<=5:
            continue
        if not temporal_or_local(tree,j,chunk):
            continue
        if any(tree[t].pos in ("PUNCT","PROPN","PRON","VERB") for t in chunk):
            continue
        first=seq.index(chunk[0])
        if seq[first:first+len(chunk)]!=chunk:
            continue
        if not (chunk[0]==0 or first==0 or chunk[-1]==len(base)-1 or first+len(chunk)==len(base)):
            continue
        untouched=tuple(t for t in base if t not in chunk)
        if untouched==seq[:first]+seq[first+len(chunk):]:
            return True
    return False


def bases(editor,text):
    yield text
    if not SIMPLE.fullmatch(text) or PATTERNS.search(text) or SCOPE.search(text):
        return
    tree=editor.parse(text)
    if not tree:
        return
    fixed=[i for i,t in enumerate(tree) if t.pos=="PROPN" or t.text.isdigit() or t.finite]
    for j,(order,safe,group) in enumerate(moves(tree)):
        if j>=256:
            break
        if not j or not safe or [x for x in order if x in fixed]!=fixed:
            continue
        if not neutral_move(tree,order,group):
            continue
        result=render(tree,order)
        if same_tree(tree,editor.parse(result),order,group):
            yield result


def allowed(editor,text,names,index):
    by_text={}
    for start in bases(editor,text):
        moved=start!=text
        forms=editor.expand(start,names,index) if SIMPLE.fullmatch(start) and not PATTERNS.search(start) else [(start,0)]
        for surface,extra in forms:
            if extra:
                continue
            slots=collect(surface) if not PATTERNS.search(surface) else []
            for final in compose(surface,slots):
                by_text[final]=min(by_text.get(final,True),moved)
    return by_text


def tighten(editor,groups):
    names=editor.names([group[0]["text"] for group in groups])
    strict,no_move=[],[]
    for i,group in enumerate(groups):
        surface=group[0]["text"]
        moves_by_text=allowed(editor,surface,names,i)
        bounded=[v for v in group if v["cost"]<=5 and v["weight"]==v["cost"] and v["text"] in moves_by_text]
        simple=[v for v in bounded if not moves_by_text[v["text"]]]
        if not simple or simple[0]["text"]!=surface:
            raise ArithmeticError("source changed")
        strict.append(bounded)
        no_move.append(simple)
    return strict,no_move
