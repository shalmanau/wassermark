"""Directed local edits before reading a key. Original coordinates only."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
import re


from research.phrase_s65.patches import Version, digits
from research.phrase_s65.transfer import transfer, guard
from research.prose_model.syntax import distance
from research.prose_model.trees import ATOM, descendants, contiguous
from wassermark.wordcode import words

from .resources import normalize
from .frames import templates

LICENSED = {"time","family","verb","case","age","goal","subject","focus"}


KNOWN = re.compile(r'^[а-яёА-ЯЁ0-9 ,..!?:;\-]+$')
SCOPE = set(("не нет ни но если бы без никогда вряд едва примерно почти только более менее "
             "уже еще даже лишь именно всего вместе около поскольку сколько независимо").split())
KEEP = set(("один первый второй следующий последний другой новый прежний старый далекий близкий "
            "сильный слабый маленький небольшой большой огромный важный полный настоящий "
            "сейчас теперь поэтому здесь там потом такой каждый весь место как когда который").split())
ARC = {"obl","advmod","nsubj","obj","iobj"}


def upper(x):
    return x[0].upper()+x[1:]


@dataclass(frozen=True)
class Edit:
    a: int
    b: int
    form: str
    family: str
    penalty: int
    safe: bool
    # In a lexical replacement or a swap, each new token addresses its
    # corresponding position in the old sentence. Longer licensed phrases
    # with a changed number of tokens are contracted to one node.
    ids: tuple[int,...] = ()


def free_max(edits):
    """Cardinality without linguistic interactions; greedy interval scheduling."""
    out = []
    end = 0
    for p in sorted(edits,key=lambda t:(t.b,t.a,t.penalty,t.form)):
        if p.a>=end:
            out.append(p)
            end = p.b
    return out


def _case(x,pos):
    return x if pos=="PROPN" else x[:1].lower()+x[1:]


def _vectors(navec,tree,index,form):
    a,b = normalize(tree[index].text),normalize(form)
    if a not in navec or b not in navec:
        return -1.,-1.
    cosine = float(navec.sim(a,b))
    # Compare against a local unordered bag of the governing word,
    # dependents and other words governed by the same head.
    head = tree[index].head
    ctx = [normalize(t.text) for j,t in enumerate(tree)
           if j!=index and (j==head or t.head==index or (head>=0 and t.head==head))
           and t.pos in {"ADJ","NOUN","ADV","VERB","PROPN"} and normalize(t.text) in navec]
    drift = (sum(float(navec.sim(b,k))-float(navec.sim(a,k)) for k in ctx)/len(ctx)
             if ctx else 0.)
    return cosine,drift


def lexical(resources,tree):
    for i,n in enumerate(tree):
        if (n.text[:1].isupper() and i>0) or n.pos not in {"NOUN","ADJ","ADV","VERB"}:
            continue
        if n.text.lower() in SCOPE or n.lemma in KEEP:
            continue
        opts = []
        for form,(risk,ambig,sources,f0,f1) in resources.lexicon.proposals(n.text,n.lemma,n.pos):
            if normalize(form) in SCOPE or f1<240:
                continue
            cosine,drift = _vectors(resources.navec,tree,i,form)
            grade = risk+round(10*(1-cosine))+round(20*max(0.,-drift))
            safe = (cosine>=0.60 and drift>=-0.05 and f1>=305 and f1>=f0-105
                    and (ambig<=1 or sources>=2 and ambig<=2))
            if n.pos=="NOUN" and (sources<2 or cosine<0.76 or ambig>0):
                safe = False
            if n.pos=="ADJ" and n.lemma not in {"долгий","длительный","нужный","необходимый"}:
                safe = False
            if n.pos=="ADV" and n.lemma in {"совершенно","абсолютно","поэтому"}:
                safe = False
            new = upper(form) if not i else form
            opts.append(Edit(i,i+1,new,"word",grade+5,safe,(i,)))
        if opts:
            yield min(opts,key=lambda e:(not e.safe,e.penalty,e.form))


def rotations(tree):
    """Swap two neighboring whole constituent blocks under a finite verb."""
    for k,node in enumerate(tree):
        if not node.finite or node.pos!="VERB":
            continue
        parts = {(k,k+1):"verb"}
        for i,n in enumerate(tree):
            role = n.rel.split(":")[0]
            if n.head!=k or role not in ARC:
                continue
            span = descendants(tree,i)
            if (not contiguous(span) or len(span)>5 or any(
                    tree[j].finite or tree[j].pos in {"PUNCT","PART","SCONJ","CCONJ"}
                    or normalize(tree[j].text) in SCOPE for j in span)):
                continue
            parts[span[0],span[-1]+1] = role
        spans = sorted(parts)
        for (a,m),(n,b) in zip(spans,spans[1:]):
            if m!=n or b-a>7:
                continue
            p,q = parts[a,m],parts[n,b]
            pair = {p,q}
            if "verb" in pair and not pair & {"obl","advmod"}:
                continue
            if (a and normalize(tree[a-1].text) in SCOPE) or (b<len(tree) and tree[b].pos=="PART"):
                continue
            # Never invert the S-V relation. Dative/accusative swaps occur
            # only after the predicate. No nominal modifier moves by itself.
            if pair=={"obj","iobj"} and a<k:
                continue
            if not (pair & {"obl","advmod"} or pair=={"obj","iobj"}):
                continue
            order = tuple(range(m,b))+tuple(range(a,m))
            if (any(tree[i].pos=="PROPN" for i in order)
                    and [i for i in order if tree[i].pos=="PROPN"]!=
                    [i for i in range(a,b) if tree[i].pos=="PROPN"]):
                continue
            alt = [_case(tree[i].text,tree[i].pos) if not i else tree[i].text for i in order]
            if not a:
                alt[0] = upper(alt[0])
            safe = ((pair=={"nsubj","obl"} or pair=={"nsubj","advmod"}) and b<=k
                    or pair=={"obj","iobj"} and a>k
                    or pair & {"obl","advmod"} and a>k and "nsubj" not in pair
                    or pair=={"verb","advmod"} and b!=len(tree)-1 and a>0)
            if "verb" in pair:
                other = tree[a if q=="verb" else m]
                if (b-a!=2 or b>=len(tree)-1 or tree[b].pos=="PUNCT"
                        or normalize(other.text) in {"как","там","дома","домой","туда","так","где"}):
                    safe = False
            if "nsubj" in pair:
                span = tree[a:m] if q=="nsubj" else tree[m:b]
                if (len(span)>3 or any(t.pos in {"SCONJ","DET"} and t.text.lower()!="наш" for t in span)
                        or span[0].text.lower() in {"о","об","ради","для","среди","против","за","из"}):
                    safe = False
            if p=="advmod" and a>k and (b==len(tree) or tree[b].pos in {"PUNCT","CCONJ"}):
                safe = False
            if b==len(tree)-1 and p in {"obj","iobj"}:
                safe = False
            if p==q and p in {"obl","advmod"}:
                safe = False
            yield Edit(a,b," ".join(alt),"order",4+2*min(m-a,b-m),bool(safe),order)


def catalog(s,tokens,rules):
    for p in transfer(s,rules):
        a = next((i for i,t in enumerate(tokens) if t.start()==p.start),None)
        b = next((i+1 for i,t in enumerate(tokens) if t.end()==p.end),None)
        if a is None or b is None:
            continue
        for alt in p.forms:
            src = words(s[p.start:p.end])
            dest = words(alt)
            if not src or not dest or src==dest or sorted(src)==sorted(dest):
                continue
            safe = p.kind not in {"literal","order"} and "также" not in dest and "настоящее" not in dest
            yield Edit(a,b,alt,"phrase",2+distance(src,dest),safe)


def _feats(node):
    keys = ("Case=","Number=","Person=","Gender=","Aspect=","Tense=","Voice=","Mood=")
    return tuple(sorted(s for s in node.feats.split("|") if s.startswith(keys)))


def _arcs(tree,mapping,contract):
    edges = Counter()
    for i,n in enumerate(tree):
        if n.pos=="PUNCT":
            continue
        x = mapping[i]
        y = -1 if n.head<0 else mapping[n.head]
        if x==y:
            continue
        r = n.rel.split(":")[0]
        if x in contract:
            edges[x,y,("modifier" if r in {"obl","advmod"} else r)] += 1
        else:
            edges[x,y,r,n.pos,_feats(n)] += 1
    return edges


@dataclass
class Realization:
    version: Version
    oldmap: tuple[int,...]
    newmap: tuple[int,...]
    contracted: frozenset[int]


class Local:
    def __init__(self,resources,text,rules):
        self.resources = resources
        self.text = text
        self.tokens = tuple(ATOM.finditer(text))
        self.tree = resources.editor.parse(text) if KNOWN.fullmatch(text) else ()
        self.base = Version(text,tuple(words(text)),0,())
        self.allowed = bool(self.tree and len(self.tree)==len(self.tokens))
        self.options = self._build(rules) if self.allowed else []

    @cached_property
    def aux(self):
        return self.resources.second(tuple(n.text for n in self.tree))

    def _build(self,rules):
        out = {}
        given = [Edit(a,b,form,name,1,True) for a,b,form,name in templates(self.tree)]
        for p in (*given,*catalog(self.text,self.tokens,rules),
                  *rotations(self.tree),*lexical(self.resources,self.tree)):
            orig = self.text[self.tokens[p.a].start():self.tokens[p.b-1].end()]
            if digits(orig)!=digits(p.form) or words(orig)==words(p.form):
                continue
            if p.family not in LICENSED and any(normalize(t.text) in SCOPE or t.pos=="NUM" for t in self.tree[p.a:p.b]):
                continue
            if p.family!="order" and any(t.pos=="PROPN" or t.text.istitle() and j>0 for j,t in enumerate(self.tree[p.a:p.b],p.a)):
                continue
            key = p.a,p.b,tuple(words(p.form))
            old = out.get(key)
            if not old or (not p.safe,p.penalty)<(not old.safe,old.penalty):
                out[key]=p
        return sorted(out.values(),key=lambda p:(not p.safe,p.penalty,p.a,p.b,p.form))

    def realize(self,edits):
        at = off = 0
        parts = []
        base = list(range(len(self.tree)))
        mapping = []
        grouped = set()
        for p in sorted(edits,key=lambda v:v.a):
            if p.a<at:
                raise ValueError("two edits touch the same source span")
            old = self.tokens[p.a].start()
            parts += [self.text[off:old],p.form]
            mapping += range(at,p.a)
            if p.ids:
                mapping.extend(p.ids)
            else:
                grouped.add(p.a)
                base[p.a:p.b] = [p.a]*(p.b-p.a)
                mapping += [p.a]*len(ATOM.findall(p.form))
            at = p.b
            off = self.tokens[p.b-1].end()
        text = "".join(parts)+self.text[off:]
        mapping += range(at,len(self.tree))
        seq = tuple(words(text))
        version = Version(text,seq,distance(self.base.seq,seq),())
        return Realization(version,tuple(base),tuple(mapping),frozenset(grouped))

    def test(self,edits,single=False,soft=False):
        result = self.realize(edits)
        v = result.version
        if v.edits==0 or digits(v.text)!=digits(self.text):
            return "visible",result
        if any(self.text.count(t.text)!=v.text.count(t.text)
               for t in self.tree if t.pos=="PROPN"):
            return "name",result
        if not soft:
            failed = self.style_guard(edits,v)
            if failed:
                return failed,result
        try:
            a = self.resources.editor.parse(v.text)
        except ArithmeticError:
            return "unparsed",result
        if not a or len(a)!=len(result.newmap):
            return "unparsed",result
        def equal(old,new):
            return _arcs(old,result.oldmap,result.contracted)==_arcs(new,result.newmap,result.contracted)
        if not equal(self.tree,a):
            return "udpipe",result
        if not soft and self.resources.law.price(a)-self.resources.law.price(self.tree)>3:
            return "style",result
        if not single:
            if not equal(self.aux,self.resources.second(tuple(n.text for n in a))):
                return "slovnet",result
        return None,result

    def style_guard(self,edits,v):
        # A licensed multiword realization can create an adjective, as
        # in впервые → в первый раз. Preserve its own local meaning by
        # construction and still screen repetitions and dangling clauses.
        stripped = self.realize([p for p in edits if p.family not in LICENSED]).version
        if bad:=guard(self.base,stripped):
            return bad
        if v.seq[:2]==("после","этого") and self.base.seq[:2]!=v.seq[:2]:
            return "reference"
        from research.phrase_s65.transfer import _signature, _dangling, _lag
        a, b = _signature(self.base.seq)[0], _signature(v.seq)[0]
        if any(c>max(1,a[k]) for k,c in b.items()):
            return "repeat"
        if _lag(v.seq)>max(4,_lag(self.base.seq)):
            return "pileup"
        if _dangling(v.text) and not _dangling(self.text):
            return "clause"
        return None

    def corroborated(self,edits):
        """Preserve consensus subject, object, modifier and predicate evidence.

        A link with both votes needs at least one vote on the other side.
        The condition applies in both directions. No head changes to a
        predicate are inferred from the word order itself.
        """
        result = self.realize(edits)
        v = result.version
        if not v.edits or digits(v.text)!=digits(self.text):
            return "visible",result
        # The protected adjectives in 'в первый раз' and the numeral role
        # in a licensed age expression are compared inside their templates.
        if bad:=self.style_guard(edits,v):
            return bad,result
        if any(self.text.count(t.text)!=v.text.count(t.text)
               for t in self.tree if t.pos=="PROPN"):
            return "name",result
        a = self.resources.editor.parse(v.text)
        if not a or len(a)!=len(result.newmap):
            return "unparsed",result
        law = self.resources.law
        if law.price(a)-law.price(self.tree)>3+3*max(len(a)-len(self.tree),0):
            return "style",result
        b = self.resources.second(tuple(n.text for n in a))
        sets = [_evidence(t,m,result.contracted)
                for t,m in ((self.tree,result.oldmap),(self.aux,result.oldmap),
                            (a,result.newmap),(b,result.newmap))]
        for x,y,z,t in (sets,sets[2:]+sets[:2]):
            if (x & y) - (z | t):
                return "consensus",result
        # One parser must preserve every core argument edge. This rejects a
        # joint flip even when the parsers specified different old arguments.
        core = [{k for k in group if k[-1] in MAIN} for group in sets]
        if core[0]!=core[2] and core[1]!=core[3]:
            return "core",result
        return None,result


MAIN = {"nsubj","obj","iobj","csubj","ccomp","xcomp","root","conj","advcl","acl"}


def _evidence(tree,mapping,contract):
    edges = set()
    for i,n in enumerate(tree):
        x = mapping[i]
        y = -1 if n.head<0 else mapping[n.head]
        if x==y or n.pos=="PUNCT":
            continue
        r = n.rel.split(":")[0]
        if normalize(n.text) in {"не","ни","никогда","лишь","только"}:
            edges.add((x,y,"scope"))
        if x in contract and r in {"obl","advmod","nmod"}:
            r="modifier"
        if r in MAIN or r in {"nmod","obl","advmod","nummod","modifier","amod","appos","case","mark"}:
            edges.add((x,y,r))
    return edges
