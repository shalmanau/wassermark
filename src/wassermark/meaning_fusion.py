"""Experimental, compact-mode Russian clause joins and splits.

Every proposal changes spoken words. No quote, entity or number is added.
This is a research candidate generator, not an assertion of equivalence.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from .meaning_syntax import _load,_TOKEN
from .meaning_text import Edit,WORD_RE,words

_BARRIER=re.compile(r'[!?«»“”"()\[\]<>:;—…/]|\b(?:не|ни|нет|только|именно|или|лишь|уже|никогда|даже|также|тоже|же|бы|ли|однако|но|впрочем|якобы|пока|поэтому|если|хотя|когда|причём|чтобы|потому|согласно|вероятно|возможно|видимо|около|почти)\b',re.I)
_SCOPE={'ccomp','advcl','acl','acl:relcl','discourse','parataxis','vocative','expl'}
_FINITE=('VerbForm=Fin','Variant=Short')
_CUT=re.compile(r', и (?=[а-яёА-ЯЁ])')


@dataclass(frozen=True)
class Clause:
    root: int
    subject: int|None
    first: str
    named: bool
    tree: tuple
    feats: dict


def _clause(parser,s):
    if (not s.endswith('.') or '.' in s[:-1] or _BARRIER.search(s)
            or not 4<=len(words(s))<=28 or s.count(',')>1):
        return None
    tree=parser.parse(tuple(_TOKEN.findall(s)))
    if not tree or tree[0].pos in ('CCONJ','SCONJ','PART','INTJ') or not tree[0].word[0].isalpha():
        return None
    root=next(i for i,t in enumerate(tree) if t.head==-1)
    first=tree[0]
    subjects=[i for i,t in enumerate(tree) if t.head==root and t.rel.startswith('nsubj')]
    verbs=[i for i,t in enumerate(tree) if t.pos in ('VERB','AUX') and any(v in t.feats for v in _FINITE)]
    if not verbs or len(verbs)>2 or any(t.rel in _SCOPE or t.rel=='conj' and t.pos=='VERB' for t in tree):
        return None
    if tree[root].pos not in ('VERB','ADJ') or len(subjects)>1:
        return None
    if tree[root].pos=='ADJ' and 'Variant=Short' not in tree[root].feats:
        return None
    head=tree[verbs[0]]
    feats=dict(z.split('=',1) for z in head.feats.split('|') if '=' in z)
    if feats.get('Tense') not in ('Past','Pres','Fut') or 'Mood=Imp' in head.feats:
        return None
    named=first.named or first.pos=='PROPN' or first.word.isupper() and len(first.word)>1
    return Clause(root,subjects[0] if subjects else None,first.word,named,tree,feats)


def _topic(left,right):
    if left.feats.get('Tense')!=right.feats.get('Tense'):
        return None
    a,b=left.subject,right.subject
    compatible=all(not (left.feats.get(k) and right.feats.get(k) and left.feats[k]!=right.feats[k])
                   for k in ('Person','Gender','Number'))
    if b is None:
        if not compatible or right.feats.get('Tense')!='Past':
            return None
        return 'shared'
    if a is None:
        return None
    if left.tree[a].lemma==right.tree[b].lemma and left.tree[a].pos!=right.tree[b].pos:
        return None
    if right.tree[b].pos=='PRON' and not compatible:
        return None
    return 'independent'


def _join(parser,first,second,offset,one,two):
    if not one or not two or not second[0].isupper() or len(one.tree)+len(two.tree)>40:
        return None
    if (first.count(',')+second.count(',')>1 or
            not first[-2].isalnum() or not second[0].isalpha()):
        return None
    kind=_topic(one,two)
    if not kind:
        return None
    right=second if two.named else second[:1].lower()+second[1:]
    conj=' и ' if kind=='shared' else ', и '
    merged=first[:-1]+conj+right
    tree=parser.parse(tuple(_TOKEN.findall(merged)))
    start=len(one.tree)-1+(2 if kind=='independent' else 1)
    if len(tree)!=start+len(two.tree):
        return None
    l,r=one.root,start+two.root
    if not (tree[l].head==-1 and tree[r].rel=='conj' and tree[r].head==l
            and tree[start].pos==two.tree[0].pos):
        return None
    for clause,shift in ((one,0),(two,start)):
        for i,t in enumerate(clause.tree[:-1]):
            actual=tree[i+shift]
            if t.pos=='PUNCT' or i==clause.root:
                continue
            if (t.lemma!=actual.lemma or t.pos!=actual.pos or actual.head!=t.head+shift
                    or actual.rel!=t.rel):
                return None
    a=list(WORD_RE.finditer(first))[-1]
    b=WORD_RE.match(right)
    if b is None:
        return None
    return Edit(offset+a.start(),offset+len(first)+1+b.end(),a.group()+conj+b.group(),
                2.4+.03*len(tree)+(kind=='independent')*.3,'fusion-join')


def _split(parser,s,offset):
    boundaries=list(_CUT.finditer(s))
    if len(boundaries)!=1 or not s.endswith('.') or len(s)>500:return None
    marker=boundaries[0]
    p,q=s[:marker.start()],s[marker.end():]
    if not p or not p[-1].isalnum() or not q[0].isalpha():return None
    a,b=p+'.',q[:1].upper()+q[1:]
    u,v=_clause(parser,a),_clause(parser,b)
    if not u or not v or v.subject is None:return None
    rev=_join(parser,a,b,0,u,v)
    if not rev or (a+' '+b)[:rev.start]+rev.text+(a+' '+b)[rev.end:]!=s:return None
    return Edit(offset+rev.start,offset+rev.start+len(rev.text),
                (a+' '+b)[rev.start:rev.end],rev.cost-.3,'fusion-split')


def fusion_edits(text,*,model_dir):
    """Offer one direction per boundary. Greedy matching avoids chains."""
    from .meaning_editor import sentences,language
    parser=_load('ru',Path(model_dir).resolve())
    pool=[]
    last=None
    for offset,s in sentences(text):
        if language(s)!='ru' or len(s)>500 or len(s)<12:
            last=None
            continue
        item=_clause(parser,s)
        if last and item:
            a,prior,first=last
            if text[a+len(prior):offset]==' ':
                ed=_join(parser,prior,s,a,first,item)
                if ed:
                    pool.append((ed,a,offset))
        separate=_split(parser,s,offset)
        if separate:pool.append((separate,offset,offset))
        last=(offset,s,item) if item else None
    used=set()
    out=[]
    for ed,i,j in sorted(pool,key=lambda item:item[0].cost):
        if i not in used and j not in used:
            out.append(ed)
            used.update([i,j])
    return tuple(sorted(out,key=lambda ed:ed.start))
