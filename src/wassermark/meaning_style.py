"""Conservative document-wide constraints, independent of the hidden message."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import replace
import re


_PARAGRAPH = re.compile(r"[^\r\n]+")
_YEAR = re.compile(r'\b(?:1[0-9]{3}|20[0-9]{2})(?:\s+год\w*|[-‐‑–](?:м|му|го))\b',re.I)
_PRS = frozenset(('он','она','они','оно'))
_INITIAL = re.compile(r'(?:^|[.?!…][»”"]?\s+|\n\s*)([а-яё]+)\b',re.I)
_ELISION = ('year-case','year-full')


def dates(text,edits,*,conservative=False):
    """Thin clustered year choices without rewriting the surrounding prose."""
    years=list(_YEAR.finditer(text))
    if not years:return list(edits)
    starts=[m.start() for m in years]
    paragraphs=[m.start() for m in _PARAGRAPH.finditer(text)]
    def para(x):return bisect_right(paragraphs,x)
    result=[]
    for e in edits:
        if not e.kind.endswith(_ELISION):
            result.append(e)
            continue
        i=bisect_right(starts,e.start)-1
        if i<0 or starts[i]!=e.start:continue
        # A capitalized name or a numbered item right after a bare ordinal
        # may supply a different head noun, especially in damaged source text.
        if re.match(r'\s+[А-ЯЁA-Z0-9]',text[e.end:e.end+14]):continue
        if re.search(r'\s(?:№|N)\s*$',text[max(0,e.start-8):e.start]):continue
        # Keep a uniform register in a dense sequence. Changing isolated
        # members of the sequence is conspicuous even if each one is valid.
        left=i
        while left and i-left<2 and para(starts[left-1])==para(e.start) and starts[left]-starts[left-1]<240:left-=1
        right=i
        while right+1<len(years) and right-left<2 and para(starts[right+1])==para(e.start) and starts[right+1]-starts[right]<240:right+=1
        if right-left>=2:continue
        if left!=right and i==left:continue
        if conservative and i==left:continue
        result.append(replace(e,cost=e.cost+.55))
    return result


def filtered(text,edits,*,no_order=False):
    """Exclude high-risk families before solving. Keep original offsets."""
    kept=[]
    for e in edits:
        if e.kind in ('lex','frames-swap','frame-initial','frame-final'):continue
        if e.kind.startswith(('permute-', 'relaxed-')) and (
                no_order or not e.kind.endswith('-subject')):continue
        if not e.kind.startswith(('construction-','subject_')) and (
            (text[e.start].islower() and e.text[0].isupper() and
             not text[text.rfind('\n',0,e.start)+1:e.start].strip())):continue
        kept.append(e)
    return dates(text,kept)


def conflict(text,packet):
    """Locate a newly repeated pronoun at a sentence onset, in source offsets."""
    last=''
    prev=[]
    changes=[]
    shift=0
    for e in packet.edits:
        if e.kind.startswith('subject_'):changes.append((e.start+shift,e.start+shift+len(e.text),e))
        shift+=len(e.text)-(e.end-e.start)
    if not changes:return None
    for m in _INITIAL.finditer(packet.text):
        word=m[1].casefold()
        if word!=last or word not in _PRS:prev=[]
        last=word
        if word not in _PRS:continue
        hit=next((e for a,b,e in changes if a<=m.start(1)<b),None)
        prev.append(hit)
        if len(prev)>=3:
            chosen=[e for e in prev[-3:] if e]
            if chosen:return chosen[len(chosen)//2]
    return None


def guarded(text,edits,solve):
    """Retry without a source of nearby repetitions, at most twice."""
    options=tuple(edits)
    for _ in range(3):
        packet=solve(options)
        if not packet:return None
        problem=conflict(text,packet)
        if problem is None:return packet
        options=tuple(x for x in options if x!=problem)
    return None


def surface_v61(text,edits):
    """Practical policy. Avoid nested causal expressions introduced by the editor."""
    result=[]
    for e in filtered(text,edits):
        if e.kind.endswith('-causal') and re.search(
                r'\b(?:и|а|но|или|либо)\s*,\s*$',text[max(0,e.start-14):e.start],re.I):
            continue
        # A parser may call an existing nominative an oblique and then
        # accept an extra subject after it. Never supply a new actor in
        # the middle of a sentence with an apparent null subject.
        if e.kind.startswith(('subject_pronoun','subject_full','subject_surname')):
            from .meaning_text import words
            old,new=words(text[e.start:e.end]),words(e.text)
            if old and len(new)>len(old) and new[-len(old):]==old:
                prefix=text[max(0,e.start-240):e.start]
                if prefix.strip() and not re.search(r'(?:[.!?…][»”"]?|[\n\r])\s*$',prefix):continue
            # A pronoun moved after an adverb can produce marked emphasis.
            if e.kind=='subject_pronoun' and old and old[0] in _PRS and old[0] in new[1:]:continue
        result.append(e)
    return result


def readable(text,edits):
    """Avoid moving a time modifier, changing a quote or repeating a connector."""
    paragraphs=list(_PARAGRAPH.finditer(text))
    starts=[p.start() for p in paragraphs]
    speech={j+1 for j,p in enumerate(paragraphs) if p.group().rstrip().endswith(':')}
    edits=list(edits)
    kept=[]
    neighbors={}
    for e in sorted(edits,key=lambda e:e.start):
        if bisect_right(starts,e.start)-1 in speech:continue
        if e.kind.endswith(('-duration','-locative-short')):continue
        old=text[e.start:e.end]
        if e.kind.endswith(('-part-after','-part-before','-attributive')) and (
                re.search(r'\d',old) or e.kind.endswith('-attributive')):continue
        if e.kind.endswith(('-complement-full','-complement-short')):
            if re.search(r'\w+(?:ю|у|ем|им)(?:сь|ся)?\b',old,re.I):continue
        if e.kind.endswith(('-adversative','-complement-full','-causal')):
            stem=e.kind.rsplit('-',1)[-1]
            if e.start-neighbors.get(stem,-1000)<360:continue
            if (e.kind.endswith('-adversative') and 'однако' in e.text.casefold() and
                    re.search(r'\bоднако\b',text[max(0,e.start-320):e.end+320],re.I)):continue
            neighbors[stem]=e.start
        kept.append(e)
    good=set(kept)
    return [e for e in edits if e in good]


def surface(text,edits):
    return readable(text,surface_v61(text,edits))


def eligible(record,models):
    """Eliminate risky families before the expensive comparison stage."""
    if record.mode=='lex':
        # False equivalence of relational adjectives, names and objects
        # of different kinds was frequent even at high conditional scores.
        edit=record.edit
        old=record.s[edit.start-record.offset:edit.end-record.offset]
        for word in (old,edit.text):
            choices=models.graph.parse(word.lower())
            if not choices or choices[0].tag.POS!='ADVB':return False
        return True
    if record.mode=='order':
        return record.edit.kind.endswith('-subject')
    return record.edit.kind not in ('frames-swap','frame-initial','frame-final')


def contextual(text,records,models):
    from .meaning_editor import allowed
    candidates=[]
    synonyms=[]
    for r in records:
        e=allowed(r)
        if e is None or not eligible(r,models):continue
        if r.mode=='lex':
            if min(r.direct,r.reverse)>=-1.0 and r.fluency>=-.5:
                synonyms.append(replace(e,cost=e.cost+1.6))
        else:
            if r.mode=='order' and (r.direction<0 or r.fluency<-1):continue
            candidates.append(e)
    return readable(text,[*filtered(text,candidates),*synonyms])
