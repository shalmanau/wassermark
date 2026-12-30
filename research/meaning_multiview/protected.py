"""Simultaneous compact or one-group-correcting views. No change to public reader."""
from bisect import bisect_left
import json
from pathlib import Path
import sys
import time

from wassermark.meaning_text import _Profile, _pieces, apply, Encoded, END_RE, SEED
from wassermark.meaning_frame import serialize
from wassermark.meaning_select import Choice, capacity, select
from wassermark.meaning_style import conflict
from wassermark.word_payload import BinaryBasis
from .joint import Entry, cached, assessment, render
from .prepare import all_edits, documents, phrases, src_id


def signature(s,p):
    """Preserve both end boundaries, even for headings and abbreviations."""
    return (p.n, bool(END_RE.search(s,0,p.starts[0])), bool(END_RE.search(s,p.ends[-1])))


class View:
    def __init__(self, fragments, transform, protect, key=SEED):
        self.transform=transform
        self.texts=[transform(s) for s in fragments]
        self.parts=[_pieces(t) for t in self.texts]
        self.profile=_Profile(_pieces(' '.join(self.texts)),protect,key)
        self.base=self.profile.value()
        self.start=[]
        position=0
        for p in self.parts:
            self.start.append(position)
            position+=len(p.tokens)
        assert tuple(t for p in self.parts for t in p.tokens)==self.profile.p.tokens

    def fragment(self, index, p):
        """Project links inside the fragment including both outside connections."""
        f=self.profile
        full=f.p
        first=self.start[index]
        last=first+len(self.parts[index].tokens)
        group=full.groups[first] if f.protected else 0
        left=full.tokens[first-1] if first and (not f.protected or full.groups[first-1]==group) else ''
        right=(full.tokens[last] if last<len(full.tokens) and
               (not f.protected or full.groups[last]==full.groups[last-1]) else '')
        if not f.protected:
            return f._links(left,p.tokens,right)
        total=0
        a=0
        for local in range(p.n):
            b=bisect_left(p.groups,local+1,a)
            x=f._links(left if a==0 else '',p.tokens[a:b],right if b==len(p.tokens) else '')
            total^=f._symbol(group+local,x)
            a=b
        return total

    def delta(self,index,alt):
        old=self.parts[index]
        target=self.transform(alt)
        new=_pieces(target)
        if not old.n or not new.n:return None
        if self.profile.protected and signature(target,new)!=signature(self.texts[index],old):
            return None
        a,b=2*index+1,2*index+2
        if old.tokens[0]!=new.tokens[0]:
            a-=1
            if index>0 and not self.parts[index-1].n:return None
        if old.tokens[-1]!=new.tokens[-1]:
            b+=1
            if index+1<len(self.parts) and not self.parts[index+1].n:return None
        return a,b,self.fragment(index,old)^self.fragment(index,new)


def project(doc,edits,views,types,key=SEED):
    items=list(phrases(doc,edits))
    source=[s for _,_,s,_ in items]
    projections=[View(source,transform,kind=='A',key)
                 for transform,kind in zip(views,types,strict=True)]
    assert projections[0].base==_Profile(_pieces(doc['text']),types[0]=='A',key).value()
    moves=[]
    for i,_,s,opts in items:
        for alt,changes in opts[1:]:
            delta=[v.delta(i,alt) for v in projections]
            if None in delta or not delta[0][2]:continue
            moves.append(Entry(min(a for a,b,x in delta),max(b for a,b,x in delta),
                               tuple(x for a,b,x in delta),changes,sum(e.cost for e in changes)))
    return moves,projections


def pack(values,widths):
    total=shift=0
    for value,width in zip(values,widths,strict=True):
        total|=(value&((1<<width)-1))<<shift
        shift+=width
    return total


def solve(doc,moves,projections,message,key=SEED):
    value,n=serialize(message)
    widths=[n+v.profile.check for v in projections]
    width=sum(widths)
    target=pack([v.base^(value<<v.profile.check) for v in projections],widths)
    paths=[Choice(m.left,m.end,pack(m.deltas,widths),m.cost) for m in moves]
    basis=BinaryBasis()
    for i,e in enumerate(paths):basis.add(e.delta,i)
    limit=capacity(paths)
    report=dict(payload=message,bits=widths,options=len(paths),bound=round(limit,3),
                rank=basis.rank,reachable=not bool(basis.reduce(target)[0]))
    if not report['reachable'] or limit+5<width:return report,None
    chosen=select(paths,target,width)
    if not chosen:return report,None
    edits=tuple(sorted((e for i in chosen for e in moves[i].changes),key=lambda e:e.start))
    text=apply(doc['text'],edits)
    result=Encoded(text,edits,projections[0].profile.protected,width)
    report.update(changes=len(edits),sentences=len(chosen),sha=src_id(text))
    if conflict(doc['text'],result):
        report['repetition']=True
        return report,None
    outputs=[text]+[render(text,p.transform) for p in projections[1:]]
    checks=[]
    for output,projection in zip(outputs,projections,strict=True):
        p=_Profile(_pieces(output),projection.profile.protected,key)
        # Re-evaluate the entire document, even though we solved changes locally.
        decoded=p.read()
        if not decoded or decoded.corrected or decoded.message!=message:
            raise ValueError('inconsistent full document after linearization')
        checks.append(assessment(output,message,key))
    report['modes']=checks
    if not all(c in ('A','B','D') for c in checks):return report,None
    return report,result


def run(w,output):
    bank=all_edits(w)
    path=w/'joint_packets'
    path.mkdir(exist_ok=True)
    records={}
    for doc in documents(w):
        t=time.monotonic()
        name=doc['id']
        views=[lambda s:s,cached(w,'1',doc)]
        types={}
        try:
            for mode in ('BB','AB','BA','AA'):
                moves,projections=project(doc,bank[name],views,mode)
                attempts=[]
                for mail in ('h','я','да'):
                    report,q=solve(doc,moves,projections,mail)
                    report['success']=q is not None
                    if q:(path/f'{name}-{mode}-{mail}.txt').write_text(q.text)
                    attempts.append(report)
                types[mode]=attempts
        except KeyError:
            continue
        records[name]=types
        output.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
        print(name,[(k,v[0]['rank'],sum(v[0]['bits']),''.join('+' if r['success'] else '-' for r in v))
                   for k,v in types.items()],round(time.monotonic()-t,1),flush=True)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
