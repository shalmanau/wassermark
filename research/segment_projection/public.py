"""One text suffices for each public feature. The writer can see edit laws."""
from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import re
import resource

from research.fact_grouping.live_paths import segments
from research.fact_grouping.live_blind import HERE as FACTS
from wassermark.wordcode import words
from wassermark.prose_variants import collect,apply,read

from .experiment import collect as english_paths
from .word_cap import BIOGRAPHIES,EXTERNAL,edits,originals,single,substitute


HERE=Path(__file__).parent
EN=('edge3','edge2','edge1','content','words')
RU=('components','slots','canonical','words')


def components(forms):
    """Minimum-index representative for each connected component."""
    tokens=[tuple(words(s)) for s in forms]
    label=list(range(len(forms)))
    for i,a in enumerate(tokens):
        for j,b in enumerate(tokens[:i]):
            if single(a,b):
                u,v=sorted((label[i],label[j]))
                label=[u if x==v else x for x in label]
    return label


def public(text,rule):
    """No other argument (in particular no doc, source, paths or secret)."""
    if rule=='words':
        return tuple(words(text))
    if rule=='content':
        return tuple(sorted({w for w in words(text) if len(w)>=5}))
    if rule in ('edge3','edge2','edge1'):
        m=int(rule[-1])
        seq=[tuple(words(x)) for x in segments(text)]
        return tuple(seq[:m]),tuple(seq[-m:])
    if rule=='slots':
        return tuple(read(text))
    if rule not in ('canonical','components'):
        raise ValueError(rule)
    parts=[]
    labels=[]
    start=0
    for slot in collect(text):
        owners=components(slot.variants)
        rep=owners[slot.current]
        order=sorted(set(owners))
        labels.append((slot.family,len(order),order.index(rep)))
        parts.extend([text[start:slot.start],slot.variants[rep]])
        start=slot.end
    if rule=='components':
        return tuple(labels)
    parts.append(text[start:])
    return tuple(words(''.join(parts)))


def keep(i,h,row):
    return sum((w for j,w in row.items() if h[i]==j),F())


def prepare(h,laws):
    """One preferred path per public class, then a fixed order of classes."""
    primary=laws['internal']
    r=[keep(i,h,row) for i,row in enumerate(primary)]
    choices={}
    for i,c in enumerate(h):
        if c not in choices or r[i]>r[choices[c]]:
            choices[c]=i
    return sorted(choices.values(),key=lambda i:(-r[i],i))


def performance(h,laws,p):
    """One desired label. Other labels and reader refusals are non-hits."""
    order=prepare(h,laws)
    result={'classes':len(order),'pclean':float(1-(1-p)**len(order))}
    for name,rows in laws.items():
        seen=set()
        weight=p
        base=coincidence=F()
        certified=0
        for i in order:
            row=rows[i]
            seen.add(h[i])
            same=keep(i,h,row)
            if same==1:
                certified+=1
            base+=weight*same
            later=sum((v for j,v in row.items() if j not in seen),F())
            coincidence+=weight*p*later
            weight*=1-p
        result[name]=dict(same=float(base),chance=float(coincidence),
                          q=float(base+coincidence),certain_classes=certified)
    return result


def compare(strings,graph,alternatives,rules,negative=None):
    results={}
    for rule in rules:
        h=[public(t,rule) for t in strings]
        inner=[]
        for row in graph:
            hist=Counter()
            for j,w in row.items():
                hist[h[j]]+=w
            inner.append(dict(hist))
        laws={'internal':inner}
        for name,docs in alternatives.items():
            laws[name]=[{j:F(n,len(outputs)) for j,n in
                         Counter(public(t,rule) for t in outputs).items()}
                         for outputs in docs]
        result={}
        for levels in (100,1000):
            for m in (1,65536):
                result[f'{levels}/{m}']=performance(h,laws,F(1,levels*m))
        if negative is not None:
            result['wrong_fact_same']=sum(public(t,rule)==x for t,x in zip(negative,h,strict=True))
        results[rule]=result
    return dict(k=len(strings),profiles=results)


def english(doc):
    layout=english_paths(doc)
    rows=[]
    for row in layout.neighbours:
        rivals=[int(j) for j in row if j>=0]
        rows.append({j:F(1,len(rivals)) for j in rivals})
    mt=json.loads((FACTS/'live_mt.json').read_text())['translations']
    mt.update(json.loads((FACTS/'variable_more.json').read_text())['translations'])
    originals=[' '.join(parts) for parts in layout.phrases]
    de=[[' '.join(mt[p] for p in parts)] for parts in layout.phrases]
    return compare(originals,rows,dict(translation=de),EN)


def replaced(text,old,new):
    pat='(?<!\\w)(?:'+'|'.join(old)+')(?!\\w)'
    def render(match):
        return new.capitalize() if match[0][0].isupper() else new
    s,n=re.subn(pat,render,text,flags=re.I)
    assert n==1 and tuple(words(s))==substitute(tuple(words(text)),old,new)
    return s


def adversarial(text):
    date=re.search(r'\b\d{4}\b',text)
    if date:
        return text[:date.start()]+str(int(date[0])+1)+text[date.end():]
    raise ValueError('All known biographies include dates')


def russian(item):
    doc=item['id']
    text=item['text']
    seq,stats=originals(text)
    assert not stats['collisions'] and not stats['rejected']
    output=[apply(text,q) for q in product(*(range(d) for d in stats['radices']))]
    assert list(seq)==[tuple(words(t)) for t in output]
    external=[[replaced(t,[old],new) for old,new in EXTERNAL[doc]] for t in output]
    variants=dict(external=external)
    if doc!=1:
        variants['merged']=[[replaced(t,['но','однако'],'а')] for t in output]
    ref=json.loads((HERE/'word_cap.json').read_text())['docs'][str(doc)]['channels']
    for name,rows,profile in edits(seq,doc):
        assert json.loads(json.dumps(profile))==ref[name]['transitions']
        if name=='internal':
            inside=rows
        elif name!='mixed':
            labels=dict(seq)
            repeated=[]
            for row in variants[name]:
                counter=Counter()
                for line in row:
                    key=tuple(words(line))
                    idx=labels.setdefault(key,len(labels))
                    counter[idx]+=F(1,len(row))
                repeated.append(dict(counter))
            assert repeated==rows
    return compare(output,inside,variants,RU,[adversarial(t) for t in output])


def run():
    output={'english':{doc:english(doc) for doc in (3,15)},
            'russian':{item['id']:russian(item) for item in json.loads(BIOGRAPHIES.read_bytes())}}
    for lang in ('english','russian'):
        for doc,record in output[lang].items():
            for name,profiles in record['profiles'].items():
                row=profiles['100/1' if lang=='english' else '1000/1']
                extra={label:(vals['certain_classes'],round(vals['q'],7))
                       for label,vals in row.items() if isinstance(vals,dict)}
                print(lang,doc,name,row['classes'],round(row['pclean'],6),extra,profiles.get('wrong_fact_same'))
    with localcontext() as c:
        c.prec=50
        out=1-(1-D(1)/65_536_000)**65_536_000
        output['limit']=str(out)
        print('limit',out)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=HERE/'public.json')
    args=parser.parse_args()
    args.out.write_text(json.dumps(run(),indent=2)+'\n')
    print('KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main()
