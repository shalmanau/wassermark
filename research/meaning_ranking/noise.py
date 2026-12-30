"""Generate one localized training comparison, without lexical rules for any article."""
from collections import defaultdict
import re
WORD = re.compile(r"[а-яёА-ЯЁ]+")


def dictionary(rows):
    vocab = defaultdict(list)
    for a,b,n,m,high,q in rows:
        if high>=1 and q>=.65 and n+m>=5 and min(len(a),len(b))>=3 and a.islower() and b.islower():
            if ' 'in a or ' 'in b or '-'in a or '-'in b:continue
            if (a.startswith('не')!=b.startswith('не')):continue
            vocab[a].append(b)
            vocab[b].append(a)
    return vocab


def corrupt(s, table, kind, rng):
    terms=list(WORD.finditer(s))
    if not 6<=len(terms)<=36 or len(s)>340:
        return
    if kind==1:
        pool=[]
        for i,m in enumerate(terms):
            w=m.group()
            if w.islower() or (not i and w.istitle()):
                alts=table.get(w.lower().replace("ё","е"))
                if alts:pool.append((m,alts))
        if not pool:return
        mark,alts=rng.choice(pool)
        dst=rng.choice(alts[:8])
        if mark.group()[0].isupper():dst=dst.capitalize()
        a,b = mark.span()
    else:
        for _ in range(12):
            left=rng.choice((1,1,1,2,2,3,4))
            right=rng.choice((1,1,1,2,2,3,4))
            size=left+right
            if size>len(terms)-1:continue
            i=rng.randrange(len(terms)-size+1)
            seg=terms[i:i+size]
            a,b=seg[0].start(),seg[-1].end()
            tokens=[v.group() for v in seg]
            if s[a:b]!=' '.join(tokens) or not all(t.islower() for t in tokens[1:]):continue
            title=tokens[0].istitle()
            if not tokens[0].islower() and (i or not title):continue
            tokens[0]=tokens[0].lower()
            new=tokens[left:]+tokens[:left]
            if title:new[0]=new[0].capitalize()
            dst=' '.join(new)
            if s[a:b]!=dst:break
        else:return
    return (s,s[:a]+dst+s[b:],a,b,a,a+len(dst),kind)
