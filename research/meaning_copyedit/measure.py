"""Count all preregistered attempts, including the writer's refusals."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import statistics
import sys
from .prepare import cases
from wassermark.meaning_bag import read
from wassermark.meaning_protocol import Conflict
from wassermark.meaning_text import words

HERE=Path(__file__).parent


def distance(x,y):
    # Unit-cost insert, delete, substitute on normalized words.
    v=list(range(len(y)+1))
    for i,a in enumerate(x,1):
        u=[i]
        for j,b in enumerate(y,1):
            u.append(min(u[-1]+1,v[j]+1,v[j-1]+int(a!=b)))
        v=u
    return v[-1]


def grade(text,m):
    r=read(text)
    if not r:return 'absent'
    if isinstance(r,Conflict):return 'conflict'
    return ('possible-' if r.tentative else '')+('exact' if r.message==m else 'wrong')


def sha(s):return sha256(s.encode()).hexdigest()


def measure(w):
    rows=[]
    for i,c in enumerate(cases(w)):
        name=f'{i:03}.txt'
        p=c['file']
        group=('E1' if c['group']=='test' else 'E3') if c['method']=='bag' else 'ordinary'
        row=dict(index=i,id=c['name'],group=c['group'],method=group,expected=c['message'],outcome='refused')
        rows.append(row)
        f=w/'proofread-out'/name
        if not p.exists():
            assert not f.exists()
            continue
        a=json.loads(p.read_text())['text']
        assert a==(w/'proofread'/name).read_text()
        assert grade(a,c['message'])=='exact'
        b=f.read_text()
        x,y=words(a),words(b)
        row.update(original=sha(a),edited=sha(b),changed=a.strip()!=b.strip(),words=len(x),
                   distance=distance(x,y),parity=sum(n%2 for n in (Counter(x)+Counter(y)).values()),
                   source=read(a).method,outcome=grade(b,c['message']))
    summaries={}
    for g,h in sorted(set((r['group'],r['method']) for r in rows)):
        tests=[r for r in rows if r['group']==g and r['method']==h]
        written=[r for r in tests if r['outcome']!='refused']
        changed=[r for r in written if r['distance']]
        stats=dict(total=len(tests),written=len(written),edited=sum(r['changed'] for r in written),
                 words_changed=len(changed),exact_changed=sum(r['outcome']=='exact' for r in changed),
                 exact=sum(r['outcome']=='exact' for r in written),
                 outcomes=dict(Counter(r['outcome'] for r in tests)),
                 median=statistics.median(r['distance'] for r in written),
                 unchanged=sum(not r['changed'] for r in written))
        print(g,h,stats)
        summaries[g+'-'+h]=stats
    (HERE/'result.json').write_text(json.dumps(dict(summaries=summaries,rows=rows),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':measure(Path(sys.argv[1]))
