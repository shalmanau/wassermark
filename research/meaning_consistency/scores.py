"""S100 statistics, larger is better. No fitting or reference to Qwen."""
from collections import Counter
from math import exp, isfinite
import re
import unicodedata


def parity(text):
    text = unicodedata.normalize('NFKC',text).casefold().replace('ё','е')
    return frozenset(t for t,n in Counter(re.findall(r'[^\W_]+',text)).items() if n%2)


def assess(a,b,c,d,nu,nv):
    """a=L(u|x), b=L(u|y), c=L(v|x), d=L(v|y). L is mean token log probability."""
    assert nu>0 and nv>0 and all(isfinite(x) and x<=1e-6 for x in (a,b,c,d))
    return dict(common=max(min(a,b),min(c,d)), worst=min(b-a,c-d),
                nmt=(exp(b-a)+exp(c-d))/2, total=min(nu*(b-a),nv*(c-d)))


def parts(row,outputs,table,visible):
    x,y = row['s'],row['t']
    u,v = outputs[x],outputs[y]
    a,b,c,d = [table[t] for t in ((x,u),(y,u),(x,v),(y,v))]
    en_x, en_y = visible[u],visible[v]
    same, same_tokens = en_x==en_y, u==v
    signal = parity(en_x) != parity(en_y)
    assert not (same and signal)
    if same_tokens:
        assert same and a==c and b==d
    return dict(id=row['id'],a=a,b=b,c=c,d=d,nu=len(u)+1,nv=len(v)+1,
                exact=same,exact_tokens=same_tokens,signal=signal)


def signal_classes(records, rows, outputs, visible):
    index={frozenset():0}
    for item,row in zip(records,rows,strict=True):
        assert item['id']==row['id']
        source=parity(visible[outputs[row['s']]])
        candidate=parity(visible[outputs[row['t']]])
        delta=source^candidate
        assert item['signal']==bool(delta)
        item['delta_class']=index.setdefault(delta,len(index))
    return len(index)-1
