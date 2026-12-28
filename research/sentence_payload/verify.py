"""Finite mechanical check of all single- and double-symbol errors for S9."""
import argparse
from itertools import chain
import json
from math import comb
from pathlib import Path
from wassermark.sentence_payload import SentencePayload, WIDTHS


def errors(c):
    yield 0, 0
    for i in range(32):
        for z in range(1,32):
            a=c.column(i,z)
            yield a, 1
            if c.t==2:
                for j in range(i):
                    for y in range(1,32):
                        yield a^c.column(j,y), 2


def check(mode,alpha):
    c=SentencePayload(bytes(range(38)), protection=mode, alpha=alpha)
    prefixes,seen=set(),set()
    for b,v in chain([(0,None)],((8,j) for j in range(256)),((16,j) for j in range(65536))):
        x,w=c.center(v,b)
        prefix=x%(1<<c.short)
        assert prefix not in prefixes and (x,w) not in seen
        if w==c.short:
            prefixes.add(prefix)
        seen.add((x,w))
        assert not ((x^c._offset) & c.tag)
        result=c.read_vector(x | ((1<<c.long)-(1<<w)))
        assert result.detected and (result.bits,result.value,result.distance)==(b,v,0)
    assert len(seen)==65793 and len(prefixes)==257
    used=bytearray(1<<c.header)
    for i,(delta,weight) in enumerate(errors(c)):
        s=delta&c.tag
        assert not used[s] and c.error(s)==(delta,weight)
        used[s]=1
        b,v=[(0,None),(8,0),(16,1234)][i%3]
        x,w=c.center(v,b)
        result=c.read_vector((x | ((1<<c.long)-(1<<w)))^delta)
        assert result.detected and (result.bits,result.value,result.distance)==(b,v,weight)
    n=sum(comb(32,k)*31**k for k in range(c.t+1))
    assert used.count(1)==n
    assert sum(bool(row) for row in c._repair)==n-1
    assert c.false_alarm==n*(257/2**c.short+65536/2**c.long)
    return dict(mode=mode,alpha=alpha,d=c.short,D=c.long,centers=len(seen),
                errors=n,size=c.false_alarm,table_bytes=c._repair.itemsize*len(c._repair))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    path=p.parse_args().out
    rows=[]
    for config in WIDTHS:
        row=check(*config)
        print(row,flush=True)
        rows.append(row)
    path.write_text(json.dumps(rows,indent=2)+"\n")
