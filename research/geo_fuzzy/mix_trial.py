"""One publicly seeded F5mix implementation and exhaustive finite checks."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from struct import pack
import sys
import time

from wassermark import cities as c
from . import f5
from .mix_reader import MixedReader
from .balanced_check import edits
from .balanced import SHAPES


SEED=635021


def audit():
    start=time.process_time_ns()
    reader=MixedReader.demo(SEED)
    summary=dict(seed=SEED,init_ms=round((time.process_time_ns()-start)/1e6,5),modes=[])
    for j,(n,s,m,_) in enumerate(c.TABLES):
        digest=sha256()
        pairs=set()
        records=Counter()
        for slot in range(m):
            value=slot if j else None
            places=reader.encode(8*j,value)
            digest.update(pack("<4H",*places))
            for x,y in combinations(sorted(places),2):
                k=x*c.COUNT+y
                assert k not in pairs
                pairs.add(k)
            hit=reader.read(places)
            assert hit.detected and (hit.bits,hit.value)==(8*j,value)
            if slot in (0,m-1):
                for t,lang in enumerate(c.LANGS):
                    original=reader.write(8*j,value,lang=lang)
                    for kind,body in edits(original,places,j,t):
                        z=reader.detect(body)
                        assert z.detected and (z.bits,z.value)==(8*j,value)
                        assert z.p==reader.read(c.extract(body)).p
                        records[kind]+=1
        assert len(pairs)==m*6
        for a,b in SHAPES:
            root=c.OFFSETS[j]
            group=(*range(root,root+a),*range(root+n,root+n+b))
            text=" ".join(c.vocabulary()[0][i]["names"][0] for i in group)
            menu,=f5.menus(text)
            assert menu.exact and menu.mode==j
            assert menu.price(menu.tail[menu.hits],False)==c.price(j,a,b)
        summary["modes"].append(dict(bits=j*8,words=m,pairs=len(pairs),
                                      digest=digest.hexdigest(),text=records))
        print(j,m,len(pairs),sum(records.values()),flush=True)
    return summary


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps(audit(),indent=2,allow_nan=False)+"\n")
