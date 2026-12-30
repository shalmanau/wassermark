"""Find failures hidden by apparent capacity. Does not publish the source."""
from collections import Counter
import json
from pathlib import Path
import sys

from wassermark import meaning_text as mt
from wassermark.meaning_select import capacity
from wassermark.meaning_protocol import read
from wassermark.word_payload import BinaryBasis


def summary(folder,output):
    rows=json.loads((folder/'s115.json').read_text())
    edits={r['id']:r['edits'] for r in map(json.loads,(folder/'longdata/edits.jsonl').read_text().splitlines())}
    result=[]
    for row in rows:
        key=row['id']
        s=row['text']
        p=mt._pieces(s)
        records=[mt.Edit(**r) for r in edits[key]]
        item=dict(id=key,groups=p.n,edits=len(records),profiles={})
        for protected in (True,False):
            profile=mt._Profile(p,protected,mt.SEED)
            width=mt.width_for('036cf7c6aea61b1f',p.n,protected)
            opts,_=mt._options(p,profile,records,width)
            basis=BinaryBasis()
            rank=sum(bool(basis.add(e.delta,i)) for i,e in enumerate(opts))
            item['profiles']['A' if protected else 'B']=dict(width=width,rank=rank,
                variants=round(capacity(opts),3))
        path=folder/'longdata'/(key+'-packet.json')
        successes=Counter()
        if path.exists():
            for mail,q in json.loads(path.read_text()).items():
                if len(mail)!=16:continue
                got=read(q['text'])
                assert got.message==mail and not got.tentative
                successes[got.method]+=1
                for e in q['edits']:
                    successes['year' if 'year' in e['kind'] else 'other']+=1
        item['verified']=successes
        result.append(item)
    output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':summary(*map(Path,sys.argv[1:]))
