"""Profile long documents before imposing any additional model constraints."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
import time
from dataclasses import asdict

from .prepare import documents,all_edits
from research.meaning_length.bench import messages
from wassermark.meaning_protocol import read,choose,protected
from wassermark.meaning_text import estimate,_pieces
from wassermark.meaning_style import filtered,guarded


def run(w,output):
    bank=all_edits(w)
    rows=[]
    private=w/'direct'
    private.mkdir(exist_ok=True)
    for r in documents(w):
        s=r['text']
        key=r['id']
        options=filtered(s,bank[key])
        row=dict(id=key,words=r['words'],groups=_pieces(s).n,raw=len(bank[key]),
                 count=len(options),bound=round(estimate(s,options),3),
                 kinds=Counter(e.kind for e in options),packets={})
        for msg in messages():
            t0=time.monotonic()
            packet=guarded(s,options,lambda opts: protected(s,msg,opts) or choose(s,msg,opts))
            if packet:
                got=read(packet.text)
                assert got.message==msg and not got.tentative
                assert read(' '.join(packet.text.upper().replace('Ё','Е').split())).message==msg
                data=dict(profile=got.method,width=packet.width,changes=len(packet.edits),
                          year=sum('year' in e.kind for e in packet.edits),
                          sha=sha256(packet.text.encode()).hexdigest())
                (private/(key+'-'+msg+'.json')).write_text(json.dumps(asdict(packet),ensure_ascii=False))
            else:data=dict(profile=None)
            data['seconds']=round(time.monotonic()-t0,3)
            row['packets'][msg]=data
        print(key,r['words'],row['bound'],''.join(v['profile'] or '-' for v in row['packets'].values()),flush=True)
        rows.append(row)
        output.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
