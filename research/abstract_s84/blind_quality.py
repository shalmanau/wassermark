"""Form a blinded style/coverage packet for the first key, both widths."""
import sys
import json
from pathlib import Path
import random

from .trial import Cache,dump
from wassermark.abstract_code import split
from wassermark import abstract_blind as blind

work=Path(sys.argv[1])
cache=Cache(Path(sys.argv[2]))
payloads={r['id']:r['value'] for r in json.loads((work/'write.json').read_text())
          if r['method']=='blind' and r['seed']==2027}
packet=[]
for d in json.loads((work/'corpus.json').read_text()):
    src=split(' '.join(d['sentences']))
    v=cache(src)
    k=1+(len(src)-1)//2
    for bits in (4,8):
        ids=blind.encode(v,payloads[d['id']]%(1<<bits),bits,k,2027)
        packet.append(dict(id=d['id'],bits=bits,source=src,summary=' '.join(src[i] for i in ids)))
random.Random(8417).shuffle(packet)
dump(work/'blind_review.json',[dict(no=i,source=r['source'],summary=r['summary'])
                              for i,r in enumerate(packet)])
dump(work/'blind_mapping.json',[dict(no=i,id=r['id'],bits=r['bits']) for i,r in enumerate(packet)])
