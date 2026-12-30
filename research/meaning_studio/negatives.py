"""Public unmarked articles, no original text, links or user data in output."""
import hashlib
import json
from pathlib import Path
import math
import sys
import time

from research.abstract_s84.corpus import S75,select
from wassermark.meaning_text import SEED,decode,words


KEYS=(SEED,SEED+b'/test-1',SEED+b'/test-2')


def wilson(p,n):
    if not n:
        return None
    z=1.959963984540054
    den=1+z*z/n
    center=(p+z*z/2/n)/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [round(max(center-half,0),7),round(min(center+half,1),7)]


def documents(path):
    banned=S75|{int(r['id'].split('-')[1]) for r in select(path)}
    urls,hashes=set(),set()
    with path.open(encoding='utf-8') as f:
        for i,r in enumerate(map(json.loads,f)):
            if i in banned or r['url'] in urls:
                continue
            s='\n'.join(p.strip() for p in r['text'] if p.strip())
            if len(s)>30000:
                continue
            w=words(s)
            if len(w)<80:
                continue
            digest=hashlib.sha256(' '.join(w).encode()).digest()
            if digest in hashes:
                continue
            hashes.add(digest)
            urls.add(r['url'])
            yield i,r['lang'],s,len(w)


def measure(path):
    entries=list(documents(path))
    report={'unit':'whole articles','keys':[k.decode() for k in KEYS],'counts':{},'positives':[]}
    for key in KEYS:
        t=time.monotonic()
        stats={k:[0,0,0] for k in ('ru','en','other','all')}
        for i,lang,s,n in entries:
            result=decode(s,key=key)
            for k in (lang if lang in ('ru','en') else 'other','all'):
                row=stats[k]
                row[0]+=1
                row[1]+=bool(result)
                row[2]+=n
            if result:
                report['positives'].append(dict(key=key.decode(),article=i,language=lang,
                    profile='sentence' if result.protected else 'word',
                    corrected=result.corrected,bytes=len(result.message.encode())))
        secs=time.monotonic()-t
        vals={k:dict(n=n,false=y,words=w,rate=y/n,wilson95=wilson(y/n,n))
              for k,(n,y,w) in stats.items()}
        print(key,stats,round(secs,2),flush=True)
        report['counts'][key.decode()]=dict(sets=vals,seconds=secs)
    return report


if __name__=='__main__':
    out=measure(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
