"""False reading frequencies for the full tentative and regular protocol."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

from research.meaning_studio.negatives import KEYS,documents,wilson
from wassermark.meaning_sparse import read_all


def run(news,output):
    data=list(documents(news))
    all_rows=[]
    for key in KEYS:
        t=time.monotonic()
        trials=[]
        stats={k:Counter() for k in ('ru','en','other','all')}
        for index,lang,text,n in data:
            got=read_all(text,key=key)
            if got:trials.append([index,lang,got.method])
            for group in ('all',lang if lang in ('ru','en') else 'other'):
                stats[group]['n']+=1
                if got:
                    stats[group][got.method]+=1
                    stats[group]['any']+=1
                    stats[group]['strong']+=int(not got.tentative)
        for group,v in stats.items():
            for kind in ('strong','any'):
                v[kind+'_wilson']=wilson(v[kind]/v['n'],v['n'])
        print(key,dict(stats['all']),round(time.monotonic()-t,3),flush=True)
        all_rows.append(dict(key=key.decode(),stats=stats,trials=trials))
        output.write_text(json.dumps(all_rows,indent=2)+'\n')


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
