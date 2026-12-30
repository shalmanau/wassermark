"""Apply the S101 reading protocol to the short profile on the identical texts."""
from pathlib import Path
import json
import sys
import time
from research.meaning_studio.negatives import KEYS,documents,wilson
from wassermark.meaning_text import _Profile,_pieces,_decode
from wassermark.meaning_short import short_value


def run(source):
    entries=list(documents(source))
    all_keys=[]
    for key in KEYS:
        t=time.monotonic()
        trials=[]
        table={g:[0,0,0] for g in ('ru','en','other','all')}
        for index,lang,text,n in entries:
            p=_pieces(text)
            strong=bool(_decode(p,key))
            weak=not strong and short_value(_Profile(p,False,key).value()) is not None
            if weak or strong:trials.append([index,lang,'normal' if strong else 'short'])
            for group in ('all',lang if lang in ('ru','en') else 'other'):
                row=table[group]
                row[0]+=1
                row[1]+=strong
                row[2]+=weak
        report={g:dict(n=n,strong=a,short=b,rate=(a+b)/n,wilson95=wilson((a+b)/n,n))
                  for g,(n,a,b) in table.items()}
        print(key,report['all'],round(time.monotonic()-t,2),flush=True)
        all_keys.append(dict(key=key.decode(),results=report,trials=trials))
    return all_keys


if __name__=='__main__':
    records=run(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(records,indent=2)+'\n')
