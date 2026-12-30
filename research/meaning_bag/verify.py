"""Cross-check the on-site reader on previous direct and punctation-free packets."""
from collections import Counter
import json
from pathlib import Path
import sys

from wassermark.meaning_bag import read,codecs
from wassermark.meaning_sparse import Found
from .assay import variants,HERE


def check(w):
    if len(codecs())!=3:raise RuntimeError('install bchlib==2.1.3')
    results={}
    for folder in ('teacher-packets','long-packets','boundary','minimal','bag'):
        c=Counter()
        for f in sorted((w/folder).glob('wiki-*.json')):
            d=json.loads(f.read_text())
            if not ('text' in d and 'edits' in d):continue
            mail=f.stem.split('-')[-1]
            text=d['text']
            x=read(text)
            c['trials']+=1
            if isinstance(x,Found) and not x.tentative and x.message==mail and not x.corrected:c['correct']+=1
            else:c['rejected']+=1
            if folder=='bag':
                for _,attack in variants(text,int(f.stem.split('-')[-2])):
                    r=read(attack)
                    c['modified']+=1
                    if isinstance(r,Found) and not r.tentative and r.message==mail:c['recovered']+=1
                    elif isinstance(r,Found) and not r.tentative:c['wrong']+=1
                    else:c['absent']+=1
        results[folder]=dict(c)
        print(folder,dict(c),flush=True)
    (HERE/'verify.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':check(Path(sys.argv[1]))
