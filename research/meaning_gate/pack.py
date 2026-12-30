"""Frozen offline public research data only. Do not mix in web requests."""
from pathlib import Path
import json
import sys
from scripts.pack_kernel import build
from research.meaning_large.pack import records


def collect(w):
    items=records(w)
    assert len(items)==3637
    for path in sorted((w/'bank2').glob('*.json')):
        if path.name=='metrics.json':continue
        r=json.loads(path.read_text())
        items.extend([f'b/{path.stem}/{i}',q['s'],q['t']] for i,q in enumerate(r['records']))
    for r in json.loads((w/'large/grade.json').read_text()):
        items.append(['l/'+r['id'],r['source'],r['alternative']])
    out=[]
    for j,s,t in items:
        if len(s)+len(t)<=1024:out.append([j,s,t])
    assert len(set(x[0] for x in out))==len(out)
    return out


if __name__=='__main__':
    dest,work,account=sys.argv[1:]
    data=Path(dest).parent/'m114_input.json'
    jobs=collect(Path(work))
    print(len(jobs))
    data.write_text(json.dumps(jobs,ensure_ascii=False))
    build(Path(dest),account,'wassermark-phrase-quality','research/meaning_gate/run.py',
          ['research/meaning_gate/models.json','research/meaning_large/pilot.py','research/meaning_large/model.json'],
          [],deps=['transformers==4.57.6','sentencepiece>=0.2'],data={'pairs.json':data})
