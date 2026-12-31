from pathlib import Path
import json,random,hashlib
from wassermark.meaning_editor import sentences
from research.meaning_multiview.joint import cached
import csv,sys
from collections import Counter
HERE=Path(__file__).parent
w=Path(sys.argv[1])
folder=w/'blind126'
folder.mkdir(exist_ok=True)
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
pub=[];keys={}
def record(source,out,kind,link):
 code=digest('z9876'+link)[:9]
 pub.append(dict(code=code,kind=kind,original=source,result=out))
 keys[code]=link
r=json.loads((w/'t5cpu/packet.json').read_text())
doc=json.loads((w/'joint.json').read_text())[2]
s=doc['text']
for j,(a,x) in enumerate(sentences(s)):
 v=x
 for e in reversed(r['edits']):
  if a<=e['start']<a+len(x):v=v[:e['start']-a]+e['text']+v[e['end']-a:]
 if x!=v:record(x,v,'revision','R-'+str(j))
ps=[s for _,s in sentences(r['text'])]
pview=dict(map(json.loads,(w/'t5cpu/P1.jsonl').read_text().splitlines()))
views=[('P1',lambda s:pview[digest(s)]),('E',cached(w,'1',doc)),('T',cached(w,'3',doc))]
sample=random.Random(126).sample(range(len(ps)),50)
for label,fn in views:
 ref=' '.join(fn(s) for s in ps)
 assert ref==(w/'t5cpu'/(label+'.txt')).read_text()
 for j in sample:record(ps[j],fn(ps[j]),'transfer',label+'-'+str(j))
for doc in json.loads((w/'test.json').read_text()):
 name=doc['id']
 alt=w/('teacher-attacks/'+name+'-wide.txt')
 if not alt.exists():continue
 record(doc['text'],alt.read_text(),'long-revision','wide-R-'+name)
 record(alt.read_text(),(alt.with_name(name+'-wide-translate.txt')).read_text(),'long-transfer','wide-E-'+name)
random.Random(6259).shuffle(pub)
(folder/'inputs.jsonl').write_text(''.join(json.dumps(a,ensure_ascii=False)+'\n' for a in pub))
(w/'labels126.json').write_text(json.dumps(keys,ensure_ascii=False))
rows=list(csv.DictReader((HERE/'ratings.tsv').open(),delimiter='\t'))
assert len(keys)==len(pub)==237 and [r['code'] for r in rows]==[x['code'] for x in pub]
result=dict(sha256=digest((folder/'inputs.jsonl').read_text()),links=keys,summary={})
def split(k):return k[:6] if k.startswith('wide-') else k.split('-')[0]
for mode in ('R','E','T','P1','wide-R','wide-E'):
    tests=[r for r in rows if split(keys[r['code']])==mode]
    levels=[max(int(r[k]) for k in ('meaning','grammar','style')) for r in tests]
    result['summary'][mode]=dict(n=len(tests),serious=levels.count(2),no_issues=levels.count(0),
        **{k:dict(Counter(r[k] for r in tests)) for k in ('meaning','grammar','style')})
    print(mode,result['summary'][mode])
(HERE/'quality.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
