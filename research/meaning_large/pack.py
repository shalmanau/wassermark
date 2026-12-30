"""Pack only public research pairs, never application requests."""
import json
from pathlib import Path
import sys
from scripts.pack_kernel import build

FOLDER=Path('research/meaning_large')


def records(work):
    jobs=[]
    doc=0
    sent={}
    for i,r in enumerate(map(json.loads, (work/'judge.jsonl').read_text().splitlines())):
        if r['kind']=='control':
            doc+=1
            sent.setdefault(r['doc'],[]).append(r['s'])
        if r['kind'] not in ('lex','control'):continue
        jobs.append(['j/'+str(i),r['s'],r['t']])
    assert doc==124
    for group,file in [('dev','s90_dev.json'),('transfer','fresh2pairs.json')]:
        for r in json.loads((work/'syntax'/file).read_bytes()):
            jobs.append([group+'/'+r['id'],r['from'],r['to']])
    docs=list(map(json.loads,(work/'span_proposals.jsonl').read_text().splitlines()))
    assert len(docs)==6
    for r in docs:
        offsets=[]
        start=0
        for s in sent[r['id']]:
            start=r['text'].index(s,start)
            offsets.append((start,s))
            start+=len(s)
        for i,z in enumerate(r['options']):
            x=z['focus']
            a,b=x['start'],x['end']
            val=z['alt'].capitalize() if x['title'] else z['alt']
            for start,s in offsets:
                if start<=a<b<=start+len(s):
                    jobs.append(['s/'+r['id']+'/'+str(i),s,s[:a-start]+val+s[b-start:]])
                    break
    return jobs


if __name__=='__main__':
    dest,work,account=sys.argv[1:]
    data=Path(dest).parent/'m102_input.json'
    jobs=records(Path(work))
    print(len(jobs))
    data.write_text(json.dumps(jobs,ensure_ascii=False))
    build(Path(dest),account,'wassermark-local-large',str(FOLDER/'pilot.py'),[str(FOLDER/'model.json')],
          [],deps=['transformers==4.57.6','sentencepiece>=0.2'],data={'jobs.json':data})
