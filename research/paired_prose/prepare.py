"""Pin independent SciQ support passages without publishing their text."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from research.qwen.prepare import EXCLUDE, normalize, read


def materialize(root,reserve,out,offset,size):
    source = json.loads((Path(__file__).parents[1]/'qwen/sources.json').read_text())
    if hashlib.sha256(reserve.read_bytes()).hexdigest()!=source['files']['reserve']['sha256']:
        raise ValueError('wrong reserve file')
    full=read(root,'train')
    examples=[]
    for line in reserve.read_text().splitlines():
        r=json.loads(line)
        obj=full[int(r['source'].split('/')[-1])]
        assert r['prompt']==obj['question'].strip() and r['answer']==obj['correct_answer'].strip()
        support=' '.join((obj['support'] or '').strip().split())
        if not (45<=len(support.split())<=110):
            continue
        if EXCLUDE.search(support) or EXCLUDE.search(r['prompt']):
            continue
        if ' '+normalize(r['answer'])+' ' not in ' '+normalize(support)+' ':
            continue
        examples.append(dict(**r,support=support))
    group=examples[offset:offset+size]
    if len(group)!=size:
        raise ValueError('not enough prompts')
    body=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in group)
    out.write_text(body)
    print('eligible',len(examples),'first',group[0]['source'],'selected',len(group),
          'sha256',hashlib.sha256(body.encode()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','reserve','out']:
        p.add_argument(name,type=Path)
    p.add_argument('--offset',type=int,default=0)
    p.add_argument('--size',type=int,default=12)
    materialize(**vars(p.parse_args()))
