"""A distinct SciQ reserve group with long reference material for R2."""
import argparse
import hashlib
import json
from pathlib import Path
from research.qwen.prepare import EXCLUDE, normalize, read

HERE=Path(__file__).parent
SHORT = ('In one short paragraph of about 50 words explain the answer to the science question. '
         'Start with the direct answer. Use only facts from the reference, in your own words. '
         'Give no title or list. Avoid repetition. End with a complete sentence.')
LONG = ('Write a detailed science explanation in natural English for a curious student. '
        'Start with the direct answer, then explain the underlying mechanism step by step in connected prose. '
        'Use the relevant evidence and examples in the reference, in your own words. '
        'Use about 220 words in three paragraphs. Give no title or list. '
        'Do not repeat yourself or mention the reference. End with a complete sentence.')


def materialize(root, reserve, out):
    src = json.loads((HERE.parent/'qwen'/'sources.json').read_bytes())['files']['reserve']
    assert hashlib.sha256(reserve.read_bytes()).hexdigest() == src['sha256']
    data=read(root,'train')
    examples=[]
    for row in map(json.loads,reserve.read_text().splitlines()):
        item=data[int(row['source'].split('/')[-1])]
        assert row['prompt']==item['question'].strip() and row['answer']==item['correct_answer'].strip()
        text=' '.join((item['support'] or '').split())
        if not (230<=len(text.split())<=390) or EXCLUDE.search(text) or EXCLUDE.search(row['prompt']):
            continue
        if ' '+normalize(row['answer'])+' ' not in ' '+normalize(text)+' ':
            continue
        examples.append(dict(**row,support=text))
    if len(examples)<102:
        raise ValueError(f'not enough examples ({len(examples)})')
    out.mkdir(exist_ok=True,parents=True)
    stats=dict(eligible=len(examples),short=SHORT,long=LONG,files={})
    for start,length,name in [(0,6,'pilot'),(6,24,'development'),(30,72,'check')]:
        rows=examples[start:start+length]
        text=''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rows).encode()
        (out/(name+'.jsonl')).write_bytes(text)
        stats['files'][name]=dict(start=start,n=length,sha256=hashlib.sha256(text).hexdigest())
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','reserve','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--record',action='store_true')
    a=p.parse_args()
    result=materialize(a.root,a.reserve,a.out)
    config=HERE/'sources.json'
    if a.record and not config.exists():
        config.write_text(json.dumps(result,indent=2)+'\n')
    assert result==json.loads(config.read_bytes())
    print(result['eligible'],result['files']['pilot'])
