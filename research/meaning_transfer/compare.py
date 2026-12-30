"""Agreement with the S91 teacher on a fixed-size lexical proposal list."""
import json
from pathlib import Path
import sys


def load(work):
    rows = [json.loads(x) for x in (work/'judge.jsonl').read_text().splitlines()]
    for x in map(json.loads,(work/'teacher'/'scores.jsonl').read_text().splitlines()):
        rows[x['i']][x['metric']] = x['value']
    scores = json.loads((work/'judge_rank.json').read_bytes())
    transfer = json.loads((work/'judge_transfer.json').read_bytes())
    t5 = {i:(a,b) for i,a,b in map(json.loads,(work/'t5_scores.jsonl').read_text().splitlines())}
    identity = {r['s']:t5[i][0] for i,r in enumerate(rows) if r['kind']=='control'}
    for i,r in enumerate(rows):
        if r['kind']!='lex':
            continue
        r.update(id=i,s93=scores[i],s94=min(transfer[str(i)]),
                 t5=t5[i][0]-identity[r['s']],back=t5[i][1]-identity[r['s']])
        yield r


def run(work,output):
    rows=list(load(work))
    results={'n':len(rows),'groups':{}}
    for size in (28,100):
        for metric in ('s93','s94','t5','back'):
            subset=sorted(rows,key=lambda r:-r[metric])[:size]
            results['groups'][metric+'_'+str(size)]={
                'same':sum(r['same']>0 for r in subset),
                'smooth':sum(r['smooth']>0 for r in subset),
                'both':sum(r['same']>0 and r['smooth']>0 for r in subset),
                'ids':[r['id'] for r in subset]}
    output.write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
