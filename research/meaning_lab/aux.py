"""Small-model signals computed on the same development pairs as the frozen judge."""
from pathlib import Path
import sys
import json
from time import perf_counter

def rate(pairs, root, target):
    from research.semantic_s80.nli import NLI
    from research.meaning_lab.grammar import rate as acceptability
    data=[json.loads(line) for line in pairs.read_text().splitlines()]
    result=[{} for _ in data]
    texts=set(r[k] for r in data for k in ('s','t'))
    start=perf_counter()
    for name in ('tiny','mini','base'):
        net = NLI(root/'s80',name)
        for i,r in enumerate(data):
            v=net(r['s'],r['t'])
            result[i][name]=round(v['entailment'],5)
        del net
        print(name,len(result),round(perf_counter()-start,1),flush=True)
        target.write_text(json.dumps(result)+'\n')
        if name=='tiny':
            table=acceptability(texts,root/'m87/rucola')
            for i,r in enumerate(data):
                result[i].update(g0=round(table[r['s']],5),g1=round(table[r['t']],5))
            target.write_text(json.dumps(result)+'\n')
            print('rucola',round(perf_counter()-start,1),flush=True)

if __name__=='__main__':rate(*map(Path,sys.argv[1:4]))
