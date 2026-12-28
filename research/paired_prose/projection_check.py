"""Compare complete re-encoding with the incremental projector, without a model."""
import argparse
import itertools
from pathlib import Path
import json
import statistics
import time
import numpy as np
from wassermark.local_race import LocalRace
from wassermark.projected_race import next_codes, ProjectedRace
from wassermark.prose_token import ProseToken
from wassermark.projector import QwenProjector


def trial(models, path, output):
    t = ProseToken(models/'Qwen3-0.6B',method='unigram',seed=0).tok
    rng = np.random.default_rng(1287)
    a = ProjectedRace(t,bytes(32))
    b = LocalRace(t,bytes(32))
    raw = [json.loads(l)['text'] for l in path.read_text().splitlines() if json.loads(l)['edit']=='clean']
    raw += ['Тень.','a','третьяТемаЖЁ','two 2026 года!?', 'ВТОРОЙ. fEw中文!','', 'происходит ... ', 'aБвc', 'Алло ']
    samples = [t.encode(s,add_special_tokens=False).ids for s in raw]
    frequent = np.unique(list(itertools.chain(*samples)))
    cache = {a:QwenProjector(a),b:QwenProjector(b)}
    comparisons=0
    start=time.process_time()
    for i in range(1200):
        ids=samples[i%len(samples)]
        pos=int(rng.integers(len(ids)+1))
        prefix = ids[:pos]
        candidates = np.concatenate((rng.choice(frequent,size=31),rng.integers(0,151700,32),[151643]))
        candidates[0]=ids[pos] if pos<len(ids) else 0
        race=[a,b][i%2]
        tested=cache[race](prefix,candidates)
        ref=next_codes(race,prefix,candidates)
        if tested!=ref:
            j=next(j for j,(x,y) in enumerate(zip(tested[1],ref[1])) if x!=y)
            raise AssertionError((i,j,prefix[-15:],int(candidates[j]),tested[1][j],ref[1][j]))
        comparisons+=len(candidates)
    print(comparisons,'matched',round(time.process_time()-start,3),flush=True)
    records={'ref':[], 'incremental':[]}
    for i in range(6):
        ids=samples[12+i%4]
        choices=[rng.choice(frequent,size=64).tolist() for j in range(len(ids))]
        optimized=QwenProjector(b)
        for method in (list(records) if i%2 else list(reversed(records))):
            start=time.process_time()
            count=0
            for j in range(len(ids)):
                if method=='ref':
                    next_codes(b,ids[:j],choices[j])
                else:
                    optimized(ids[:j],choices[j])
                count+=1
            records[method].append((time.process_time()-start)/count*1000)
    result=dict(comparisons=comparisons, mismatches=0, cpu_ms_per_step=records,
                medians={k:statistics.median(v) for k,v in records.items()})
    print(result['medians'])
    output.write_text(json.dumps(result,indent=2)+'\n')
    assert result['medians']['incremental']<result['medians']['ref']


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['models','path','output']:
        p.add_argument(name,type=Path)
    trial(**vars(p.parse_args()))
