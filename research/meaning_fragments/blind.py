"""Stratified reproducible subset for a rater who cannot see origin or scores."""
from pathlib import Path
import sys
import json
import random


def draw(w):
    rows=json.loads((w/'stage2-audit.json').read_text())
    def group(r):
        if r['qwen'] and r['t5']: return 'both'
        if r['qwen']>=2:return 'qwen'
        if r['t5']>=2:return 't5'
        return 'one'
    rng=random.Random(11853)
    subset=[]
    for name in ('both','qwen','t5','one'):
        pool=[r for r in rows if group(r)==name]
        subset+=rng.sample(pool,min(65,len(pool)))
    rng.shuffle(subset)
    print(len(subset))
    (w/'review118.jsonl').write_text(''.join(json.dumps({k:r[k] for k in ('id','s','t')},ensure_ascii=False)+'\n' for r in subset))


if __name__=='__main__':draw(Path(sys.argv[1]))
