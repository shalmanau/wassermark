"""Re-run the same public inputs through the explicit fast_scores option."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import time

from research.score_powers.check import checked_data,read,SEED,LEVELS
from wassermark.combined import CombinedKey,CombinedReader
from wassermark.prose_generate import vocabulary


def run(corpus,tokenizer,out):
    tok = vocabulary(tokenizer)
    texts,probes,_,source = checked_data(corpus,tok)
    key = CombinedKey.demo(SEED)
    current = CombinedReader(tok,key)
    fast = CombinedReader(tok,key,fast_scores=True)
    same = n = 0
    delta = 0.
    for group in texts.values():
        for text in group:
            x,p = read(current,text)
            y,q = read(fast,text)
            same += sum(a==b for a,b in zip(x,y,strict=True))
            n += len(x)
            delta = max(delta,abs(p-q))
    if same!=n or n!=512*6:
        raise AssertionError('R5 decisions differ')
    info = dict(key=SEED,source=source,compatible=n,max_abs_prose_p=delta,
                cache=fast.prose.score_law.cache_info(),long={})
    print('decisions',same,'of',n,'largest change',delta,flush=True)
    for name,(text,units,parts) in probes.items():
        reader = CombinedReader(tok,key,fast_scores=True)
        checks,cold,hot = [],[],[]
        for _ in range(5):
            reader.prose.score_law.clear()
            for group in (cold,hot):
                start = time.process_time_ns()
                response = reader.detect(text)
                group.append((time.process_time_ns()-start)/1.e6)
                checks.append(response)
        if not all(d==checks[0] for d in checks):
            raise AssertionError('repeat mismatch')
        info['long'][name] = dict(units=units,parts=parts,cold_ms=cold,hot_ms=hot,
                                cache=reader.prose.score_law.cache_info())
        print(name,units,'median cold and repeat, max repeat',
              round(statistics.median(cold),2),round(statistics.median(hot),2),round(max(hot),2),
              flush=True)
    out.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('corpus','tokenizer','out'):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
