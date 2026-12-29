"""Audit R6 with the exact same documents and keys as the R5 deployment screen."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from scipy.stats import binomtest

from wassermark.combined import CombinedReader
from wassermark.entities import extract
from wassermark.joint_reader import JointKey, JointReader
from wassermark.prose_generate import vocabulary
from research.combined.negative import groups, ALPHAS, KEYS

HERE=Path(__file__).parent


def label(hit):
    return hit.detected,hit.bits,hit.value,hit.reason,hit.channels


def run(folder,tok,out):
    reference=json.loads((HERE.parent/"combined/negative.json").read_bytes())["groups"]
    tokenizer=vocabulary(tok)
    rows=[]
    for group,docs in groups(folder):
        for seed in KEYS:
            k=JointKey.demo(seed)
            old=CombinedReader(tokenizer,k)
            new=JointReader(tokenizer,k)
            old.detect(docs[0][0])
            new.detect(docs[0][0])
            times=[]
            counts={str(a):Counter() for a in ALPHAS}
            eligible=0
            for text,_ in docs:
                tic=time.process_time_ns()
                scores=new.evaluate(text)
                issued={a:scores.decide(a) for a in ALPHAS}
                times.append((time.process_time_ns()-tic)/1.e6)
                original=old.evaluate(text)
                if scores.costs.entities:
                    exact=new.extend(original,extract(text))
                    eligible+=1
                else:
                    exact=original
                for a in ALPHAS:
                    c=counts[str(a)]
                    b=original.decide(a)
                    middle=exact.decide(a)
                    after=issued[a]
                    c["r5"]+=b.detected
                    c["r6"]+=after.detected
                    c["different_rule"]+=label(b)!=label(middle)
                    c["different_s18"]+=label(middle)!=label(after)
                    c["conflict"]+=after.reason=="conflict"
                    c["entity_hit"]+="entities" in after.channels
            ref=next(r for r in reference if (r['group'],r["key"])==(group,seed))
            stats=[]
            for a in ALPHAS:
                c=counts[str(a)]
                assert c["r5"]==ref['levels'][str(a)]['support']
                n=len(docs)
                k=c["r6"]
                stats.append(dict(alpha=a,n=n,**dict(c),ci=list(binomtest(k,n,a).proportion_ci()),
                    p_adjusted=min(1.,24*binomtest(k,n,a,alternative="greater").pvalue)))
            med,p95=map(float,np.percentile(times,[50,95]))
            rows.append(dict(group=group,seed=seed,eligible=eligible,stats=stats,
                             median_cpu_ms=med,p95_cpu_ms=p95))
            print(group,seed,eligible,round(p95,2),[[s['r6'],s['different_rule'],s['different_s18']]
                                                   for s in stats],flush=True)
            out.write_text(json.dumps(dict(groups=rows),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("folder","tok","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
