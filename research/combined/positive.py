"""Re-read already planned structural edits, no retries or key search."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from functools import lru_cache
import itertools
import json
from pathlib import Path
import numpy as np

from wassermark.combined import CombinedKey, CombinedReader, write_order
from wassermark.paired_examples import select
from wassermark.prose_generate import vocabulary
from wassermark.sentence_bytes import _bytes
from wassermark.wordcode import lexical_text
from research.sentence_bytes.pilot import cases
from research.sentence_bytes.common import source,NAMES,SEEDS
from research.rewriting.editorial import render as editorial
from research.paired_examples.screen import render as example

HERE = Path(__file__).parent


def list_cases(key,reader):
    items = (HERE.parent/"payload_wide/example.txt").read_text().splitlines()
    for bits,number in ((0,None),(8,0),(8,255),(16,0),(16,2026),(16,65535)):
        lines = write_order(key,items,value=number,bits=bits)
        yield "clean",bits,number,"\n".join(lines)
        yield "typed",bits,number,"\n".join(f"{i+1}) {lexical_text(s).upper()}"
                                             for i,s in enumerate(lines))
        for i in range(len(lines)):
            changed = lines[:i]+["Планета движется по орбите вокруг звезды."]+lines[i+1:]
            yield "replace",bits,number,"\n".join(changed)


def sentence_cases(key,reader):
    for name in NAMES:
        rows,alt = source(name)
        prepared = reader.editorial.prepare(rows)
        for label,value,bits in cases():
            data = _bytes(value,bits)
            made = prepared.encode(value,bits=bits)
            width, number = len(data)*8,int.from_bytes(data,"big") if data else None
            if not made:
                yield "unavailable",width,number,None
                continue
            lines = editorial(rows,made)
            yield "clean",width,number," ".join(lines)
            for i,s in enumerate(alt):
                yield "replace",width,number," ".join(lines[:i]+[s]+lines[i+1:])


def measurements(seed,key,reader):
    for d,bits in itertools.product(range(3),(0,8,16)):
        n = int(np.random.default_rng([631650,seed,d]).integers(65536))
        value = n%(1<<bits) if bits else None
        pair = select(d,key.examples,bits,value)
        yield "clean",bits,value,example(d,pair)
        for mode in ("delete","replace"):
            for i in range(6):
                yield mode,bits,value,example(d,pair,mode,i)


def run(tok,out):
    v = vocabulary(tok)
    counts = defaultdict(Counter)
    skipped = Counter()
    for channel,seeds in (("order",SEEDS), ("examples",range(631611,631635)),("editorial",SEEDS)):
        for seed in seeds:
            k = CombinedKey.demo(seed)
            reader = CombinedReader(v,k)
            cases_for_key = (measurements(seed,k,reader) if channel == "examples" else
                             list_cases(k,reader) if channel == "order" else sentence_cases(k,reader))
            for variant,bits,value,text in cases_for_key:
                if text is None:
                    skipped[channel,bits] += 1
                    continue
                scores = reader.evaluate(text)
                for alpha in (.001,.01):
                    single = [r for r in scores.structured if r.name == channel and r.p <= alpha]
                    assert len(single)==1 and (single[0].bits,single[0].value)==(bits,value)
                    for rule in ("any","equal","support"):
                        g = scores.decide(alpha,rule=rule)
                        c = counts[channel,variant,alpha,rule]
                        if not g.detected:
                            c[g.reason] += 1
                        elif (g.bits,g.value)==(bits,value):
                            c["correct"] += 1
                        else:
                            c["wrong"] += 1
            print(channel,seed,"checked",flush=True)
    records = dict(rows=[dict(channel=c,variant=v,alpha=a,rule=r,n=sum(x.values()),**dict(x))
                         for (c,v,a,r),x in counts.items()],
                   unavailable=[dict(channel=c,bits=b,n=x) for (c,b),x in skipped.items()])
    out.write_text(json.dumps(records,indent=2)+"\n")
    for row in records["rows"]:
        if row["alpha"]==.001 and row["rule"]=="support":
            print(row)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("tok",type=Path)
    p.add_argument("out",type=Path)
    run(**vars(p.parse_args()))
