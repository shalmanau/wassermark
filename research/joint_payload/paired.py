"""One reader and one family correction across the common R2L/S outputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from wassermark.wordcode import words
from wassermark.prose_payload import ProsePayload, select
from research.paired_prose.evaluate import variants
from research.walsh_clock.r2s import parameters
from .negative import load, KEYS, secret, ALPHAS

ARMS=("plain","local","local8","local16")
LENGTHS=(64,96,128,160,192)


def lines(file):
    return [json.loads(row) for row in file.read_text().splitlines()]


def inputs(root, family):
    seq=[r for r in lines(root/"length-1-v1"/"length"/(family+".jsonl"))
         if r["instruction"]=="long" and r["arm"] in ARMS]
    extra=[r for r in lines(root/"r2s-prose-v1"/"r2s"/(family+".jsonl"))
           if r["arm"] in ("plain","local8","local16")]
    base={r["source"]:r for r in seq if r["arm"]=="plain"}
    assert len(base)==6 and len(seq)==12 and len(extra)==18
    for r in extra:
        if r["arm"]=="plain":
            assert base[r["source"]]["ids"]==r["ids"]
            continue
        _,b,v=parameters(r["arm"],r["seed"]-97700)
        assert (r["bits"],r["payload"])==(b,v)
        seq.append(r)
    assert len({(r["source"],r["arm"]) for r in seq})==24
    return seq


def evaluate(rows, readers):
    report={str(a):{k:{} for k in ARMS} for a in ALPHAS}
    for r in rows:
        arm=r["arm"]
        reader=readers[r["key"]]
        text=r["text"]
        terms=words(text)
        ref=(r.get("bits",0),r.get("payload"))
        obs=list(variants(text, reader.local))
        obs.extend((f"p{n}"," ".join(terms[:n])) for n in LENGTHS if n<=len(terms))
        for kind,s in obs:
            predictions=reader.candidates(s)
            if kind=="clean":
                original=predictions
            if kind=="typed":
                assert original==predictions
            view=kind.split("_")[0]
            for a in ALPHAS:
                z=report[str(a)][arm].setdefault(view,Counter())
                d=select(predictions,alpha=a)
                outcome=("silent" if not d.detected else "false" if arm=="plain" else
                         "right" if (d.bits,d.value)==ref else "wrong")
                z["n"]+=1
                z[outcome]+=1
                if arm!="plain":
                    solo=predictions[ref[0]]
                    corr=solo.p<=a and solo.tied==1 and (not ref[0] or solo.guess==ref[1])
                    z["known_width"]+=int(corr)
    return report


def run(root,tok,out):
    tokenizer=load(tok)
    readers={k:ProsePayload(tokenizer,secret(k)) for k in KEYS}
    report={}
    for f in ("ar","fast"):
        report[f]=evaluate(inputs(root,f),readers)
        for a,g in report[f].items():
            for kind,z in g.items():
                print(f,a,kind,dict(z["clean"]),dict(z["forced"]),flush=True)
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","tok","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
