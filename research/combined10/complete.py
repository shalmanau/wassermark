"""Fresh controls on disconnected but unambiguous exercises. Include all earlier checks."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import binomtest
from wassermark.exercise_reader import CompleteExerciseReader as Reader,ExerciseKey,NestedScores,complete_request
from wassermark import grammar_verb as gv
from .local import compare,check_attempts
from .attempts import positive,negative,HERE,LEVELS
from .archive import run


def disconnected():
    rng=np.random.default_rng(635011)
    extra=" "+" ".join(["well"]*18)+" "
    assert not any(gv.extract(extra))
    records=[]
    readers=[(seed,Reader(None,ExerciseKey.demo(seed))) for seed in (635021,635023,635029)]
    n=12000
    hits=np.zeros((len(readers),2),dtype=int)
    for i in range(n):
        row=rng.integers(gv.CAPACITY)
        terms=[v["en"] for v in gv.ge.concepts(row[:6])]+[gv.ACTIONS[row[-1]][0]]
        text=extra.join(terms+[terms[0]])
        for j,(_,r) in enumerate(readers):
            s=r.evaluate(text)
            assert isinstance(s,NestedScores)
            for k,level in enumerate(LEVELS):
                hits[j,k]+=s.decide(level).detected
    for j,(key,_) in enumerate(readers):
        for k,level in enumerate(LEVELS):
            b=int(hits[j,k])
            p=binomtest(b,n,level,alternative='greater').pvalue
            records.append(dict(seed=key,level=level,k=b,n=n,ci=list(binomtest(b,n).proportion_ci()),adjusted=min(1.,6*p)))
    (HERE/"complete_dispersed.json").write_text(json.dumps(records,indent=2)+"\n")
    print(hits.tolist(),flush=True)


if __name__=="__main__":
    cmd=sys.argv[1]
    args=list(map(Path,sys.argv[2:]))
    if cmd=="positive":
        positive(HERE/"complete_positive.json",factory=Reader)
        check_attempts(HERE/"complete_extra.json",factory=Reader)
    elif cmd=="negative":
        negative(HERE/"complete_negative.json",factory=Reader)
        disconnected()
    elif cmd=="archive":
        run(*args,HERE/"complete_archive.json",factory=Reader,eligible=complete_request)
    elif cmd=="compare":
        compare(*args,HERE/"complete_new.json",factory=Reader,request=complete_request)
    else:
        raise ValueError("Unknown command")
