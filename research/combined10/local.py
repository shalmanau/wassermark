"""R10b with the same and fresh controls. Score the unchanged full text after routing."""
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np
from wassermark.exercise_reader import LocalExerciseReader as Reader,ExerciseKey,NestedScores,local_request
from wassermark.grammar_structure import support
from wassermark.daylight_reader import CautiousReader
from wassermark.prose_generate import vocabulary
from wassermark import grammar_verb as gv
from research.creative_events.workload import specification
from research.word_calibration.data import digest,GROUPS
from .attempts import positive,negative,variant_words,KEYS,LEVELS,HERE
from .archive import run,triple


def check_attempts(out,*,factory=Reader):
    rng=np.random.default_rng(634979)
    results=Counter()
    for seed in (634981,634987,634993):
        r=factory(None,ExerciseKey.demo(seed))
        for lang,filler in (("ru","так"),("en","well")):
            extra=" ".join([filler]*18)+"."
            assert not any(gv.extract(extra))
            for j in range(100):
                bits=8*(j%3)
                value=int.from_bytes(rng.bytes(j%3),"big") if bits else None
                text=r.grammar.write(bits,value,lang=lang,rng=rng)
                results['attempts']+=1
                if text is None:
                    results["declined"]+=1
                    continue
                seq=gv.ge._WORD.findall(gv.normalized(text))
                assert len(seq)<=16
                roles=[p for p,t in enumerate(seq) if any(gv.extract(t))]
                assert len(roles)==7
                k=int(rng.choice(roles))
                others=variant_words(text)[:7]
                removed=set(rng.choice(len(seq),2,replace=False).tolist())
                loc=int(rng.integers(len(seq)+1))
                role=next(i for i,s in enumerate(gv.extract(seq[k])) if s)
                other=others[(role+int(rng.integers(1,7)))%7]
                translated=dict(original=seq,sub=seq[:k]+[other]+seq[k+1:],
                      pair=[w for p,w in enumerate(seq) if p not in removed],
                      insert=seq[:loc]+[rng.choice(others)]+seq[loc:])
                for tag,words in translated.items():
                    doc=extra+" "+" ".join(words)+". "+extra
                    a=r.evaluate(doc)
                    assert isinstance(a,NestedScores)
                    for level in LEVELS:
                        assert triple(a.decide(level))==(True,bits,value)
                    results[tag]+=1
    print(results,flush=True)
    out.write_text(json.dumps(results,indent=2)+"\n")


def compare(cal,tok,out,*,factory=Reader,request=local_request):
    tokens=vocabulary(tok)
    counts={}
    changes=[]
    old={}
    def check(group,ids,text,index):
        c=counts.setdefault(group,Counter())
        c["documents"]+=1
        if not support(text):
            return
        c["r10"]+=1
        if not request(text):
            return
        c["r10b" if factory is Reader else "r10c"]+=1
        for seed in ids:
            if seed not in old:
                old[seed]=factory(tokens,ExerciseKey.demo(seed))
            r=old[seed]
            before=CautiousReader.evaluate(r,text)
            after=r.evaluate(text)
            for a in LEVELS:
                x,y=before.decide(a),after.decide(a)
                if triple(x)!=triple(y):
                    changes.append(dict(group=group,index=index,seed=seed,level=a,before=vars(x),after=vars(y)))
    def save(group):
        print(group,counts[group],len(changes),flush=True)
        out.write_text(json.dumps(dict(counts=counts,changes=changes),indent=2)+"\n")
    spec=json.loads((HERE.parent/"word_calibration/data.json").read_bytes())
    for g in GROUPS:
        path=cal/(g+".json")
        assert digest(path)==spec['groups'][g]['sha']
        for i,(_,text) in enumerate(json.loads(path.read_bytes())):
            check(g,KEYS,text,i)
        save(g)
    for i,r in enumerate(json.loads((HERE.parent/"creative_events/answers.json").read_bytes())):
        check("S27",[specification(r["source"])[-1]],r["text"],i)
    save("S27")
    track=HERE.parent/"word_tracks/answers.json"
    if track.exists():
        for i,r in enumerate(json.loads(track.read_bytes())):
            check("S33",[r['key']],r['text'],i)
        save("S33")


if __name__=="__main__":
    cmd=sys.argv[1]
    args=list(map(Path,sys.argv[2:]))
    if cmd=="positive":
        positive(HERE/"local_positive.json",factory=Reader)
        check_attempts(HERE/"local_extra.json")
    elif cmd=="negative":
        negative(HERE/"local_negative.json",factory=Reader)
    elif cmd=="archive":
        run(*args,HERE/"local_archive.json",factory=Reader,eligible=local_request)
    elif cmd=="compare":
        compare(*args,HERE/"local_new.json")
    else:
        raise ValueError("Unknown command")
