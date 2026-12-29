"""Measure public rejection, legacy compatibility and three deletions without refitting."""
from collections import defaultdict, Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
import numpy as np
from wassermark.daylight_reader import CautiousReader,DaylightKey,reserve_request,daylight
from wassermark.event_reader import UniversalKey,UniversalReader
from wassermark.prose_generate import vocabulary
from wassermark import cities as c
from research.combined7 import screen
from research.combined.positive import list_cases,sentence_cases,measurements,SEEDS
from research.combined6.positive import stories,KEYS as STORY,sources,result
from research.authoring.workload import parameters
from research.geo_editor.tasks import HERE as E,cases as edits
from research.geo_editor.score import verdict

HERE=Path(__file__).parent


def drop():
    demo=CautiousReader(None,DaylightKey.demo(634617))
    result=Counter()
    for lang_id,lang in enumerate(c.LANGS):
        for bits,num in ((0,None),(8,41),(16,56000)):
            text=demo.cities.write(bits,num,lang=lang)
            rng=np.random.default_rng([634613,bits,lang_id])
            tokens=c.TOKENS.findall(text)
            positions=[i for i,w in enumerate(tokens) if c.extract(w)]
            assert len(positions)==4
            for i in range(24):
                # Include 4 losses of exactly three names and 8 losses of two per cell.
                lost=set(rng.choice(len(tokens),3,replace=False).tolist()) if i>=12 else (
                    set(positions)-{positions[i]} if i<4 else
                    set(rng.choice(positions,2,replace=False).tolist()) | {
                    int(rng.choice([j for j in range(len(tokens)) if j not in positions]))})
                assert len(lost)==3
                edited=" ".join(w for i,w in enumerate(tokens) if i not in lost)
                a=demo.detect(edited,alpha=.01)
                if a.detected:
                    assert (a.bits,a.value)==(bits,num)
                    result["correct"]+=1
                else:
                    assert reserve_request(edited)[1]==0.
                    result["abstain"]+=1
    return dict(result)


def run(folder,tok,out):
    tokens=vocabulary(tok)
    counts=defaultdict(Counter)
    changes=[]
    @lru_cache(maxsize=3)
    def create(seed):
        return CautiousReader(tokens,DaylightKey.demo(seed))

    def check(group,keys,text,bits=None,value=None):
        d=counts[group]
        d['documents']+=1
        req=reserve_request(text)
        if req is None:
            return
        d["powered" if req[1] else "abstain"]+=1
        for key in keys:
            r=create(key)
            prev=UniversalReader.evaluate(r,text)
            now=r.evaluate(text)
            for a in screen.ALPHAS:
                before,after=prev.decide(a),now.decide(a)
                if (before.detected,before.bits,before.value)!=(after.detected,after.bits,after.value):
                    changes.append(dict(group=group,seed=key,doc=d['documents']-1,a=a,before=before,
                                        after=after,bits=bits,expected=value))

    info=dict(drop=drop())
    def save(group):
        print(group,dict(counts[group]),len(changes),flush=True)
        out.write_text(json.dumps(dict(**info,counts=dict(counts),changes=changes),indent=2)+"\n")

    book=edits()
    prev=json.loads((E/"result.json").read_bytes())['records']
    updated=[]
    for i,text in sorted(screen.readlines(E/"outputs.jsonl").items()):
        entry=book[i//6]
        ref=prev[i]
        req=reserve_request(text)
        current=ref["r9"]
        if req is not None and req[1]==0:
            counts["development"]["abstain"]+=1
            r=create(entry["key"])
            current=[verdict(r.detect(text,alpha=a),entry) for a in (.001,.01)]
            if current!=ref["r9"]:
                updated.append(dict(row=i,old=ref["r9"],new=current))
        assert current==[ref["result"]]*2
        counts["development"][current[0]]+=1
    info["edited_differences"]=updated
    save("development")
    for group,docs in screen.groups(folder):
        for text,_ in docs:
            check(group,screen.KEYS,text)
        save(group)
    origins=screen.e_cases()
    for i,text in sorted(screen.readlines(screen.E/"outputs.jsonl").items()):
        row=origins[i//len(screen.INSTR)]
        check("entities_E",[row["seed"]],text,row["bits"],row["value"])
    save("entities_E")
    for seed,_,bits,value,text in sources():
        check("R4",[seed],text,bits,value)
    save("R4")
    for row in json.loads((screen.HERE.parent/"authoring/answers.json").read_bytes())['records']:
        seed,value,_,_=parameters(row['source'])
        check("S25",[seed],row["text"],None if row["arm"]=="plain" else 16,value)
    save("S25")
    for group,seeds in (("order",SEEDS),("examples",range(631611,631635)),("editorial",SEEDS),("story",STORY)):
        for seed in seeds:
            k=UniversalKey.demo(seed)
            r=create(seed)
            items=(measurements(seed,k,r) if group=="examples" else
                   list_cases(k,r) if group=="order" else
                   sentence_cases(k,r) if group=="editorial" else stories(k,seed))
            for _,bits,value,text in items:
                if text is not None:
                    check(group,[seed],text,bits,value)
        save(group)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
