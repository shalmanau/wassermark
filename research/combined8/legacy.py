"""Recompute pre-existing R7c decisions only where public R8 selection changes."""
from collections import defaultdict,Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
from wassermark.event_reader import UniversalKey,UniversalReader,event_request,EventCosts
from wassermark.relation_reader import ThemedReader
from wassermark.prose_generate import vocabulary
from research.combined7 import screen
from research.combined.positive import list_cases,sentence_cases,measurements,SEEDS
from research.combined6.positive import stories,KEYS as STORY,sources,result
from research.authoring.workload import parameters


def run(folder,tok,out):
    tokens=vocabulary(tok)
    counts=defaultdict(Counter)
    changes=[]
    @lru_cache(maxsize=3)
    def create(seed):
        return UniversalReader(tokens,UniversalKey.demo(seed))

    def check(group,keys,text,bits=None,value=None):
        c=counts[group]
        c["documents"]+=1
        if not event_request(text):
            return
        c["candidate"]+=1
        for seed in keys:
            reader=create(seed)
            s=reader.evaluate(text)
            if not isinstance(s.costs,EventCosts):
                continue
            c["active"]+=1
            prev=ThemedReader.evaluate(reader,text)
            for a in screen.ALPHAS:
                before=prev.decide(a)
                after=s.decide(a)
                old=result(before,bits,value)
                new=result(after,bits,value)
                c[f"{a}_old_{old}"]+=1
                c[f"{a}_new_{new}"]+=1
                if (before.detected,before.bits,before.value)!=(after.detected,after.bits,after.value):
                    c[f"different_{a}"]+=1
                    changes.append(dict(group=group,seed=seed,document=c['documents']-1,alpha=a,
                                        before=old,after=new,old_channels=before.channels,new_channels=after.channels))

    def save(group):
        print(group,counts[group]["documents"],counts[group]["active"],len(changes),flush=True)
        out.write_text(json.dumps(dict(counts=dict(counts),changes=changes),indent=2)+"\n")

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
