"""Audit redirects, errors on archived translations, and the paired 7B grammar responses."""
from collections import defaultdict,Counter
from functools import lru_cache
import json
from pathlib import Path
import sys
from wassermark.exercise_reader import ExerciseKey,ExerciseReader
from wassermark.daylight_reader import CautiousReader
from wassermark.grammar_structure import support
from wassermark.event_reader import UniversalKey
from wassermark.prose_generate import vocabulary
from research.combined7 import screen
from research.combined.positive import list_cases,sentence_cases,measurements,SEEDS
from research.combined6.positive import stories,KEYS as STORY,sources
from research.authoring.workload import parameters
from research.geo_editor.tasks import HERE as E,cases as edits
from research.solar.blind import presentation
from research.solar.workload import HERE as SOLAR,MODELS,OUTPUTS,spec
from research.grammar_example import hy_tasks,workload
from .attempts import LEVELS,HERE


def triple(r):
    return r.detected,r.bits,r.value


def run(folder,tok,out,*,factory=ExerciseReader,eligible=support):
    tokens=vocabulary(tok)
    counts=defaultdict(Counter)
    changes=[]
    grammar=[]
    @lru_cache(maxsize=4)
    def create(seed):
        return factory(tokens,ExerciseKey.demo(seed))

    def check(group,keys,text,bits=None,value=None):
        d=counts[group]
        d['documents']+=1
        if not eligible(text):
            return
        d["rerouted"]+=1
        for key in keys:
            r=create(key)
            prev=CautiousReader.evaluate(r,text)
            now=r.evaluate(text)
            for a in LEVELS:
                before,after=prev.decide(a),now.decide(a)
                if triple(before)!=triple(after):
                    changes.append(dict(group=group,seed=key,doc=d['documents']-1,a=a,before=vars(before),
                                        after=vars(after),bits=bits,expected=value))

    def save(group):
        print(group,dict(counts[group]),len(changes),flush=True)
        out.write_text(json.dumps(dict(counts=dict(counts),changes=changes,grammar=grammar),indent=2)+"\n")

    for group,docs in screen.groups(folder):
        for text,_ in docs:
            check(group,screen.KEYS,text)
        save(group)
    book=edits()
    for i,text in sorted(screen.readlines(E/"outputs.jsonl").items()):
        entry=book[i//6]
        check("S29-E",[entry['key']],text,entry['bits'] if entry['marked'] else None,entry['num'])
    save("S29-E")
    rows={(r['source'],r['model'],r['arm']):r for r in json.loads((SOLAR/'answers.json').read_bytes())}
    for i in range(16):
        seed,value=spec(i)
        for m in MODELS:
            for a in OUTPUTS:
                check("S31-G",[seed],presentation(rows,i,m,a),16 if a in ("calc","direct") else None,value)
    save("S31-G")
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

    def verify(group,i,seed,text,raw,marked=True):
        expected=(True,8*len(raw or b''),int.from_bytes(raw,'big') if raw else None)
        current=create(seed)
        d=counts[group]
        d['documents']+=1
        d['supported']+=int(bool(eligible(text)))
        overall=current.evaluate(text)
        for a in LEVELS:
            new=overall.decide(a)
            alone=current.grammar.detect(text,alpha=a)
            def classify(r):
                if not marked:
                    return 'fp' if r.detected else 'quiet'
                return 'correct' if triple(r)==expected else 'wrong' if r.detected else 'miss'
            d[f"{a}:{classify(new)}"]+=1
            if triple(alone)!=triple(new):
                grammar.append(dict(group=group,i=i,a=a,prior=classify(alone),current=classify(new),result=vars(new)))
    hy={r['id']:r['text'] for r in json.loads((workload.HERE/'hy_outputs.json').read_bytes())}
    mar={int(i):s for i,s in json.loads((workload.HERE/'hy_marian.json').read_bytes()).items()}
    assert len(hy)==len(mar)==92 and hy.keys()==mar.keys()
    for ident in sorted(hy):
        i=ident//2
        for group,t in (('HY',hy[ident]),('Marian',mar[ident])):
            verify(group,ident,944001+i,t,hy_tasks.data(i))
    save('HY')
    save('Marian')
    for row in sorted(json.loads((workload.HERE/'gpu_answers.json').read_bytes()),key=lambda r:r['source']):
        i=row['source']
        verify("S30-G",i,931001+i,row['text'],workload.data(i),row['arm']!='plain')
    save("S30-G")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
