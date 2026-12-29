"""Reconcile the paired model run and grades without trusting generator-side scores."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time

import numpy as np
from scipy.stats import binomtest
from tokenizers import Tokenizer
from wassermark.combined import CombinedReader, CombinedKey
from wassermark.wordcode import words
from wassermark.prose_generate import vocabulary

from .blind import MODELS, READ_ARMS, load, ratings, text, EXPECTED
from .workload import HERE, QUESTIONS, KEYS, parameters, facts, task, script
from .code import DOMAINS, MODES, read, facts_from

ALPHAS=(.001,.01)


def check_tokens(rows,run,folder):
    for model,directory in (("ar","Qwen2.5-7B-Instruct"),("fast","Fast_dLLM_v2_7B")):
        tok=Tokenizer.from_file(str(folder/directory/"tokenizer.json"))
        for (i,m,arm),r in rows.items():
            if m!=model:
                continue
            decoded=tok.decode(r["ids"]).strip()
            assert decoded==r["text"] and not r["incomplete_utf8"]
            assert (r["tokens"]==run["limit"]) == r["capped"]
            assert r["tokens"]>0
            assert r["forwards"]>0 and r["seconds"]>0
    assert (run['counts']==dict.fromkeys(("direct","plain","lead","local16"),12))


def gather(root,grades,folder):
    rows,run=load(root)
    check_tokens(rows,run,folder)
    labels=ratings(grades,range(len(QUESTIONS)))
    result=[]
    for i,question in enumerate(QUESTIONS):
        for model in MODELS:
            for arm in READ_ARMS:
                r=rows[i,model,"lead" if arm.startswith("joined") else arm]
                txt=text(rows,i,model,arm)
                item={k:r[k] for k in ("seed","tokens","capped","forwards","prompt_tokens","seconds","sampler")}
                item.update(i=i,model=model,arm=arm,text=txt,grade=labels[i,model,arm],
                            words=len(words(txt)),digest=hashlib.sha256(txt.encode()).hexdigest())
                result.append(item)
    return dict(records=result,experiment=run['experiment'],digest=EXPECTED,seconds=run['elapsed_s'],
                versions={k:run[k] for k in ('torch','python','transformers','numpy','dtype','threshold','top','limit','temp')},
                device={m:dict(revision=a['revision'],devices=[(v['name'],v['peak']) for v in a['devices']],
                               load_s=a['load_s'],fetch_s=a['fetch_s'],forwards=a['forwards'])
                        for m,a in run['models'].items()})


def actual(d,pair):
    expected=Counter(q for j in pair for q in DOMAINS[d].quantities(j))
    expected[DOMAINS[d].tags[-1],sum(DOMAINS[d].values(j)[2] for j in pair)] += 1
    return expected


def score(record,reader,*,alternative=None,exceptions=()):
    i,arm=record["i"],record["arm"]
    d,k,value,pair,control=parameters(i)
    semantic=arm in ("direct","joined")
    timing={}
    txt=record["text"] if alternative is None else alternative
    expected=actual(d,pair if semantic else control)
    observed=Counter(facts_from(txt))
    missing=expected-observed
    rid=f'{i}-{record["model"]}-{arm}'
    original_ok=record['grade']=="1111" and (not missing or rid in exceptions)
    hits={}
    for mode in MODES:
        tic=time.process_time_ns()
        hits[mode]={a:read(txt,reader.examples,alpha=a,method=mode) for a in ALPHAS}
        timing[mode]=(time.process_time_ns()-tic)/2.e6
    tic=time.process_time_ns()
    full=reader.evaluate(txt)
    timing["R5"]=(time.process_time_ns()-tic)/1.e6
    attempts={}
    for a in ALPHAS:
        combined=full.decide(a)
        for name,hit in [(m,hits[m][a]) for m in MODES]+[("R5",combined),("S5",full.prose)]:
            marked=semantic if name in MODES else arm=="local16" if name=="S5" else semantic or arm=="local16"
            found=(hit.p<=a if name=="S5" else hit.detected)
            right=found and (hit.bits,hit.value)==(16,value)
            key="false" if not marked and found else "tn" if not marked else (
                "correct" if right else "wrong" if found else "refused")
            attempts[f"{name}/{a}"]=key
    return {"id":rid,"i":i,"model":record["model"],"arm":arm,"label":record["grade"],
            "facts":not missing,"quality":original_ok,"missing":{str(k):v for k,v in missing.items()},
            "cpu_ms":timing,"tests":attempts}


def summary(profile,details):
    result=[]
    for model in MODELS:
        for arm in READ_ARMS:
            records=[r for r in profile['records'] if r['model']==model and r['arm']==arm]
            data=[r for r in details if r['model']==model and r['arm']==arm]
            assert len(records)==len(data)==len(QUESTIONS)
            tests={}
            for name in data[0]['tests']:
                outcomes=Counter(r['tests'][name] for r in data)
                if len(set(outcomes)-{"false","tn"})>0:
                    joint=sum(r["quality"] and r["tests"][name]=="correct" for r in data)
                    outcomes["joint"]=joint
                    outcomes['ci']=list(binomtest(joint,len(data)).proportion_ci())
                tests[name]=dict(outcomes)
            info=dict(model=model,arm=arm,n=len(data),rules=tests,
                      strict=sum(r["label"]=="1111" for r in data),
                      criteria=[sum(r["label"][j]=="1" for r in data) for j in range(4)],
                      quality=sum(r['quality'] for r in data),explicit=sum(r['facts'] for r in data),
                      capped=sum(r['capped'] for r in records))
            for col in ("words","tokens","seconds","prompt_tokens","forwards"):
                info["median_"+col]=statistics.median(r[col] for r in records)
            info["ms_per_generated_token"]=1000*sum(r["seconds"] for r in records)/sum(r["tokens"] for r in records)
            result.append(info)
    return result


def compare(details):
    report=[]
    for model in MODELS:
        for choice in ("direct","joined"):
            for alt in (("direct","S16"),("local16","S5")):
                if alt[0]==choice:
                    continue
                def outcome(arm,method):
                    ordered=sorted((r for r in details if r["model"]==model and r["arm"]==arm),key=lambda r:r["i"])
                    return [r["tests"][method+"/0.001"]=="correct" and r["quality"] for r in ordered]
                left,right=outcome(choice,"S16"),outcome(*alt)
                c=Counter("".join(str(int(v)) for v in q) for q in zip(left,right,strict=True))
                different=c['01']+c['10']
                p=binomtest(c['10'],different).pvalue if different else 1.
                report.append(dict(model=model,left=choice,right=alt[0],counts=dict(c),p=p,
                                   bonferroni=min(1.,p*6)))
    return report


def process(profile,tok,out,exceptions=()):
    v=vocabulary(tok)
    readers={k:CombinedReader(v,CombinedKey.demo(k)) for k in KEYS}
    details=[score(r,readers[parameters(r['i'])[1]],exceptions=exceptions) for r in profile["records"]]
    missing=[r["id"] for r in details if not r["facts"]]
    rows=summary(profile,details)
    print("missing",len(missing),"including strict",[r["id"] for r in details
            if not r["facts"] and r["label"]=="1111"])
    for r in rows:
        mode="S5" if r["arm"]=="local16" else "S16"
        info=r["rules"][mode+"/0.001"]
        print(r['model'],r['arm'],'strict',r['strict'],'quality',r['quality'],'correct',
              info.get("correct"),'joint',info.get('joint'),'wrong/false',info.get('wrong',info.get('false',0)))
    result=dict(rows=rows,details=details,comparisons=compare(details))
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for name in ("root","grades","models","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    profile=gather(a.root,a.grades,a.models)
    (a.out/"answers.json").write_text(json.dumps(profile,ensure_ascii=False,indent=2)+"\n")
    process(profile,a.models/"Qwen3-0.6B/tokenizer.json",a.out/"evaluation.json")
