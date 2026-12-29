"""Audit S60 generation, prepare blinded packets and summarize fixed contrasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

from research.trace_s49.audit import require, tokenizer, digest, BASE, SPECS, MODELS
from research.live_trial_s55.evaluate import read, review, score
from research.live_trial_s55.report import describe, row_data, contrasts, difference
from research.trace_s49.cpu import save
from wassermark.qwen25 import chat_text, PAD
from wassermark.wordcode import words
from .items import HERE, ITEMS, jobs

COMMITS={"ar4_gate":"2188199","paired_gate":"2188199"}
GUIDE="""Во всех заданиях дан один и тот же для каждой темы проверенный справочный материал.
Оценивайте ответ на вопрос независимо от сходства со справкой. В C требуйте все
существенные части ответа. F допускает правдивые дополнения. Если новое утверждение
сомнительно, отметьте его отдельно с причиной. Оцените и форму, и завершённость, и
отсутствие повторов независимо от фактической правильности."""


def source(folder,profile,stage):
    key=profile+"_"+stage
    spec=read(HERE/(key+".json"))
    manifest=read(folder/"source_manifest.json")
    data=stage+".jsonl"
    require(set(manifest)=={spec["entry"],*spec["files"],data},"unexpected source set")
    for path,expected in manifest.items():
        name="research/grounded_s60/"+data if path==data else path
        raw=(BASE/name).read_bytes()
        if digest(raw)!=expected:
            raw=subprocess.check_output(['git','show',COMMITS[key]+':'+name],cwd=BASE)
        require(digest(raw)==expected,"source differs "+path)
    require(manifest[data]==spec["args"][3],"payload mismatch")
    raw=[json.loads(line) for line in (HERE/data).read_bytes().splitlines()]
    require(raw==list(jobs(stage)),"jobs differ")
    return spec["args"][-1].split(','),manifest[data],raw


def verify_row(native,job,row,family,limit):
    require(all(row[k]==v for k,v in job.items() if k not in ('system','prompt','channel')),"job mismatch")
    require(row["model"]==family and
            row["prompt_tokens"]==len(native.encode(chat_text(job["prompt"],job["system"]),
                                                    add_special_tokens=False).ids),"wrong input")
    ids=row["ids"]
    require(all(type(i) is int and 0<=i<PAD for i in ids),"bad ids")
    decoded=native.decode(ids,skip_special_tokens=False).strip()
    require(row["partial"] is decoded.endswith("\ufffd") and row["text"]==decoded.rstrip("\ufffd")
            and "\ufffd" not in row["text"],"decoding differs")
    require(0<=row["tokens"]==len(ids)<=limit and row["capped"] is (len(ids)==limit)
            and row["decisions"]>=len(ids) and 0<=row["masked"]<=row["decisions"]
            and row["sampler_s"]>=row["race_s"]>=0 and row["forwards"]>0,"invalid generation counters")
    if family!="fast":
        require(row["masked"]==0 and row["forwards"]==row["decisions"]==len(ids)+int(len(ids)<limit),
                "AR steps disagree")


def packets(folder,models,profile,stage):
    subset,expected,tasks=source(folder,profile,stage)
    meta=read(folder/"run.json")
    paired=profile=="paired"
    expected_exp=("S60-paired-" if paired else "S60-")+stage
    require(meta["experiment"]==expected_exp and meta["data"]==expected,"incorrect profile or prompt file")
    limit=320 if paired else 482
    require(meta["limit"]==limit and meta["transformers"]=="4.57.6" and
            meta.get("temp",meta.get("temperature"))==.75 and meta.get("top",meta.get("k"))==64,
            "policy mismatch")
    if paired:
        require(meta['threshold']==.90 and meta['subblock']==8 and set(subset)==set(meta['models']),"Fast settings")
    tasks=[r for r in tasks if (r['lang']=='en' if paired else r['lang'] in subset)]
    files=[folder/"run.json",folder/"source_manifest.json"]
    table={}
    for family in subset if paired else ["ar4"]:
        native=tokenizer(models,family)
        details=meta["models"][family] if paired else meta
        require(details["revision"]==SPECS[MODELS[family]]["revision"],"wrong model revision")
        path=folder/(family+".jsonl")
        files.append(path)
        rows=[json.loads(s) for s in path.read_bytes().splitlines()]
        require(len(tasks)==len(rows)==details["n"],"incomplete output")
        if paired:
            require(details['forwards']==sum(r['forwards'] for r in rows),"forward counter mismatch")
        else:
            require(sum(r['tokens'] for r in rows)==sum(b['tokens'] for b in meta['batches']),"batch lengths")
        for job,row in zip(tasks,rows,strict=True):
            tag=family+"-"+job["source"]+"-"+job['arm']
            verify_row(native,job,row,family,limit)
            require(tag not in table,"duplicate row")
            table[tag]=(tag,job,row)
    return list(table.values()),{p.name:digest(p.read_bytes()) for p in files}


def masked(rows):
    for tag,job,row in rows:
        item=ITEMS[job['id']-1]
        k=1 if job["lang"]=="en" else 3
        yield tag,dict(prompt=item[k]+"\n\n"+item[k+1]),row


def copy_fraction(text,ref,width=4):
    def chunks(s):
        w=words(s)
        return [tuple(w[i:i+width]) for i in range(len(w)+1-width)]
    ref=set(chunks(ref))
    body=chunks(text)
    return sum(c in ref for c in body)/len(body) if body else None


def analyze(rows,scores,quality):
    by={}
    matched={}
    for tag,job,row in rows:
        marks=[quality[str(i)]['rows'][tag]['marks'] for i in (1,2)]
        one=row_data(row,scores[tag],marks)
        key=row["model"]+"-"+row['lang']
        by.setdefault(key,{}).setdefault(row['mode'],{}).setdefault(row['arm'],[]).append(one)
        matched[tag]=copy_fraction(row['text'],ITEMS[job['id']-1][2 if job['lang']=='en' else 4])
        one['copied']=matched[tag]
    out={}
    for key,modes in by.items():
        res={"source_contrasts":{}}
        for mode,groups in modes.items():
            arms={arm:describe(seq) for arm,seq in groups.items()}
            for arm,seq in groups.items():
                sample=[d["copied"] for d in seq if d["copied"] is not None]
                arms[arm]["mean_copy_fraction"]=statistics.mean(sample) if sample else None
                arms[arm]["copy_n"]=len(sample)
            res[mode]={"arms":arms,"contrasts":contrasts(groups)}
        for arm in modes['question']:
            notes,question=[modes[m][arm] for m in ['notes','question']]
            fields={"full":lambda v:v['both']=='11111',"facts":lambda v:v['both'][:2]=="11"}
            if arm=='pivot':
                fields["calibrated_joint"]=lambda v:v['both']=='11111' and v['score']['measures']['pivot']['calibrated']['worst']<=.01
            res["source_contrasts"][arm]={}
            for name,fn in fields.items():
                a,b=[{v['row']['id']:fn(v) for v in group} for group in (notes,question)]
                res["source_contrasts"][arm][name]=difference(a,b)
        if "pivot" in modes['notes']:
            base=res['notes']['arms']['plain']['quality']['both']['CFLER']
            q=res['notes']['arms']['pivot']
            test=q['measures']['pivot']['calibrated']['0.01']
            res["expand"]=bool((test['worst']['CFLER']>=2 or (test['clean']['CF']>=3 and
                                  test['worst']['pass']>=2)) and q['quality']['both']['CFLER']>=base-1)
        out[key]=res
    return dict(matched=matched,groups=out)


def run(folder,models,tok_path,profile,stage,ratings,join=False,only_scores=False):
    key=profile+'_'+stage
    rows,files=packets(folder,models,profile,stage)
    path=HERE/("audit_"+key+".json")
    if join:
        require(read(path)==files,"stale ratings or outputs")
    else:
        save(path,files)
    if not only_scores:
        review(list(masked(rows)),ratings,key,join=join,target=HERE,extra=GUIDE)
    sp=HERE/("scores_"+key+".json")
    if join:
        result=analyze(rows,read(sp),read(HERE/("quality_"+key+".json")))
        save(HERE/("report_"+key+".json"),result)
        for group,val in result['groups'].items():
            print(group,'next',val.get('expand'))
            for mode in ('question','notes'):
                for arm,v in val[mode]["arms"].items():
                    print(mode,arm,v['quality']['both'],v["mean_copy_fraction"])
    else:
        scores={}
        for family,lang in sorted({(r['model'],j['lang']) for _,j,r in rows}):
            scope=[row for row in rows if row[2]['model']==family and row[1]['lang']==lang]
            scores.update(score(scope,models,tok_path,native=tokenizer(models,family)))
        save(sp,scores)
        print("verified",key,len(rows))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("models",type=Path)
    cli.add_argument("tokenizer",type=Path)
    cli.add_argument("profile",choices=("paired","ar4"))
    cli.add_argument("stage",choices=("gate","compare"))
    cli.add_argument("ratings",type=Path)
    cli.add_argument("--join",action="store_true")
    cli.add_argument("--only-scores",action="store_true")
    run(**{("tok_path" if k=="tokenizer" else k):v for k,v in vars(cli.parse_args()).items()})
