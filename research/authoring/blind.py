"""Generate shuffled S25 packets. No hidden labels or scores in the graders' inputs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from .workload import ARMS, TASKS, HERE, task, final
from research.paired_entities.workload import MODELS
from wassermark.qwen25 import chat_text

EXPECTED="1acfbfb74a2d147846d3eca9e6e07d04907e017f82fb50c710696d57b53b196a"
ORDER=[(m,a) for m in MODELS for a in ARMS]


def permutation(i):
    return [ORDER[j] for j in np.random.default_rng([632929,i]).permutation(len(ORDER))]


def load(root,models):
    packet=(HERE/"gpu_input.jsonl").read_bytes()
    assert sha256(packet).hexdigest()==EXPECTED
    jobs=[json.loads(line) for line in packet.splitlines()]
    assert len(jobs)==len(ARMS)*len(TASKS)
    run=json.loads((root/"run.json").read_bytes())
    assert run["experiment"]=="S25" and run["data"]==EXPECTED
    assert (run["limit"],run["temp"],run["top"])==(192,.6,64)
    assert run["counts"]==dict.fromkeys(ARMS,len(TASKS))
    rows={}
    for model,directory in (("ar","Qwen2.5-7B-Instruct"),("fast","Fast_dLLM_v2_7B")):
        tok=Tokenizer.from_file(str(models/directory/"tokenizer.json"))
        raw=(root/(model+".jsonl")).read_bytes().splitlines()
        for job,line in zip(jobs,raw,strict=True):
            r=json.loads(line)
            i,arm=r['source'],r['arm']
            assert task(i,arm)==job and 0<=i<len(TASKS)
            assert all(r[k]==v for k,v in job.items() if k not in ('prompt','system'))
            assert r["model"]==model and 0<len(r['ids'])==r['tokens']<=192
            assert r["seconds"]>0 and r['forwards']>0 and r['capped']==(r['tokens']==192)
            decoded=tok.decode(r['ids']).strip()
            assert decoded.rstrip('\ufffd')==r["text"] and (decoded!=r["text"])==r["incomplete_utf8"]
            assert (i,model,arm) not in rows
            pre=chat_text(job['prompt'],job['system'])+job['prefix']
            width=len(tok.encode(pre,add_special_tokens=False).ids)
            assert width==r['prompt_tokens']
            display=final(i,arm,r['text'])
            rows[i,model,arm]=dict(r,raw=r['text'],text=display,
                final_tokens=len(tok.encode(display,add_special_tokens=False).ids))
    assert len(rows)==len(TASKS)*len(ORDER)
    return rows,run


def ratings(folder,ids=range(len(TASKS))):
    grades={}
    for i in ids:
        path=folder/f"r{i+1:02}.txt"
        arr=path.read_text().split()
        if len(arr)!=8 or any(len(v)!=4 or set(v)-set("01") for v in arr):
            raise ValueError(f"{path} expected 8 groups of 4 binary grades")
        for (m,a),v in zip(permutation(i),arr,strict=True):
            grades[i,m,a]=v
    return grades


def pack(root,models,out):
    rows,run=load(root,models)
    out.mkdir(exist_ok=True,parents=True)
    for i,(prompt,criterion) in enumerate(TASKS):
        lines=[prompt,criterion]
        for j,(m,a) in enumerate(permutation(i),1):
            lines.append(str(j)+" "+" ".join(rows[i,m,a]["text"].split()))
        (out/f"{i+1:02}.txt").write_text("\n".join(lines)+"\n")
    rubric=(HERE.parent/"paired_entities/PAIRED.md").read_text().partition("## Слепые оценки\n")[2].partition("Отдельно после оценок")[0]
    rubric+="\nУпоминание примера, якобы указанного читателем, при отсутствии его в вопросе — служебная ссылка. Для 4 ставится ноль. Ссылку на персонажей уже описанной ситуации в самом ответе не штрафуй."
    (out/"RUBRIC.md").write_text(rubric+"\nДля каждого вопроса записать 8 групп по 4 цифры через пробел в файл rNN.txt.\n")
    print(len(rows),run["elapsed_s"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("models",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--check",nargs="+",type=int)
    a=p.parse_args()
    if a.check:
        print(len(ratings(a.out,[i-1 for i in a.check])))
    else:
        pack(a.root,a.models,a.out)
