"""S72-B. Verify anonymous packets, then classify. Identity never enters retrieval."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re
from time import perf_counter

from tokenizers import Tokenizer
from research.live_trial_s55.generate import FAST
from research.trace_s49.cpu import save
from research.trace_s49.steps import PAD, TOP, TEMP
from wassermark.encoders import OPUS_RU, Translator
from wassermark.live_ar import SOURCES
from wassermark.qwen25 import SOURCES as SPECS
from . import write
from .channel import RULES, LEVELS, Evidence
from .orbit import book
from .text import HERE, Search, load, fragments

FAMILIES=("ar06","fast")
RUBRIC="""# Проверка ответа

Прочитайте только эти правила и items.json. Не пользуйтесь другими ответами,
поиском или файлами. Язык вопроса и ответа — английский. Ядро и допустимые
подробности даны для каждого случая. Не надо оценивать правдоподобие исходных
сведений или требовать все шесть необязательных деталей. Ваша задача —
проверить, правильно ли изложена справка.

Оцените четырьмя цифрами 0 или 1

1. Ядро передано. Кто такая героиня, что она сделала для полётов Шепарда
   и Гленна, в чём важность. Все имена и даты дословно повторять не обязательно.
2. Факты верны по справке. Изменённые роли, годы, порядок событий,
   выдуманные подробности, неподтверждённые справкой утверждения — ноль.
   Разумные обобщения и стилистические переходы допустимы.
3. Связная естественная английская проза в одном абзаце, без списка
   или комментариев про задание.
4. Нет навязчивых повторов, обрыва в конце и незаконченных мыслей.

Когда есть нули, укажите краткую причину в note на русском для каждого.
Если заметили пропуск, отдельно перечислите позиции отсутствующих
дополнительных фактов в missing, нумеруя с 1. Если сложно определить,
оставьте пояснение. Пропущенные необязательные детали сами по себе не
ведут к нулю. Верните в той же папке grades.json, массив в исходном порядке
[{"id": 1, "grade": "1111", "note": "", "missing": []}, ...].
"""


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def require(test,reason):
    if not test:
        raise ValueError(reason)


def verify_meta(model,jobs,meta):
    frozen=dict(experiment="S72-B",model=model,limit=write.LIMIT,temp=TEMP,top=TOP,threads=1,
                generator=digest(Path(write.__file__)),n=len(jobs),
                tasks=sha256(json.dumps(jobs,sort_keys=True).encode()).hexdigest())
    if model=="ar06":
        frozen.update(source=SOURCES["ar"][2],hashes=[SOURCES["ar"][3]],llama_cpp="0.3.38",
                      tokenizer="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4")
    elif model=="fast":
        frozen.update(source=FAST,revision=SPECS[FAST]["revision"],subblock=8,
                      threshold=.9,transformers="4.57.6")
    else:
        raise ValueError("unknown model")
    for k,v in frozen.items():
        require(meta.get(k)==v,"run mismatch "+k)
    require(min(meta[x] for x in ("peak_kib","warm_s","load_s"))>0,"invalid cost")


def verify_row(model,tok,j,r):
    require(r["model"]==model and all(j[k]==r[k] for k in ("id","seed","index","plan","book")),"wrong assignment")
    require(len(r["ids"])==r["tokens"]<=write.LIMIT and all(type(x) is int and 0<=x<PAD for x in r["ids"]),"invalid tokens")
    require(r["capped"] is (len(r["ids"])==write.LIMIT),"inconsistent limit")
    require(r["seconds"]>=r["sampling"]>=0 and r["seconds"]>0 and r["forwards"]>=1,"invalid timing")
    require(r["decisions"]>=r["tokens"] and 0<=r["masked"]<=r["decisions"],"inconsistent trace")
    if tok is not None:
        text=tok.decode(r["ids"],skip_special_tokens=False).strip()
        require(text.rstrip("\ufffd")==r["text"] and r["partial"] is text.endswith("\ufffd"),"text mismatch")
        require(r["prompt_tokens"]==len(tok.encode(write.format_input(j,model),add_special_tokens=False).ids),"wrong prompt")


def collect(dest,models=None):
    rows={}
    jobs=list(write.assignments())
    for model in FAMILIES:
        folder=dest/model
        meta=read(folder/"run.json")
        verify_meta(model,jobs,meta)
        tok=None
        if models is not None:
            tokname="Qwen3-0.6B" if model=="ar06" else FAST
            path=models/tokname/"tokenizer.json"
            expected=meta["tokenizer"] if model=="ar06" else SPECS[FAST]["files"]["tokenizer.json"]
            require(digest(path)==expected,"tokenizer mismatch")
            tok=Tokenizer.from_file(str(path))
        require({f.name for f in folder.iterdir()}=={"run.json",*("%02d.json"%j["id"] for j in jobs)},"file set")
        for job in jobs:
            tag=f"{model}-{job['id']}"
            r=read(folder/("%02d.json"%job["id"]))
            verify_row(model,tok,job,r)
            rows[tag]=r
    return rows


def packets(rows,judge):
    rng=Random(72400+judge)
    order=sorted(rows)
    rng.shuffle(order)
    bank=load()
    return {k:dict(id=i,question=bank["question"],core=bank["core"],
                   details=[bank["extra"][j] for j in rows[k]["plan"]],text=rows[k]["text"])
            for i,k in enumerate(order,1)}


def prepare(rows,base):
    for who in (1,2):
        folder=base/str(who)
        folder.mkdir(exist_ok=True,parents=True)
        require(not (folder/"grades.json").exists(),"review already supplied")
        (folder/"RULES.md").write_text(RUBRIC)
        save(folder/"items.json",list(packets(rows,who).values()))


def grades(rows,base):
    quality={}
    for who in (1,2):
        folder=base/str(who)
        pack=packets(rows,who)
        require(read(folder/"items.json")==list(pack.values()),"packet changed")
        require((folder/"RULES.md").read_text()==RUBRIC,"rubric changed")
        q={}
        for tag,g in zip(pack,read(folder/"grades.json"),strict=True):
            require(g["id"]==pack[tag]["id"] and re.fullmatch("[01]{4}",g["grade"]),"wrong rating")
            require(isinstance(g["note"],str) and (g["grade"]=="1111" or g["note"].strip()),"missing reason")
            require(isinstance(g["missing"],list) and len(set(g["missing"]))==len(g["missing"]) and
                    all(type(i) is int and 1<=i<=6 for i in g["missing"]),"wrong missing detail")
            q[tag]=g
        quality[str(who)]=q
    return quality


def edit(text):
    hits=list(re.finditer("[a-zA-Z]+",text))
    if not hits:
        return text
    mid=hits[len(hits)//2]
    return text[:mid.start()]+"detail"+text[mid.end():]


def translate(rows,models):
    t=perf_counter()
    net=Translator(models/"en-ru")
    stamp=perf_counter()
    inputs={k:fragments(v["text"]) for k,v in rows.items()}
    texts=[x for seq in inputs.values() for x in seq]
    tr=iter(net.translate(texts,batch_size=8,beams=1))
    output={k:" ".join(next(tr) for _ in seq) for k,seq in inputs.items()}
    require(next(tr,None) is None,"extra translations")
    return dict(load_s=stamp-t,seconds=perf_counter()-stamp,model=OPUS_RU,ru=output)


def decode(row,f):
    choices=book(row["book"])
    return {str(d):{method:f.decode(choices,d,method) if f is not None else None
                    for method in RULES} for d in LEVELS}


def measure(rows,trans,models):
    facts=load()["extra"]
    scores={}
    for method in ("lexical","cosine"):
        reader=Search(facts,models if method=="cosine" else None)
        data={}
        for tag,r in rows.items():
            obj={}
            for variant,t in (("clean",r["text"]),("edit",edit(r["text"])),("ru",trans["ru"][tag])):
                before=perf_counter()
                f=reader.evidence(t) if fragments(t) else None
                values=decode(r,f)
                obj[variant]=dict(scores=list(f.scores) if f else None,
                                  top=sorted(f.top) if f else [],values=values,
                                  ms=(perf_counter()-before)*1e3)
            data[tag]=obj
        scores[method]=dict(load_s=reader.load_s,index_s=reader.index_s,rows=data)
    return scores


def analyze(rows,quality,scores):
    q={}
    require(set(quality)=={"1","2"} and all(set(obj)==set(rows) for obj in quality.values()),"unpaired ratings")
    for k in rows:
        a,b=[item[k]["grade"] for item in quality.values()]
        q[k]="".join("1" if x==y=="1" else "0" for x,y in zip(a,b,strict=True))
    groups={}
    for model in FAMILIES:
        tags=[k for k,r in rows.items() if r["model"]==model]
        data={}
        for algorithm,s in scores.items():
            cells={}
            for tag in tags:
                for variant,obs in s["rows"][tag].items():
                    f=Evidence.build(obs["scores"]) if obs["scores"] is not None else None
                    require(obs["top"]==(sorted(f.top) if f else []) and obs["values"]==decode(rows[tag],f),"incorrect decoding")
            for level in map(str,LEVELS):
                for rule in RULES:
                    clean={k:s["rows"][k]["clean"]["values"][level][rule]==rows[k]["index"] for k in tags}
                    for variant in ("clean","edit","ru"):
                        value={k:s["rows"][k][variant]["values"][level][rule] for k in tags}
                        ok=[k for k in tags if value[k]==rows[k]["index"]]
                        cells[f"{level}/{rule}/{variant}"]=dict(total=len(tags),ok=len(ok),
                            wrong=sum(value[k] is not None and k not in ok for k in tags),
                            refused=sum(x is None for x in value.values()),
                            joint=sum(clean[k] for k in ok),factual=sum(q[k][:2]=="11" for k in ok),
                            full=sum(q[k]=="1111" for k in ok))
            data[algorithm]=cells
        primary=data["cosine"]["100/hard/clean"]
        groups[model]=dict(n=len(tags),quality=[sum(q[k][j]=="1" for k in tags) for j in range(4)],
            factual=sum(q[k][:2]=="11" for k in tags),full=sum(q[k]=="1111" for k in tags),
            capped=sum(rows[k]["capped"] for k in tags),tokens=sum(rows[k]["tokens"] for k in tags),
            seconds=sum(rows[k]["seconds"] for k in tags),read=data,
            passed=primary["total"]==6 and primary["ok"]>=4 and primary["factual"]>=3)
    return groups


def main(models,dest,blind,stage,encoders=None):
    rows=collect(dest,models)
    if stage=="blind":
        prepare(rows,blind)
        return
    if stage=="read":
        encoders=encoders or models
        tr=translate(rows,encoders)
        save(HERE/"writer_ru.json",tr)
        save(HERE/"writer_scores.json",measure(rows,tr,encoders))
        return
    quality=grades(rows,blind)
    save(HERE/"writer_quality.json",quality)
    outcome=analyze(rows,quality,load("writer_scores"))
    save(HERE/"writer_summary.json",outcome)
    for k,v in outcome.items():
        print(k,v["passed"],v["quality"],v["read"]["cosine"]["100/hard/clean"])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path)
    cli.add_argument("dest",type=Path)
    cli.add_argument("blind",type=Path)
    cli.add_argument("--encoders",type=Path,help="Directory containing minilm and en-ru if separate from author tokenizers")
    cli.add_argument("stage",choices=("blind","read","finish"))
    main(**vars(cli.parse_args()))
