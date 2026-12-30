"""Score S122 sentences and a fixed preceding context. Neither reader nor editor is changed."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import resource
import time
from itertools import groupby

from .data import documents, dump, metrics, previous
from .measure import HERE, judged, read

INPUTS = {
    "A":("forms.json","grades.json"),
    "B":("morph.json","morph_grades.json"),
    "C":("government.json","government_grades.json"),
    "D":("mention.json","mention_grades.json"),
    "E":("dependency.json","dependency_grades.json"),
    "F":("oblique.json","oblique_grades.json"),
}
LIMIT = 128


def all_cases(work,docs):
    for series,(name,grades) in INPUTS.items():
        by_doc = judged(work/name,HERE/grades,docs)
        for key in docs:
            for i,row in enumerate(by_doc[key]):
                yield dict(row,series=series,ref=f"{series}/{key}/{i+1}")


def score(docs,work,models,output):
    import ctranslate2
    from sentencepiece import SentencePieceProcessor
    start = time.process_time()
    tokenizer = SentencePieceProcessor(model_file=str(models/"spiece.model"))
    t5 = ctranslate2.Translator(str(models/"rut5-ct2"),compute_type="int8",
                                device="cpu",intra_threads=1,inter_threads=1)
    pairs = []
    tokens = {}
    def tok(s):
        if s not in tokens:
            tokens[s] = tokenizer.encode(s,out_type=str)
        return tokens[s]
    def fits(s,t):
        return max(len(tok(s)),len(tok(t)))+1<=LIMIT
    for row in all_cases(work,docs):
        if row["locked"] or row["repair"]:
            continue
        doc = docs[row["doc"]]
        idx = row["sentence"]
        offset,s = doc.units[idx]
        e = row["proposal"]
        t = s[:e.start-offset]+e.text+s[e.end-offset:]
        if not fits(s,t):
            continue
        pairs.append((row["ref"],"single",s,t))
        if row["series"] not in ("A","D","F") or not idx:
            continue
        previous_words = doc.units[idx-1][1].split()
        while previous_words:
            prefix = " ".join(previous_words)+" "
            if fits(prefix+s,prefix+t):
                pairs.append((row["ref"],"context",prefix+s,prefix+t))
                break
            previous_words.pop(0)
    tasks = set()
    for _,_,x,y in pairs:
        tasks.update(((x,x),(x,y),(y,x),(y,y)))
    tasks = sorted(tasks,key=lambda x:(max(len(tok(x[0])),len(tok(x[1]))),x))
    print("pairs",len(pairs),"scores",len(tasks),flush=True)
    costs = {}
    for i in range(0,len(tasks),8):
        batch = tasks[i:i+8]
        src = [tok(x)+["</s>"] for x,_ in batch]
        trg = [tok(y) for _,y in batch]
        result = t5.score_batch(src,trg,max_input_length=0)
        for pair,words,out in zip(batch,trg,result,strict=True):
            if out.tokens!=words+["</s>"]:
                raise RuntimeError("Unexpected token boundary")
            costs[pair] = sum(out.log_probs)
        if i%160==0:
            print(i,round(time.process_time()-start,3),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  flush=True)
    out = defaultdict(dict)
    for name,kind,x,y in pairs:
        out[name][kind] = [round(costs[x,y]-costs[x,x],6),round(costs[y,x]-costs[y,y],6)]
    dump(output,out)
    print("complete",len(out),round(time.process_time()-start,3),
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def auc(ranked,good):
    n = sum(good(row) for _,row in ranked)
    if n==0 or n==len(ranked):
        return
    total, earlier = 0,0
    for _,block in groupby(sorted(ranked,key=lambda x:x[0]),key=lambda x:x[0]):
        grades = [good(row) for _,row in block]
        pos,neg = sum(grades),len(grades)-sum(grades)
        total += pos*(earlier+neg/2)
        earlier += neg
    return round(total/(n*(len(ranked)-n)),5)


def evaluate(docs,work,scores,output):
    base = read(work/"style.json")
    original = {k:previous(doc,base) for k,doc in docs.items()}
    old = {k:metrics(doc.text,original[k])[1] for k,doc in docs.items()}
    raw = scores.read_bytes()
    answers = read(scores)
    records = {r["ref"]:r for r in all_cases(work,docs) if not r["locked"] and not r["repair"]}
    if not answers.keys()<=records.keys():
        raise ValueError("Unexpected score identifier")

    def summarize(items):
        choices = defaultdict(list)
        for _,row in items:
            if row["grade"]==7:
                choices[row["doc"]].append(row["proposal"])
        gain = sum(metrics(doc.text,original[k]+choices[k])[1]-old[k] for k,doc in docs.items())
        return dict(n=len(items),approved=sum(row["grade"]==7 for _,row in items),
                    risks=sum(row["grade"]<4 for _,row in items),
                    grammar_errors=sum(not row["grade"]&2 for _,row in items),gain=gain)

    results = {}
    for subset,kind in [("all","single"),("stable","single"),("matched","single"),("matched","context")]:
        for label,metric in [("direct",lambda scores:scores[0]),("minimum",min)]:
            rank = []
            for key,score_map in answers.items():
                row = records[key]
                if subset=="matched" and "context" not in score_map:
                    continue
                if subset=="stable" and not row["stable"]:
                    continue
                rank.append((metric(score_map[kind]),row))
            rank.sort(key=lambda t:(-t[0],t[1]["ref"]))
            name = f"{subset}-{kind}-{label}"
            results[name] = dict(total=summarize(rank),
                                 auc_ok=auc(rank,lambda r:r["grade"]==7),
                                 auc_meaning=auc(rank,lambda r:r["grade"]>=4),
                                 top50=summarize(rank[:50]),top100=summarize(rank[:100]),
                                 m1=summarize([(v,r) for v,r in rank if v>=-1]),
                                 m2=summarize([(v,r) for v,r in rank if v>=-2]))
            print(name,results[name]["total"]["n"],results[name]["auc_ok"],results[name]["top50"])
    dump(output, dict(sha256=sha256(raw).hexdigest(),eligible=len(records),
                      scored=len(answers),results=results))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work",type=Path)
    cli.add_argument("models",type=Path)
    cli.add_argument("inputs",nargs="+",type=Path)
    cli.add_argument("--evaluate",type=Path)
    opt = cli.parse_args()
    docs = {d.name:d for d in documents(opt.inputs)}
    scores = opt.work/"scores.json"
    if opt.evaluate:
        evaluate(docs,opt.work,scores,opt.evaluate)
    else:
        score(docs,opt.work,opt.models,scores)
