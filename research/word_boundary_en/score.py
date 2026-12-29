"""Both writers use their native tokenizer, both blind boundary readers use the same one."""
import json
from pathlib import Path
import sys
from tokenizers import Tokenizer
from research.word_boundary.score import Readers,analyze,LEVELS
from wassermark.wordcode import lexical_text,words
from wassermark.prose_generate import vocabulary
from .blind import permutation,raw,safe_write,MODELS,WEIGHTS
from .workload import HERE,KEYS,ARMS,QUESTIONS


def score(models):
    tok=vocabulary(models/"Qwen3-0.6B/tokenizer.json")
    answers=json.loads((HERE/'answers.json').read_bytes())
    grades=json.loads((HERE/'ratings.json').read_bytes())
    labels={(i,m,a):grade for i in range(len(QUESTIONS)) for (m,a),grade in
            zip(permutation(i),grades[str(i)],strict=True)}
    assert len(answers)==len(labels)==96
    records=[]
    summary={}
    for m in MODELS:
        native=Tokenizer.from_file(str(models/WEIGHTS[m]/"tokenizer.json"))
        pool={k:Readers(tok,k,native=native,lang="en") for k in KEYS}
        group=sorted([row for row in answers if row["model"]==m],key=lambda x:(x['source'],x['arm']))
        assert len(group)==48
        data=[]
        for r in group:
            i,a=r['source'],r['arm']
            s=r['text']
            assert r['key']==KEYS[i%3] and native.decode(r["ids"]).strip().rstrip("\ufffd")==s
            canon=lexical_text(s)
            same=native.encode(canon,add_special_tokens=False).ids==tok.encode(canon,add_special_tokens=False).ids
            obs=pool[r['key']].read(s,r["ids"],a)
            grade=labels.pop((i,m,a))
            data.append(dict({k:v for k,v in r.items() if k not in ("text","ids")},grade=grade,
                             words=len(words(s)),vocabulary_match=same,scores=obs))
        summary[m]=analyze(data,calibrate=False,models=2)
        summary[m]["mismatch"]=sum(not r["vocabulary_match"] for r in data)
        records.extend(data)
    assert not labels
    result=dict(records=records,summary=summary)
    (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    for m in MODELS:
        print(m,"vocabulary mismatch",summary[m]["mismatch"],"gate",summary[m]["gate_rim1"])
        for a in ARMS:
            print(m,a,summary[m][a]["quality"])
        for q in LEVELS:
            for x in ("kgw","clockmark","rim3","rim1"):
                d=summary[m][str(q)][x]
                print(m,q,x,*[d.get(k,'-') for k in ("clean","replace","all","quality_all","worst","tight","quality_worst")])


if __name__=="__main__":
    models=Path(sys.argv[1])
    if len(sys.argv)==3:
        rows,run=raw(Path(sys.argv[2]),models)
        safe_write(HERE/"answers.json",json.dumps(list(rows.values()),ensure_ascii=False,indent=2)+"\n")
        safe_write(HERE/"run.json",json.dumps(run,indent=2)+"\n")
    score(models)
