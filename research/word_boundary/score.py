"""Public text comparison. Only 'raw_ids' uses generation-time token IDs."""
import json
from pathlib import Path
import re
import sys
import time
import numpy as np
from scipy.stats import binomtest

from research.clock_race.controls import AdjacentRace, KGW
from wassermark.prose_generate import vocabulary
from wassermark.word_tracks import TrackReader
from wassermark.word_track_race import TrackRace
from wassermark.word_track_profile import profile
from wassermark.wordcode import lexical_text,words
from .blind import permutation,raw,safe_write
from .workload import HERE,KEYS,ARMS,QUESTIONS

LEVELS=(.01,.001)
RULES=('kgw','kgw_z','clockmark','rim1','rim3','calibrated')
ACTIVE=dict(kgw="kgw",kgw_z="kgw",clockmark="clockmark",rim1="tracks",rim3="tracks",calibrated="tracks")
EDIT=("clean","insert","replace","delete")
LEX=re.compile("[a-zа-яё]+",re.I)


def variations(t,lang="ru"):
    terms=list(LEX.finditer(t))
    first={"clean":t,"retype":lexical_text(t).upper().replace(' ','   ')}
    if not terms:
        return dict(first,**{v:'' for v in EDIT[1:]})
    m=terms[len(terms)//2]
    a,b=t[:m.start()],t[m.end():]
    first_word,other=("действительно","обычно") if lang=="ru" else ("actually","usually")
    new=first_word if m[0].lower()!=first_word else other
    d=dict(first,insert=a+new+" "+t[m.start():],replace=a+new+b,delete=a+b)
    original=words(t)
    i=len(original)//2
    assert words(d['retype'])==original
    assert words(d['insert'])==original[:i]+[new]+original[i:]
    assert words(d['replace'])==original[:i]+[new]+original[i+1:]
    assert words(d['delete'])==original[:i]+original[i+1:]
    return d


def clock_ms(call):
    start=time.process_time_ns()
    v=call()
    return v,(time.process_time_ns()-start)/1.e6


class Readers:
    def __init__(self,tok,key,native=None,lang="ru"):
        secret=np.random.default_rng([8,key]).bytes(32)
        self.tok=tok if native is None else native
        self.lang=lang
        self.race=TrackRace(tok,secret)
        self.kgw=KGW(key)
        self.clock=AdjacentRace(secret,np.random.default_rng(42))
        self.tracks={m:TrackReader(self.race,mode=m,scale=3) for m in ("rim1","rim3")}

    def ids(self,t):
        return self.tok.encode(t,add_special_tokens=False).ids

    def read(self,t,ids,arm):
        vs=variations(t,self.lang)
        scores={}
        if arm in ("plain","kgw"):
            f=self.kgw.detect
            z,ms=clock_ms(lambda:f(self.ids(t)))
            observations={k:(f(self.ids(v)) if k!='clean' else z) for k,v in vs.items()}
            observations['raw_ids']=f(ids)
            for k,rule in (("pairs","kgw"),("z","kgw_z")):
                scores[rule]=dict({label:s[k] for label,s in observations.items()},read_ms=ms)
        if arm in ("plain","clockmark"):
            f=self.clock.detect
            q,ms=clock_ms(lambda:f(self.ids(t))['direction'])
            scores['clockmark']=dict({k:(f(self.ids(v))['direction'] if k!='clean' else q)
                                      for k,v in vs.items()},read_ms=ms,raw_ids=f(ids)['direction'])
        if arm in ("plain","tracks"):
            for mode,r in self.tracks.items():
                p,ms=clock_ms(lambda:r.detect(t))
                c,audit_ms=clock_ms(lambda:r.certify(t))
                out={k:r.detect(v) for k,v in vs.items()}
                assert out["clean"]==out['retype']==p==c.clean
                for edit,kind in zip(EDIT[1:],("insertion","substitution","deletion"),strict=True):
                    assert out[edit]<=getattr(c,kind)<=c.worst
                out.update(worst=c.worst,read_ms=ms,audit_ms=audit_ms)
                if arm=="tracks":
                    q=profile(r,t,verify=True)
                    assert max(out[k] for k in EDIT)<=q.upper<=c.worst
                    assert p<=q.lower<=q.upper
                    out.update(tight=q.upper,witness=q.lower)
                scores[mode]=out
        for obs in scores.values():
            obs['all']=max(obs[k] for k in EDIT)
        return scores


def paired(a,b,name,corrections):
    gain=sum(x[name] and not y[name] for x,y in zip(a,b,strict=True))
    loss=sum(y[name] and not x[name] for x,y in zip(a,b,strict=True))
    p=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.
    return dict(gain=gain,loss=loss,p=p,adjusted=min(1.,corrections*p))


def analyze(data,*,calibrate=True,models=1):
    costs=json.loads((HERE/'calibration.json').read_bytes())['summary']['thresholds'] if calibrate else None
    results={}
    for arm in ARMS:
        block=[r for r in data if r['arm']==arm]
        assert len(block)==len(QUESTIONS) and [r['source'] for r in block]==list(range(len(block)))
        total=sum(r["tokens"] for r in block)
        results[arm]=dict(quality=sum(r["grade"]=="11" for r in block),
            content=sum(int(r["grade"][0]) for r in block),language=sum(int(r["grade"][1]) for r in block),
            capped=sum(r['capped'] for r in block),tokens=total,seconds=sum(r["seconds"] for r in block),
            words=sum(r['words'] for r in block),sec_per100=100*sum(r['seconds'] for r in block)/max(1,total),
            sampler_per100=100*sum(r['sampler'] for r in block)/max(1,total))
    for level in LEVELS:
        by_level={}
        vectors={}
        for rule in RULES:
            if not calibrate and rule=="calibrated":
                continue
            label="rim1" if rule=="calibrated" else rule
            def metrics(r):
                score=r["scores"][label]
                cutoff=min(costs[str(r['key'])][str(level)]) if rule=="calibrated" else 1.
                res={m:(p<=level and p<cutoff) for m,p in score.items() if not m.endswith("_ms")}
                for m in ("clean","worst","all","tight"):
                    if m in res:
                        res["quality_"+m]=res[m] and r['grade']=="11"
                return res
            group=[r for r in data if r['arm']==ACTIVE[rule]]
            controls=[metrics(r) for r in data if r['arm']=="plain"]
            vec=[metrics(r) for r in group]
            vectors[rule]=vec
            info={m:sum(r[m] for r in vec) for m in vec[0]}
            info["false"]={m:sum(r[m] for r in controls) for m in controls[0] if not m.startswith('quality_')}
            info["ms"]={k:np.percentile([r['scores'][label][k] for r in group],[50,95]).tolist()
                        for k in group[0]['scores'][label] if k.endswith('_ms')}
            info["ci"]={m:list(binomtest(info[m],len(group)).proportion_ci())
                        for m in ("clean","all","worst","quality_worst") if m in info}
            by_level[rule]=info
        for other in ("kgw","clockmark","rim3"):
            tests,n=(("worst","quality_worst"),4) if other=="rim3" else (("all","quality_all"),8)
            by_level["vs_"+other]={m:paired(vectors['rim1'],vectors[other],m,n*models) for m in tests}
        results[str(level)]=by_level
    for method in (('rim1','calibrated') if calibrate else ('rim1',)):
        z=results["0.01"][method]
        results["gate_"+method]=bool(z["clean"]>=8 and z["worst"]>=5 and z["quality_worst"]>=4 and
                 results["0.001"][method]["quality_worst"]>=2 and results['tracks']['quality']>=results['plain']['quality']-2)
    return results


def score(tokenizer):
    tok=vocabulary(tokenizer)
    readers={k:Readers(tok,k) for k in KEYS}
    answers=json.loads((HERE/'answers.json').read_bytes())
    grades=json.loads((HERE/'ratings.json').read_bytes())
    labels={(i,m,a):grade for i in range(len(QUESTIONS)) for (m,a),grade in
            zip(permutation(i),grades[str(i)],strict=True)}
    assert len(answers)==len(labels)==48
    data=[]
    for r in sorted(answers,key=lambda x:(x['source'],x['arm'])):
        i,a=r['source'],r['arm']
        assert r['key']==KEYS[i%3] and tok.decode(r["ids"]).strip().rstrip("\ufffd")==r["text"]
        obs=readers[r['key']].read(r['text'],r['ids'],a)
        grade=labels.pop((i,r['model'],a))
        data.append(dict({k:v for k,v in r.items() if k not in ("text","ids")},grade=grade,
                         words=len(words(r["text"])),scores=obs))
    assert not labels
    result=dict(records=data,summary=analyze(data))
    (HERE/"results.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    for a in ARMS:
        print(a,result["summary"][a])
    for q in LEVELS:
        for x in RULES:
            d=result["summary"][str(q)][x]
            print(q,x,*[d.get(k,'-') for k in ("clean","replace","all","quality_all","worst","tight","quality_worst")])
    print("gate",result["summary"]["gate_rim1"],result["summary"]["gate_calibrated"])


if __name__=="__main__":
    models=Path(sys.argv[1])
    if len(sys.argv)==3:
        rows,run=raw(Path(sys.argv[2]),models)
        safe_write(HERE/"answers.json",json.dumps(list(rows.values()),ensure_ascii=False,indent=2)+"\n")
        safe_write(HERE/"run.json",json.dumps(run,indent=2)+"\n")
    score(models/"Qwen3-0.6B/tokenizer.json")
