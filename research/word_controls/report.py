"""Fixed family of 90 null comparisons and calibration of already frozen positives."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

from research.word_boundary.workload import KEYS as RU
from research.word_boundary_en.workload import KEYS as EN
from research.word_calibration.report import calibrated

RULES=('rim1','kgw','clockmark')
LEVELS=(.01,.001)
KEYS=dict(en=EN,ru=RU)
HERE=Path(__file__).parent


def evidence(count,n,a):
    test=binomtest(count,n,a,alternative='greater')
    return dict(k=count,n=n,ci=list(binomtest(count,n).proportion_ci()),p=test.pvalue,
                adjusted=min(1.,90*test.pvalue))


def audit(lang):
    groups=["human","chat"]+(["wiki"] if lang=="ru" else [])
    checks=[]
    with np.load(HERE/(lang+".npz"),allow_pickle=False) as scores:
        for i,k in enumerate(KEYS[lang]):
            assert max(scores["err_"+str(k)])<=1.e-10
            for method in RULES:
                blocks=[scores[g+"_"+method][:,i] for g in groups]
                n=len(blocks[0])//2
                assert all(len(b)==2*n and np.all((b>=0)&(b<=1)) for b in blocks)
                cal=[v[:n] for v in blocks]
                for a in LEVELS:
                    cutoff=min(float(np.sort(t)[int((n+1)*a)-1]) for t in cal)
                    for g,b in zip(groups,blocks,strict=True):
                        x=b[n:]
                        safe=calibrated(x,cal)
                        assert np.array_equal(safe<=a,(x<=a)&(x<cutoff))
                        checks.append(dict(lang=lang,key=k,method=method,level=a,group=g,cutoff=cutoff,
                             raw=evidence(int((x<=a).sum()),n,a),all=evidence(int((safe<=a).sum()),n,a)))
    return checks


def performance(rows,model,lang,cutoffs):
    outcomes=[]
    for a in LEVELS:
        for name,arm in zip(RULES,("tracks","kgw","clockmark"),strict=True):
            group=[r for r in rows if r['arm']==arm and r["model"]==model]
            assert len(group)==12
            for mode in ('raw','all'):
                keys=['clean','all','retype']+(['worst','tight'] if name=='rim1' else [])
                fields={m:0 for m in keys}
                fields.update({"quality_"+m:0 for m in keys})
                for r in group:
                    threshold=1. if mode=="raw" else cutoffs[lang,r['key'],name,a]
                    for m in keys:
                        p=r["scores"][name][m]
                        hit=p<=a and p<threshold
                        fields[m]+=int(hit)
                        fields["quality_"+m]+=int(hit and r["grade"]=="11")
                outcomes.append(dict(model=model,lang=lang,method=name,level=a,mode=mode,**fields))
    return outcomes


def run():
    checks=audit("en")+audit("ru")
    assert len(checks)==90
    primary=next(d for d in checks if (d["key"],d["group"],d["method"],d["level"])==
                 (635309,"human","rim1",.01))
    print("primary",primary)
    rng=[]
    for lang in ('ru','en'):
        for method in RULES:
            for a in LEVELS:
                rows=[r for r in checks if (r['method'],r['lang'],r['level'])==(method,lang,a)]
                bounds={}
                for mode in ("raw","all"):
                    v=[r[mode]["k"] for r in rows]
                    bounds[mode]=[min(v),max(v),int(sum(r[mode]["adjusted"]<.05 for r in rows))]
                rng.append(dict(lang=lang,method=method,level=a,n=rows[0]['raw']['n'],**bounds))
                print(lang,method,a,bounds)
    for mode in ('raw','all'):
        print(mode,"alerts",sum(r[mode]['adjusted']<.05 for r in checks))
    (HERE/"results.json").write_text(json.dumps(dict(summary=rng,records=checks),indent=2,allow_nan=False)+"\n")
    cutoffs={(r['lang'],r['key'],r['method'],r['level']):r["cutoff"] for r in checks}
    sources={'ru':HERE.parent/"word_boundary"/"results.json",
             'en':HERE.parent/"word_boundary_en"/"results.json"}
    if all(s.exists() for s in sources.values()):
        outcomes=[]
        for lang,s in sources.items():
            data=json.loads(s.read_bytes())
            for model in (("ar","fast") if lang=="en" else ("ar",)):
                scored=performance(data['records'],model,lang,cutoffs)
                summary=data['summary'] if lang=='ru' else data['summary'][model]
                for r in scored:
                    if r['mode']=='raw':
                        block=summary[str(r['level'])][r['method']]
                        assert (r['quality_all'],r['clean'])==(block['quality_all'],block['clean'])
                    elif lang=='ru' and r['method']=='rim1':
                        block=summary[str(r['level'])]['calibrated']
                        assert (r['quality_worst'],r['clean'])==(block['quality_worst'],block['clean'])
                outcomes.extend(scored)
        (HERE/"positive.json").write_text(json.dumps(outcomes,indent=2)+"\n")


if __name__=="__main__":
    run()
