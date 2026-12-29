"""Recompute paired hits on identical groups, preserving the original masking plans."""
import csv
from pathlib import Path
import sys
import json
from scipy.stats import binomtest
from ..generated import read_views,attacks,all_scores,null_p

HERE=Path(__file__).parent


def run(folder):
    with (HERE/"metrics.csv").open() as f:
        targets={(r["model"],r["scenario"],r["method"],float(r["alpha"])):int(r["tp"])
                 for r in csv.DictReader(f) if r["view"]=="completion" and r["seed"]=="2027"}
    rows=[]
    for model in ("ar","fast"):
        views=read_views(folder/(model+"-completion.npz"),32)
        plans=attacks("sci",12,32)
        for tag in ("de","ru"):
            scores=all_scores(views["en"],views[tag],2027,plans,labels=("en",tag))
            for suffix in ("","_delete","_swap"):
                scenario=tag+suffix
                vals=scores[scenario]
                for alpha in (.01,.001):
                    mask=[]
                    for method in ("M_dp","W_dp"):
                        _,p=null_p(method,vals[method],9 if suffix=="_delete" else 12,12)
                        y=p[:,1]<=alpha
                        assert int(y.sum())==targets[model,scenario,method,alpha]
                        mask.append(y)
                    a,b=mask
                    gain=int((a&~b).sum())
                    loss=int((b&~a).sum())
                    p=float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.
                    rows.append(dict(model=model,scenario=scenario,alpha=alpha,gain=gain,
                                     loss=loss,n=len(a),p=p,adjusted=min(1.,p*24)))
    assert len(rows)==24
    (HERE/"paired.json").write_text(json.dumps(rows,indent=2)+"\n")
    for item in sorted(rows,key=lambda x:x["p"])[:4]:
        print(item)


if __name__=="__main__":
    run(Path(sys.argv[1]))
