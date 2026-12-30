"""Small fixed regressions on surface counts. No uploaded text needed at inference."""
import json
from pathlib import Path
import math
import re
import sys
import numpy as np
from wassermark.meaning_text import WORD_RE,width_for
from .trials import MAIL

ROOT=Path(__file__).parent
DATES=re.compile(r'(?<![\w])(?:1[0-9]{3}|20[0-9]{2})\s+год(?:у|а)(?![\w])',re.I)
CYR=re.compile(r'[а-яё]+',re.I)
PROPER=re.compile(r'[А-ЯЁ][а-яё]+')
NUMBER=re.compile(r'\d+')
SENT=re.compile(r'[.!?…]+(?:\s|$)')
QUOTE=re.compile('[«“"]')
FAMILY=re.compile(r'(?:лся|лась|ло|ла|ли|л)\Z')


def features(s):
    seq=WORD_RE.findall(s)
    ru=CYR.findall(s)
    return [1,len(seq),len(DATES.findall(s)),len(SENT.findall(s)),len(NUMBER.findall(s)),
            len(PROPER.findall(s)),len(QUOTE.findall(s)),s.count(','),
            sum(bool(FAMILY.search(x.lower())) for x in ru),sum(len(x)>7 for x in ru),
            len(set(x.lower() for x in ru)),len(s.splitlines())]


def matrix(w,split,profile):
    data=json.loads((ROOT/(split+'.json')).read_text())
    bank={r['id']:r['text'] for r in json.loads((w/'capacity.json').read_text()) if r['split']==split}
    assert [r['id'] for r in data]==list(bank)
    x=np.array([features(bank[r['id']]) for r in data],dtype=float)
    y=np.array([r[profile]['bound'] for r in data])
    return x,y,[r[profile]['packets'] for r in data]


def fit(x,y,k,lam=8):
    z=x[:,:k]
    scale=z.std(axis=0)
    scale[scale==0]=1.
    z=z/scale
    eye=np.eye(k)*lam
    eye[0,0]=0
    return np.linalg.solve(z.T@z+eye,z.T@y)/scale


def assess(y,yhat,packets,margin):
    pred=np.maximum(0,yhat)
    err=pred-y
    mail=MAIL+('h?','я?')
    warnings={}
    for m in mail:
        need=14 if m.endswith('?') else width_for(m)
        below=pred+margin<need
        got=np.array([m in q for q in packets])
        warnings[m]=dict(need=need,n=len(got),success=int(got.sum()),
                warn=int(below.sum()),despite=int((below & got).sum()))
    return dict(mae=round(float(np.abs(err).mean()),4),coverage=round(float(np.mean(-err<=margin)),4),
                warnings=warnings)


def model(w,profile):
    x,y,packets=matrix(w,'train',profile)
    out={}
    for k in (2,3,7,12):
        pred=np.zeros_like(y)
        idx=np.arange(len(y))
        for test in np.array_split(idx,5):
            train=np.setdiff1d(idx,test)
            pred[test]=x[test,:k]@fit(x[train],y[train],k)
        margin=int(math.ceil(np.quantile(y-np.maximum(pred,0.),.95)))+1
        score=assess(y,pred,packets,margin)
        out[str(k)]=dict(coef=list(fit(x,y,k).round(8)),margin=margin,cv=score)
    return out


def train(w):
    result={name:model(w,name) for name in ('v4','v5')}
    for k,d in result.items():
        for m,v in d.items():
            x=v['cv']
            print(k,m,x['mae'],v['margin'],x['coverage'],x['warnings']['h'])
    (ROOT/'fit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


def check(w):
    result={}
    fits=json.loads((ROOT/'fit.json').read_text())
    for name in ('v4','v5'):
        x,y,c=matrix(w,'check',name)
        out={}
        for k,v in fits[name].items():
            pred=x[:,:int(k)]@np.array(v['coef'])
            score=assess(y,pred,c,v['margin'])
            out[k]=score
            print(name,k,score['mae'],score['coverage'],score['warnings']['h'])
        result[name]=out
    (ROOT/'check_predict.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':(train if sys.argv[2]=='train' else check)(Path(sys.argv[1]))
