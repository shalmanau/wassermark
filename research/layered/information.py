"""Information split for the fitted, fixed 32-symbol histograms of S11."""
import json
from pathlib import Path
import numpy as np
from research.local_reliability.score import pava, table

ROOT=Path(__file__).parent
TRAIN=ROOT.parent/'local_reliability/pilot.json'


def partitions(k):
    if k not in range(6):
        raise ValueError('unknown prefix length')
    hist=np.array(json.loads(TRAIN.read_bytes())['counts'])
    densities=[pava(h+2.)*32/(h.sum()+64.) for h in hist]
    layers=[]
    for f in densities:
        means=f.reshape(1<<k,-1).mean(axis=1)
        full=np.mean(f*np.log2(f))
        common=np.mean(means*np.log2(means))
        conditional=np.mean(f*np.log2(f/np.repeat(means,32>>k)))
        if not np.isclose(full,common+conditional):
            raise ArithmeticError('KL decomposition')
        support=table(np.repeat(means,32>>k))
        layers.append(dict(full=float(full),common=float(common),rest=float(conditional),coarse=support))
    avg={kind:float(np.average([s[kind] for s in layers],weights=hist.sum(axis=1)))
         for kind in ('full','common','rest')}
    return dict(by_group=layers,weighted=avg,fraction=avg['common']/avg['full'])


if __name__=='__main__':
    data={str(k):partitions(k) for k in range(6)}
    for k,r in data.items():
        print(k,round(r['fraction'],4),{s:round(v,5) for s,v in r['weighted'].items()})
    data['gate']=.10<=data['1']['fraction']<=.50
    (ROOT/'information.json').write_text(json.dumps(data,indent=2)+'\n')
