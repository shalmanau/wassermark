"""Fit once, then verify all rational upper and lower bounds without HiGHS."""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import json
from pathlib import Path
from time import process_time

from .channel import Channel
from .experiment import collect


LEVELS=(F(1,100),F(1,1000))
WIDTHS=(1,2,256,2**16,2**64)


def known(doc):
    layout=collect(doc)
    assert len({' '.join(p) for p in layout.phrases})==layout.k
    rows=[]
    for row in layout.neighbours:
        rivals=[int(j) for j in row if j>=0]
        if not rivals:
            raise ValueError('isolated vertex, define how to handle before solving')
        assert len(set(rivals))==len(rivals)
        rows.append({j:F(1,len(rivals)) for j in rivals})
    return rows


def signature(certificate):
    return json.dumps(certificate,sort_keys=True)


def analyse(rows,widths=WIDTHS,reference=None):
    k=len(rows)
    pool=[]
    where={}
    levels={}
    for alpha in LEVELS:
        level=levels[str(alpha)]={}
        for m in widths:
            results=level[str(m)]={}
            for name,pi in [('free',None),('uniform',[F(1,k)]*k)]:
                channel=Channel(rows,m,alpha,pi)
                entry=results[name]={'pmax':str(channel.pmax)}
                for fixed,key in [(False,'best'),(True,'clean')]:
                    if reference is None:
                        cert=channel.optimize(fixed)['certificate']
                    else:
                        idx=reference['levels'][str(alpha)][str(m)][name][key]['certificate']
                        cert=reference['pool'][idx]
                    tag=signature(cert)
                    if tag not in where:
                        where[tag]=len(pool)
                        pool.append(cert)
                    check=channel.verify(cert,fixed)
                    assert check['LP_attainable']
                    if F(check['upper'])-F(check['lower'])>F(1,10**8*m):
                        raise ArithmeticError(check)
                    entry[key]={'certificate':where[tag],
                                **{field:check[field] for field in ('lower','upper','p')}}
    return dict(k=k,r=channel.r,levels=levels,pool=pool)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).with_name('frontier.json'))
    parser.add_argument('--verify',action='store_true',help='Use saved rational certificates only')
    args=parser.parse_args()
    saved=json.loads(args.out.read_text()) if args.verify else {}
    output={}
    for doc in (3,15):
        t=process_time()
        rows=known(doc)
        result=output[str(doc)]=analyse(rows,reference=saved.get(str(doc)))
        print('doc',doc,'K',result['k'],'r',result['r'],'CPU',process_time()-t)
        for level,data in result['levels'].items():
            for width in ('1','2'):
                for name,row in data[width].items():
                    print(level,width,name,row)
    if args.verify:
        assert saved==output
        print('Verified all rational bounds')
    else:
        args.out.write_text(json.dumps(output,separators=(',',':'))+'\n')


if __name__=='__main__':
    main()
