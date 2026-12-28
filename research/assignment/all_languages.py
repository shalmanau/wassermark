"""Recompute the held-out overview using only the published prediction counts."""
import csv
from pathlib import Path
import math
import statistics

HERE=Path(__file__).parent
NAMES={'rus':'Русский','deu':'Немецкий','fra':'Французский','bel':'Белорусский',
       'eng':'Английский Tatoeba','qqp':'Вопросы QQP'}
METHODS=('U_linear6','U_step6','W_dp','M_dp','raw_rank','white_rank')


def read():
    for lang in NAMES:
        roots=[HERE/'results'/lang,HERE.parent/'fractional/results'/lang]
        assert (roots[0]/'vectors.sha256').read_bytes()==(roots[1]/'vectors.sha256').read_bytes()
        for seed in [2027,2039,2053]:
            for n in (8,12,16):
                for root in roots:
                    with (root/f'{n}-{seed}.csv').open() as f:
                        for r in csv.DictReader(f):
                            assert (int(r['n']),int(r['seed']),r['lang'])==(n,seed,lang)
                            if r['mode']!='cal':
                                continue
                            for name in ['fp','tp']:
                                num,total=int(r[name]),int(r['lists'])
                                assert 0<=num<=total
                                assert math.isclose(num/total,float(r[name+'r']),abs_tol=1.e-10)
                            yield r


def overview():
    data=list(read())
    out=[]
    for alpha in ['0.01','0.001']:
        out.extend([f'### Номинальный уровень {float(alpha)*100:g}%'.replace('.',','),'',
                    '| Выборка | Списков | '+' | '.join(METHODS)+' |','|---|---:|'+'---:|'*len(METHODS)])
        for lang,name in NAMES.items():
            items={r['method']:r for r in data if r['lang']==lang and r['n']=='12' and r['seed']=='2027' and
                   r['alpha']==alpha and r['scenario']=='trans_delete'}
            if not items:
                assert alpha=='0.001' and lang=='bel'
                continue
            assert len({r['lists'] for r in items.values()})==1
            out.append('| '+name+' | '+items[METHODS[0]]['lists']+' | '+
                       ' | '.join(f"{items[m]['tp']} / {items[m]['fp']}" for m in METHODS)+' |')
        out.append('')
    out.extend(['### Повторяемость относительного выигрыша U_linear6 над U_step6','',
                '| Сценарий | Размер списка | Доля положительных разностей | Медиана разности, п.п. | Диапазон, п.п. |',
                '|---|---:|---:|---:|---:|'])
    for scenario,title in [('trans_delete','Удаление четверти'),('trans_swap','Обмен соседей')]:
        for n in ['8','12','16']:
            def collect(method):
                return {(r['lang'],r['seed']):float(r['tpr']) for r in data if r['n']==n and r['method']==method
                          and r['alpha']=='0.01' and r['scenario']==scenario}
            a,b=collect('U_linear6'),collect('U_step6')
            assert a.keys()==b.keys() and len(a)==18
            d=[(a[k]-b[k])*100 for k in a]
            out.append(f'| {title} | {n} | {sum(t>0 for t in d)}/{len(d)} | {statistics.median(d):.2f} | {min(d):.2f} … {max(d):.2f} |'.replace('.',','))
    return '\n'.join(out)+'\n'


if __name__=='__main__':
    print(overview(),end='')
