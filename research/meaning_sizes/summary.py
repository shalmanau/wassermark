"""Aggregate by source first, counting every attempted packet and reading."""
from collections import Counter
import json
from .run import MSG, HERE


def summarize(rows):
    results=[]
    for msg in MSG:
        trials={r['id']:next(t for t in r['results'] if t['msg']==msg) for r in rows}
        first=next(iter(trials.values()))
        assert all(t['typed'] for t in trials.values() if t['ok'])
        item=dict(message=msg,bits=first['bits'],required=first['required'])
        for group in ('short','long','news'):
            col=[trials[r['id']] for r in rows if r['group']==group]
            item[group]=sum(t['ok'] for t in col)
        results.append(item)
        print(msg,first['bits'],first['required'],item['short'],item['long'],item['news'])
    items=[]
    all_random=[]
    for r in rows:
        if r['group']=='short':continue
        targets=[t for t in r['results'] if t['random']]
        all_random.extend(targets)
        assert len(targets)==8 and all(t['bits']==64 for t in targets)
        cnt=Counter(t.get('single','refused') for t in targets)
        methods=Counter(t.get('method','refused') for t in targets)
        record=dict(id=r['id'],sent=sum(t['ok'] for t in targets),single=dict(cnt),methods=dict(methods))
        print(r['id'],record['sent'],dict(cnt),dict(methods))
        items.append(record)
    print('number of successes in 80',sum(t['ok'] for t in all_random))
    print('single',dict(Counter(t.get('single','refused') for t in all_random)))
    print('>=6/8',sum(t['sent']>=6 for t in items))
    print('required',dict(Counter(t['required'] for t in all_random)))
    (HERE/'summary.json').write_text(json.dumps(dict(fixed=results,numbers=items),ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':summarize(json.loads((HERE/'result.json').read_text()))
