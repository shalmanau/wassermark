"""Re-use only completed fixed MT views of public data. Never condition proposals on the code."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
import time
from research.meaning_select.wide import search
from research.meaning_multiview.joint import project, constrained, render
from research.meaning_multiview.prepare import read_cache,src_id
from research.meaning_multiview.replay import readings
from .attacks import transformed
from .evaluate import docs,variants,HERE


def run(w,*,cold=False):
    results=[]
    root=w/'teacher-attacks'
    for doc in list(docs(w))[:12]:
        name=doc['id']
        status=root/(name+'-joint.json')
        if not status.exists():continue
        output=root/(name+'-wide.json')
        if output.exists():
            record=json.loads(output.read_text())
            if not cold or not record['success'] or 'translate' in record:
                results.append(record)
                continue
        _,edits=variants(w,name,doc['text'])
        prior=json.loads(status.read_text())
        cache=read_cache(root/(name+'-words.jsonl'))
        views=[lambda s:s,lambda s:cache[src_id(s)]]
        start=time.process_time()
        mv,bs=project(doc,edits,views)
        meta={}
        def solver(choices,target,width):
            found,meta['exhaustive']=search(choices,target,width)
            return found
        info,q=constrained(doc,mv,bs,views,'h',selector=solver)
        record=dict(id=name,base=prior['success'],success=bool(q),search=info,**meta,
                    seconds=round(time.process_time()-start,4),
                    peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if q:
            output.with_suffix('.txt').write_text(q.text)
            (root/(name+'-wide-packet.json')).write_text(json.dumps(asdict(q),ensure_ascii=False))
            reference=render(q.text,views[1])
            (root/(name+'-wide-cached.txt')).write_text(reference)
            record.update(ru=readings(q.text,'h'),en=readings(reference,'h'))
            if cold:
                for target in ('translate','beam3'):
                    out=root/(name+'-wide-'+target+'.txt')
                    record[target]=transformed(w,q.text,'h',target,out)
                    record[target]['same_as_precomputed']=src_id(reference)==record[target]['sha256']
        print(name,record['base'],bool(q),info.get('changes'),record['seconds'],record['peak_kib'],flush=True)
        results.append(record)
        output.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
        (HERE/'expanded.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    (HERE/'expanded.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),cold='--cold' in sys.argv)
