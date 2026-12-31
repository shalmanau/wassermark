"""Re-read all accepted website trials, using their independent source-free API."""
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
from research.meaning_transfer_news.measure import api, digest
from wassermark.meaning_text import WORD_RE
from .web import HERE


def classify(reply,m):
    if reply.get('ambiguous'):return 'ambiguous'
    if reply.get('possible'):return 'tentative'
    if not reply['ok']:return 'absent'
    return 'exact' if reply['message']==m else 'wrong'


def evaluate(w,port):
    data=json.loads((HERE/'web.json').read_text())
    out=[]
    for row in data:
        for t in row['trials']:
            if not t['ok']:continue
            mid=t['message']
            txt=(w/'web140'/(row['id']+'-'+mid+'.txt')).read_text()
            assert digest(txt)==t['sha256']
            def get(s):return classify(api(port,'reveal',text=s),mid)
            assert get(txt)=='exact'
            plain=get(' '.join(txt.upper().replace('Ё','Е').split()))
            tokens=list(WORD_RE.finditer(txt))
            trials=[]
            for p in (0,len(tokens)//2,len(tokens)-1):
                m=tokens[p]
                rep='случай' if m[0].lower()=='пример' else 'пример'
                trials.append(get(txt[:m.start()]+rep+txt[m.end():]))
            out.append(dict(id=row['id'],group=row['group'],message=mid,
                      output=digest(txt),retyped=plain,single=trials))
    (HERE/'web_checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    for section in ('short','long','news'):
        for m in ['h','да','64']:
            targets=[x for x in out if x['group']==section and
                (len(x['message'])==16 if m=='64' else x['message']==m)]
            if targets:
                print(section,m,len(targets),Counter(x['retyped'] for x in targets),
                      Counter(q for x in targets for q in x['single']),flush=True)
    elapsed=[t['seconds'] for row in data for t in row['trials'] if t['ok']]
    print('median and maximum including HTTP',statistics.median(elapsed),max(elapsed))


if __name__=='__main__':evaluate(Path(sys.argv[1]),int(sys.argv[2]))
