"""Re-read every Kaggle output through a second process. No original in a request."""
from pathlib import Path
import sys
import json
from collections import Counter
import csv
from research.meaning_transfer_news.measure import api,digest

HERE=Path(__file__).parent


def check(work,port):
    folder=work/'beams148'
    data=json.loads((folder/'beam.json').read_text())
    totals=Counter()
    for row in data['items']:
        for mode,views in row['files'].items():
            for kind,r in views.items():
                s=(folder/(row['id']+'-'+mode+'-'+kind+'.txt')).read_text()
                assert digest(s)==r['sha']
                hit=api(port,'reveal',text=s)
                r['status']=('exact' if hit.get('message')==row['msg'] else
                     'wrong' if hit['ok'] else 'tentative' if 'possible' in hit else 'absent')
                if mode!='base' and kind!='R':
                    prediction=row['search'][mode]['expected'].get(kind[1:])
                    if prediction:r['same_as_sender']=prediction==r['sha']
                totals[row['msg'],mode,kind,r['status']]+=1
    print(sorted(totals.items()))
    if (HERE/'ratings.tsv').exists():
        labels=json.loads((HERE/'labels.json').read_text())
        lines=(work/'review148/pairs.jsonl').read_text()
        assert digest(lines)==labels['sha256']
        ratings=list(csv.DictReader((HERE/'ratings.tsv').read_text().splitlines(),delimiter='\t'))
        assert [x['code'] for x in ratings]==[json.loads(s)['code'] for s in lines.splitlines()]
        summary=Counter()
        for r in ratings:
            name,view=labels['items'][r['code']].split('-one-')
            q=next(x for x in data['items'] if x['id']==name)['files']['one'][view]
            q['rating']=[int(r[k]) for k in ('meaning','grammar','style')]
            summary[view,'any']=summary[view,'any']+int(any(q['rating']))
            summary[view,'major']=summary[view,'major']+int(max(q['rating'])==2)
            summary[view,'substantial meaning']=summary[view,'substantial meaning']+int(q['rating'][0]==2)
        print(summary)
    (HERE/'result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':check(Path(sys.argv[1]),int(sys.argv[2]))
