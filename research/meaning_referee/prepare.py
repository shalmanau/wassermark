"""The independent reviewer gets only the article and potential edits."""
from pathlib import Path
import json
import sys


def run(w):
    p=w/'screen146'
    p.mkdir(exist_ok=True)
    for path in ('test','testlong'):
        for d in json.loads((w/(path+'.json')).read_text()):
            name=d['id']
            s=d['text']
            alternatives=json.loads((w/('teacher' if path=='test' else 'teacher-long')/(name+'.json')).read_text())
            edits=[dict(i=i,old=s[e['start']:e['end']],new=e['text'],location=e['start'])
                   for i,e in enumerate(alternatives)]
            (p/(name+'.json')).write_text(json.dumps(dict(article=s,edits=edits),ensure_ascii=False))


if __name__=='__main__':run(Path(sys.argv[1]))
