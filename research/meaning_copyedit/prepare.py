"""Blind display, no hint about the writer, cover or target."""
from pathlib import Path
import random
from hashlib import sha256
import sys
import json


def cases(w):
    rows=[]
    for group,methods,mail in [
        ('test',[('teacher-packets',''),('bag','-2')],'h'),
        ('testlong',[('long-packets',''),('bag','-6')],'да')]:
        for d in json.loads((w/(group+'.json')).read_text()):
            for folder,extra in methods:
                f=w/folder/(d['id']+extra+'-'+mail+'.json')
                rows.append(dict(group=group,name=d['id'],file=f,message=mail,method=folder))
    random.Random(137263).shuffle(rows)
    return rows


def run(w):
    path=w/'proofread'
    path.mkdir(exist_ok=True)
    total=0
    for i,c in enumerate(cases(w)):
        p=c['file']
        if not p.exists():continue
        output=path/f'{i:03}.txt'
        text=json.loads(p.read_text())['text']
        output.write_text(text)
        total+=1
    print(total)


if __name__=='__main__':run(Path(sys.argv[1]))
