"""Fresh reader process receiving only visible text. Blinded to source and edit choices."""
from .project import read,Translator
from wassermark.meaning_text import words
from pathlib import Path
import json
import sys
import time
import hashlib


def test(work,folder,out):
    tests=json.loads((folder/'private.json').read_text())
    translator=Translator(work,width=3)
    records=[]
    for row in tests:
        t=time.monotonic()
        old=row['en']
        msg=row['message']
        value=read(old,row['weak'])
        changed=translator.whole(row['text'])
        val=read(changed,row['weak'])
        info=dict(id=row['id'],seconds=round(time.monotonic()-t,3),
                  read_english=value==msg,read_beam3=val==msg,wrong=bool(val and val!=msg),
                  en_words=len(words(old)),beam3_words=len(words(changed)),words_equal=words(old)==words(changed),
                  sha_english=hashlib.sha256(old.encode()).hexdigest(),
                  sha_beam3=hashlib.sha256(changed.encode()).hexdigest())
        records.append(info)
        print(row['id'],info['seconds'],info['read_english'],info['read_beam3'],flush=True)
        out.write_text(json.dumps(records,indent=2)+'\n')
        (folder/(row['id']+'-beam3.txt')).write_text(changed)


if __name__=='__main__':test(*map(Path,sys.argv[1:]))
