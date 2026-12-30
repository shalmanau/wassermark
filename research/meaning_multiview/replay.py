"""Fresh inference on a completely assembled article. No lookup table in generation or reading."""
from __future__ import annotations

from pathlib import Path
from hashlib import sha256
import json
import sys
import time
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import SEED,WORD_RE,words
from .joint import assessment, cached,render
from .prepare import src_id, Translator
from .translate import render as translate


def readings(x,mail):
    def score(y):return assessment(y,mail,SEED)
    def replace(token):
        alt=('example' if token.group().lower()!='example' else 'sample')
        return x[:token.start()]+alt+x[token.end():]
    tokens=list(WORD_RE.finditer(x))
    return dict(sha256=src_id(x),length=len(x),words=len(tokens),exact=score(x),
                retyped=score(' '.join(x.upper().replace('Ё','Е').split())),
                single=[score(replace(tokens[i])) for i in (0,len(tokens)//2,len(tokens)-1)])


def cold(w,name,mode,mail,width):
    text=(w/'joint_packets'/f'{name}-{mode}-{mail}.txt').read_text()
    net=Translator(w,width=int(width))
    # No read of a cache, source or edit positions until output is complete.
    t=time.monotonic()
    translated=[]
    for i,(_,s) in enumerate(sentences(text),1):
        translated.append(translate(net,s))
        if i%100==0:print(name,i,round(time.monotonic()-t,1),flush=True)
    full=' '.join(translated)
    folder=w/'cold'
    folder.mkdir(exist_ok=True)
    stem=f'{name}-{mode}-{mail}-{width}'
    (folder/(stem+'.txt')).write_text(full)
    result=dict(name=name,mode=mode,mail=mail,width=width,seconds=round(time.monotonic()-t,3),
                source=readings(text,mail),output=readings(full,mail))
    try:
        view=cached(w,width,{'id':name})
        ref=[view(s) for _,s in sentences(text)]
    except KeyError:
        pass
    else:
        result.update(different=sum(a!=b for a,b in zip(translated,ref,strict=True)),
                      phrases=len(ref),match=full==' '.join(ref))
    print(result,flush=True)
    (Path(__file__).parent/('replay-'+stem+'.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':cold(Path(sys.argv[1]),*sys.argv[2:])
