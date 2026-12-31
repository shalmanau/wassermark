"""Fresh OPUS-MT passes on the single frozen CPU selection and a local ruT5 control."""
from pathlib import Path
import json
import multiprocessing as mp
import sys
import time

from wassermark.meaning_editor import sentences
from wassermark.meaning_bag import read
from wassermark.meaning_sparse import Found
from .kaggle_t5 import Paraphrase
from .replay import readings
from .prepare import Translator,src_id
from .translate import render

NET=None
MODE=None


def load(w,mode):
    global NET,MODE
    MODE=mode
    if mode=='P':
        NET=Paraphrase(w/'rut5-ct2',w/'runtime'/'spiece.model',device='cpu',dtype='int8')
    else:
        NET=Translator(w,width=1 if mode=='E' else 3)


def translate(s):
    if MODE=='P':return NET.generate(s,1)
    return render(NET,s)


def run(w,folder,mode,workers=3):
    meta=json.loads((folder/'multi.json').read_text())
    original=(folder/'R.txt').read_text()
    if meta['checks']['R']['sha256']!=src_id(original):raise ValueError('incompatible article')
    if mode not in ('E','T','P'):raise ValueError('bad mode')
    t=time.monotonic()
    lines=[s for _,s in sentences(original)]
    translated=[]
    with mp.get_context('spawn').Pool(workers,initializer=load,initargs=(w,mode)) as pool:
        for i,text in enumerate(pool.imap(translate,lines,chunksize=4),1):
            translated.append(text)
            if i%100==0:print(mode,i,round(time.monotonic()-t,1),flush=True)
    full=' '.join(translated)
    (folder/('repeat-'+mode+'.txt')).write_text(full)
    # Do not access reference outputs or any intermediate bank until done.
    reader=read(full)
    ref=meta['checks']['P1' if mode=='P' else mode]
    report=dict(mode=mode,workers=workers,seconds=round(time.monotonic()-t,3),
              matches=ref['sha256']==src_id(full),phrases=len(lines),
              live=isinstance(reader,Found) and reader.message==meta['message'] and not reader.tentative,
              **readings(full,meta['message']))
    if mode=='P':
        baseline=dict(map(json.loads,(folder/'P1.jsonl').read_text().splitlines()))
        report['different']=sum(baseline[src_id(a)]!=b for a,b in zip(lines,translated,strict=True))
    print(report,flush=True)
    (Path(__file__).parent/('repeat-'+mode+'.json')).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
