"""One anonymous translation task per public sentence, no vector or record is given."""
from pathlib import Path
import json
import time
import multiprocessing
import os
import subprocess
from collections import Counter
from hashlib import sha256

from research.meaning_multiview.translate import render

HERE=Path(__file__).parent
ROOT=HERE.parents[1]
ASSETS=Path('/kaggle/temp/inference')
SPECS=json.loads((HERE/'translator.json').read_text())
NET=None


def load():
    global NET
    from types import SimpleNamespace
    import ctranslate2
    from sentencepiece import SentencePieceProcessor as S
    net=ctranslate2.Translator(str(ASSETS/'ru-en-ct2'),compute_type='int8',
                                  device='cpu',intra_threads=1)
    NET=SimpleNamespace(model=net,src=S(model_file=str(ASSETS/'ru-en'/'source.spm')),
                  tgt=S(model_file=str(ASSETS/'ru-en'/'target.spm')))


def process(row):
    doc,width,digest,text=row
    if sha256(text.encode()).hexdigest()!=digest:raise ValueError('incompatible input')
    NET.beams=width
    try:
        result=render(NET,text)
    except (ValueError,RuntimeError) as e:
        print(doc,width,digest,type(e).__name__,flush=True)
        result=None
    return doc,width,digest,result


def main():
    t=time.monotonic()
    from research.meaning_gate.run import fetch
    fetch(SPECS,ASSETS/'ru-en')
    subprocess.run(['ct2-transformers-converter','--model',str(ASSETS/'ru-en'),'--output_dir',
                    str(ASSETS/'ru-en-ct2'),'--quantization','int8'],check=True)
    data=[(d,width,sha256(s.encode()).hexdigest(),s)
          for d,both,s in map(json.loads,(ROOT/'tasks.jsonl').read_text().splitlines())
          for width in ((1,3) if both else (1,))]
    print('ready',len(data),round(time.monotonic()-t,1),flush=True)
    workers=min(4,len(os.sched_getaffinity(0)))
    counts=Counter()
    with multiprocessing.get_context('spawn').Pool(workers,initializer=load) as pool, Path('views.jsonl').open('w') as f:
        for i,row in enumerate(pool.imap(process,data,chunksize=8),1):
            counts[row[0]+'-'+str(row[1])]+=1
            print(json.dumps(row,ensure_ascii=False),file=f)
            if i%200==0 or i==len(data):
                f.flush()
                print('jobs',i,row[0],row[1],round(time.monotonic()-t,1),flush=True)
    Path('timing.json').write_text(json.dumps(dict(seconds=time.monotonic()-t,workers=workers,counts=counts),indent=2))


if __name__=='__main__':main()
