"""Private CPU replication, on the last seven public documents only."""
from pathlib import Path
from hashlib import sha256
import math
import sys
import json

from scripts.pack_kernel import build
from .prepare import documents,all_edits,phrases,src_id

HERE=Path(__file__).parent


def pack(w,dest,user):
    rows=list(documents(w))
    bank=all_edits(w)
    source=dest.parent/'m121-mt.jsonl'
    tasks=[]
    with source.open('w') as stream:
        for doc in rows[5:]:
            p=list(phrases(doc,bank[doc['id']]))
            supported=sum(math.log2(len(o)) for i,a,s,o in p)
            seen=set()
            for i,a,s,opts in p:
                for alt,changes in opts:
                    key=src_id(alt)
                    if key in seen:continue
                    seen.add(key)
                    tasks.append((doc['id'],int(supported>=52),alt))
                    print(json.dumps(tasks[-1],ensure_ascii=False),file=stream)
    print(len(tasks),source.stat().st_size)
    build(dest,user,'wassermark-view-translation','research/meaning_multiview/kaggle_mt.py',[
        'research/meaning_multiview/translator.json','research/meaning_gate/run.py',
        'research/meaning_gate/models.json','research/meaning_large/pilot.py','research/meaning_large/model.json',
        'research/meaning_multiview/translate.py'],[],
        data={'tasks.jsonl':source},deps=['ctranslate2==4.9.5','sentencepiece>=0.2',
        'sacremoses==0.1.1','transformers==4.57.6'],cpu=True)


if __name__=='__main__':pack(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
