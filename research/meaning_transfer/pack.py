from scripts.pack_kernel import build
from pathlib import Path
import sys
import json

if __name__=='__main__':
    dest,spans,account=sys.argv[1:4]
    folder='research/meaning_transfer/'
    filtered=Path(dest).parent/'m94-aligned.json'
    filtered.write_text(json.dumps([r for r in json.loads(Path(spans).read_bytes())
                                    if r[4]>0 and r[5]>=.54 and min(len(r[0]),len(r[1]))>=3],
                                  separators=(',',':'),ensure_ascii=False))
    files=['research/meaning_ranking/'+v for v in ['train.py','net.py','noise.py','model.json']]
    files.extend([folder+v for v in ['model.py','aligned.py']])
    build(Path(dest),account,'wassermark-context-transfer',folder+'train.py',
          files,[],deps=['transformers==4.57.6'],data={'aligned.json':filtered})
