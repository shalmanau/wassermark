"""Bundle one identified public case with its sender-side English projections."""
from dataclasses import asdict
from pathlib import Path
import json
import sys
from scripts.pack_kernel import build
from .prepare import all_edits,documents,phrases,src_id
from .joint import cached


def package(w,dest,user,variant="gpu"):
    cpu=variant=="cpu"
    batch=variant in ("batch","diagnostic","precision")
    if variant not in ("cpu","batch","gpu","diagnostic","precision"):raise ValueError("variant")
    doc=list(documents(w))[2]
    opts=all_edits(w)[doc['id']]
    print(doc['id'],doc['words'],len(opts))
    # The cache contains only transforms of this indexed public article.
    views={name:cached(w,name,doc) for name in ['1','3']}
    data={'doc':doc,'inputs':[asdict(e) for e in opts],'translations':{}}
    for _,_,s,options in phrases(doc,opts):
        for phrase,_ in options:
            data['translations'][src_id(phrase)]=[view(phrase) for view in views.values()]
    p=dest.parent/'m126.json'
    p.write_text(json.dumps(data,ensure_ascii=False))
    modules=['editor','text','protocol','short','short_repair','short_compat','sparse',
             'style','select','frame']
    extra_data={'control.txt':w/'t5cpu/R.txt','reference.jsonl':w/'t5cpu/P1.jsonl'} if batch else {}
    names={'batch':'wassermark-batched-views','diagnostic':'wassermark-batch-replay',
           'precision':'wassermark-batch-precision'}
    build(dest,user,names[variant] if batch else 'wassermark-three-views-int8' if cpu else 'wassermark-three-views',
        'research/meaning_multiview/precision.py' if variant=='precision' else
        'research/meaning_multiview/batched.py' if batch else
        'research/meaning_multiview/cpu_t5.py' if cpu else 'research/meaning_multiview/kaggle_t5.py',
        (['research/meaning_multiview/batched.py'] if variant=='precision' else [])+
        (['research/meaning_multiview/kaggle_t5.py'] if cpu or batch else [])+
        (['research/meaning_multiview/cpu_multi.json'] if batch else [])+
        [f'src/wassermark/meaning_{m}.py' for m in modules]+[
          f'src/wassermark/{m}.py' for m in ('word_payload','wordcode','live_mark','fractional','edges')]+[
          f'research/meaning_multiview/{m}.py' for m in ('joint','protected','prepare','replay','translate')]+[
        'src/wassermark/meaning_anchors.json','research/meaning_automatic_pivot/project.py',
        'research/meaning_multiview/index.json','research/meaning_gate/run.py',
        'research/meaning_gate/models.json','research/meaning_large/pilot.py','research/meaning_large/model.json',
        'research/meaning_capacity/models.json'],[],
        data={'input.json':p,**extra_data},cpu=cpu,deps=['ctranslate2==4.9.5','sentencepiece>=0.2','transformers==4.57.6'])


if __name__=='__main__':package(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
