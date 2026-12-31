"""Bundle only public cover articles and pre-existing S140 trials."""
import json
from pathlib import Path
import sys
from dataclasses import asdict
from scripts.pack_kernel import build
from research.meaning_studio.frozen import docs
from wassermark.meaning_provider import proposals
from research.meaning_multiview.prepare import src_id


def package(w,dest,user):
    rows=[]
    web=json.loads((Path(__file__).parent.parent/'meaning_teacher/web.json').read_text())
    for d in docs(w):
        name=d['id']
        msg='h' if d['paragraphs']==4 else 'да'
        raw=w/('teacher' if msg=='h' else 'teacher-long')/(name+'.json')
        b=proposals(d['text'],raw.read_bytes())
        base=(w/'web140'/(name+'-'+msg+'.txt')).read_text()
        expected=next(q for r in web if r['id']==name for q in r['trials'] if q['message']==msg)
        assert src_id(base)==expected['sha256']
        rows.append(dict(id=name,text=d['text'],edits=[asdict(e) for e in b.edits],base=base,msg=msg))
    assert len(rows)==18
    p=dest.parent/'m148.json'
    p.write_text(json.dumps(rows,ensure_ascii=False))
    modules=['editor','text','protocol','short','short_repair','short_compat','sparse',
             'style','select','frame']
    build(dest,user,'wassermark-beam-transfer','research/meaning_beams/run.py',
        ['research/meaning_multiview/batched.py','research/meaning_multiview/kaggle_t5.py']+
        [f'src/wassermark/meaning_{m}.py' for m in modules]+[
          f'src/wassermark/{m}.py' for m in ('word_payload','wordcode','live_mark','fractional','edges')]+[
          f'research/meaning_multiview/{m}.py' for m in ('joint','protected','prepare','replay','translate')]+[
        'src/wassermark/meaning_anchors.json','research/meaning_automatic_pivot/project.py',
        'research/meaning_multiview/index.json','research/meaning_gate/run.py',
        'research/meaning_gate/models.json','research/meaning_large/pilot.py','research/meaning_large/model.json',
        'research/meaning_capacity/models.json'],[],
        data={'input.json':p},deps=['ctranslate2==4.9.5','sentencepiece>=0.2','transformers==4.57.6'])


if __name__=='__main__':package(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
