"""Fresh S23c+ cases and paired S23-E translations. Only text reaches the model."""
import sys
import numpy as np
from pathlib import Path
from research.independent_editor.tasks import cases as previous
from research.rewriter4.tasks import pack
from wassermark.event_text import EventText
from wassermark.event_code import EventKey,EXTENDED
from wassermark import event_extra as lex

HERE=Path(__file__).parent
TARGETS=('ru','en')
INSTR="Translate the following segment into {}, without additional explanation."


def fresh():
    result=[]
    for i in range(132):
        seed=633301+i
        rng=np.random.default_rng([633449,i])
        marked=i<108
        width=i//12 if marked else (i-108)%9
        n=max(2,width)
        reader=EventText(EventKey.demo(seed,q=EXTENDED),version='plus')
        data=rng.bytes(width) if width and marked else None
        if marked:
            events=reader.encode(data)
        else:
            events=tuple(zip(*(rng.choice(EXTENDED,n,replace=False).tolist() for _ in range(3)),strict=True))
        texts={lang:lex.render(events,lang) for lang in TARGETS}
        assert all(lex.extract(t)==events for t in texts.values())
        result.append(dict(i=i,seed=seed,marked=marked,n=n,data=data,events=events,**texts))
    return result


def rows():
    return [dict(id=2*i+j,input=c['en' if lang=='ru' else 'ru'],
                 instruction=INSTR.format('Russian' if lang=='ru' else 'English'),
                 limit=768 if lang=='ru' else 512)
            for i,c in enumerate(previous()+fresh()) for j,lang in enumerate(TARGETS)]


if __name__=="__main__":
    from .gpu import prepare,tokenizer_from
    tasks=rows()
    batches=prepare(tasks,tokenizer_from(Path(sys.argv[1])))
    digest=pack(tasks,folder=HERE,filename='gpu',out='s23-translate')
    target=HERE/"gpu.json"
    target.write_text(target.read_text().replace('research/rewriter4/','research/translate_events/'))
    print(len(tasks),len(batches),max(b[-1][1] for b in batches),digest)
