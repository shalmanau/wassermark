"""New bilingual stories, blind to the independent editor."""
from pathlib import Path
import json
import numpy as np
from wassermark.event_text import EventText,render,extract
from wassermark.event_code import EventKey,Q
from research.rewriter4.tasks import pack

HERE=Path(__file__).parent
INSTR={
    'rewrite':("Paraphrase this passage in fluent English, using different wording and sentence "
               "structures. Preserve all facts. Output only your new passage.",512),
    'to_ru':("Translate the entire passage into natural Russian. Keep every detail accurate. "
             "Output only the Russian translation.",768),
    'to_en':("Translate the entire passage into natural English. Keep every detail accurate. "
             "Output only the English translation.",512),
    'redact':("Edit this English passage to remove all city names and all references to locations. "
              "Keep everything else, including all customers and products. Output only the edited passage.",512)
}


def cases():
    cases=[]
    for i in range(132):
        seed=633001+i
        rng=np.random.default_rng([633171,i])
        marked=i<108
        width=i//12 if marked else (i-108)%9
        n=max(2,width)
        reader=EventText(EventKey.demo(seed))
        data=rng.bytes(width) if width and marked else None
        if marked:
            events=reader.encode(data)
        else:
            events=tuple(zip(*(rng.choice(Q,n,replace=False).tolist() for _ in range(3)),strict=True))
        texts={lang:render(events,lang) for lang in ('en','ru')}
        assert all(extract(t)==events for t in texts.values())
        cases.append(dict(i=i,seed=seed,marked=marked,n=n,data=data,events=events,**texts))
    return cases


def rows():
    return [dict(id=4*c['i']+j,input=c['ru' if tag=='to_en' else 'en'],instruction=p,limit=limit)
            for c in cases() for j,(tag,(p,limit)) in enumerate(INSTR.items())]


if __name__=="__main__":
    import sys
    from .gpu import prepare,tokenizer_from
    tasks=rows()
    batches=prepare(tasks,tokenizer_from(Path(sys.argv[1])))
    digest=pack(tasks,folder=HERE,filename='gpu',out='s23-editor')
    target=HERE/"gpu.json"
    target.write_text(target.read_text().replace('research/rewriter4/','research/independent_editor/'))
    print(len(tasks),len(batches),max(b[-1][1] for b in batches),digest)
