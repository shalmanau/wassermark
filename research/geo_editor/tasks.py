"""S29-E: matched English, Russian and German editing tasks. No label sent to the model."""
from pathlib import Path
import numpy as np
from wassermark import cities as c
from research.rewriter4.tasks import pack

HERE=Path(__file__).parent
INSTR={
    'rewrite':("Paraphrase this explanation in fluent English for a different textbook. "
               "Change the wording and sentence structure, preserving the meaning and all examples. "
               "Return only the new explanation.",224),
    'to_ru':("Translate this explanation into natural Russian for a school textbook. "
             "Keep the meaning and all examples. Return only the translation.",256),
    'to_de':("Translate this explanation into natural German for a school textbook. "
             "Keep the meaning and all examples. Return only the translation.",224),
    'from_ru':("Translate this Russian explanation into natural English for a school textbook. "
               "Keep the meaning and all examples. Return only the translation.",224),
    'from_de':("Translate this German explanation into natural English for a school textbook. "
               "Keep the meaning and all examples. Return only the translation.",224),
    'summary':("Summarize the main principle in English in at most 35 words. "
               "Return only the summary.",100),
}


def cases():
    cases=[]
    for i in range(48):
        key=634101+i
        mode=i//16
        width=8*mode
        marked=i%16<12
        rng=np.random.default_rng([634151,i])
        reader=c.CityReader(c.CityKey.demo(key))
        num=int(rng.integers(1<<width)) if marked and width else None
        for wide in (False,True) if marked and mode<2 else (False,):
            bits=16 if wide else width
            value=(num or 0) if wide else num
            if marked:
                ids=reader.encode(bits,value)
            else:
                start=c.OFFSETS[mode]
                n,s,*_=c.TABLES[mode]
                ids=tuple(start+x for x in rng.choice(n,2,replace=False).tolist())+tuple(
                    start+n+x for x in rng.choice(s,2,replace=False).tolist())
            texts={lang:c.render(ids,lang) for lang in c.LANGS}
            assert all(c.extract(t)==frozenset(ids) for t in texts.values())
            cases.append(dict(i=i,key=key,width=width,bits=bits,marked=marked,wide=wide,
                              num=value,ids=ids,**texts))
    return cases


def rows():
    return [dict(id=k*len(INSTR)+j,input=case[tag[5:] if tag.startswith("from_") else "en"],
                 instruction=p,limit=limit)
            for k,case in enumerate(cases()) for j,(tag,(p,limit)) in enumerate(INSTR.items())]


if __name__=="__main__":
    import sys
    from research.rewriter4.gpu import prepare,tokenizer_from
    tasks=rows()
    batches=prepare(tasks,tokenizer_from(Path(sys.argv[1])))
    digest=pack(tasks,folder=HERE,filename='gpu',out='geo-edit')
    print(len(tasks),len(batches),max(b[-1][1] for b in batches),digest)
