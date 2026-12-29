"""Fresh S31-F2 word-only geography cases for independent HY-MT translation."""
from pathlib import Path
import sys
import numpy as np
from wassermark import cities as c
from research.rewriter4.tasks import pack
from research.translate_events.tasks import INSTR

HERE=Path(__file__).parent


def render(ids,lang):
    x,y,a,b=(c.vocabulary()[0][j]["names"][c.LANGS.index(lang)] for j in ids)
    if lang=="en":
        return (f"Find four places on a globe. {x} and {y} lie north of the equator, "
                f"while {a} and {b} lie south of it. In June, Earth's North Pole tilts toward the Sun. "
                "In the Northern Hemisphere the Sun lights more than half of each circle of latitude. "
                "In the Southern Hemisphere it lights less than half. As Earth turns, the first two places "
                "therefore spend more time in daylight than the other two. In December the situation is reversed.")
    if lang=="ru":
        return (f"Найдём на глобусе четыре населённых пункта. {x} и {y} находятся к северу "
                f"от экватора, а {a} и {b} — к югу. В июне Северный полюс Земли наклонён к Солнцу. "
                "В Северном полушарии Солнце освещает больше половины каждой параллели, а в Южном "
                "меньше половины. Поэтому за один оборот Земли первые два пункта проводят на свету "
                "больше времени, чем два других. В декабре всё наоборот.")
    raise ValueError("Expected en or ru")


def cases():
    cases=[]
    for i in range(48):
        key=631601+i
        mode=i//16
        width=8*mode
        marked=i%16<12
        rng=np.random.default_rng([631701,i])
        reader=c.CityReader(c.CityKey.demo(key))
        num=int(rng.integers(1<<width)) if marked and width else None
        if marked:
            ids=reader.encode(width,num)
        else:
            start=c.OFFSETS[mode]
            n,s,*_=c.TABLES[mode]
            ids=tuple(start+x for x in rng.choice(n,2,replace=False).tolist())+tuple(
                start+n+x for x in rng.choice(s,2,replace=False).tolist())
        texts={lang:render(ids,lang) for lang in ("en","ru")}
        cases.append(dict(i=i,key=key,width=width,bits=width,marked=marked,wide=False,
                          num=num,ids=ids,**texts))
    return cases


def rows():
    return [dict(id=2*i+j,input=r[l],instruction=INSTR.format(target),limit=256)
            for i,r in enumerate(cases())
            for j,(l,target) in enumerate((("en","Russian"),("ru","English")))]


if __name__=="__main__":
    from research.translate_events.gpu import prepare,tokenizer_from
    tasks=rows()
    batches=prepare(tasks,tokenizer_from(Path(sys.argv[1])))
    digest=pack(tasks,folder=HERE,filename='gpu',out='geo-fuzzy')
    target=HERE/"gpu.json"
    target.write_text(target.read_text().replace('research/rewriter4/','research/translate_events/'))
    print("n",len(tasks),"batches",len(batches),"max input",max(b[-1][1] for b in batches),digest)
