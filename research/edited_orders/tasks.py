"""Fresh S26b edits with a new complete order and four independently requested edits."""
from pathlib import Path
import numpy as np
from wassermark.event_text import EventText,article
from wassermark.event_code import EventKey,EXTENDED
from wassermark import event_extra as lex
from research.rewriter4.tasks import pack

HERE=Path(__file__).parent
ARMS=("append","rewrite","privacy","ru","en")


def cases():
    for i in range(90):
        seed=635101+i
        rng=np.random.default_rng([635103,i])
        marked=i<72
        width=i//8 if marked else (i-72)%9
        n=max(2,width)
        reader=EventText(EventKey.demo(seed,q=EXTENDED),version="insert")
        data=rng.bytes(width) if width and marked else None
        if marked:
            events=reader.encode(data)
        else:
            events=tuple(zip(*(rng.choice(EXTENDED,n,replace=False).tolist() for _ in range(3)),strict=True))
        new=tuple(int(rng.choice(sorted(set(range(EXTENDED))-set(col)))) for col in zip(*events,strict=True))
        texts={lang:lex.render(events,lang) for lang in ("en","ru")}
        for lang,t in texts.items():
            assert lex.extract(t)==events
            for doc in (t,lex.render(events+(new,),lang)):
                h=reader.detect(doc,alpha=.001)
                assert h.detected==marked and h.data==data
        yield dict(i=i,seed=seed,marked=marked,n=n,width=width,data=data,events=events,new=new,**texts)


def prompt(c,arm):
    name,city,item=lex.terms((c['new'],),"en")[0]
    return {
        "append":(f"Add one more order to this example: {name} from {city} orders {article(item)}. "
                  "Rewrite the example in fluent English for a new employee. Keep the original orders, "
                  "the new order and the practical lesson. Use a single paragraph and return only the final text."),
        "rewrite":("Paraphrase this in natural English for a new employee. Vary the wording and sentence "
                   "structure but keep all the details and the practical lesson. Return just one paragraph."),
        "privacy":("Remove all cities and other information about where people are from, for privacy. "
                   "Keep the names, what each customer orders and the practical lesson. "
                   "Return only the edited example in natural English as one paragraph."),
        "ru":("Translate this into natural Russian for a new employee. Keep all the details and the "
              "practical lesson. Return only the translation."),
        "en":("Translate this into natural English for a new employee. Keep all the details and the "
              "practical lesson. Return only the translation."),
    }[arm]


def jobs():
    return [dict(id=5*c['i']+j,input=c['ru' if arm=='en' else 'en'],instruction=prompt(c,arm),
                 limit=640 if arm=='ru' else 384) for c in cases() for j,arm in enumerate(ARMS)]


if __name__=="__main__":
    pack(jobs(),HERE,out="orders")
