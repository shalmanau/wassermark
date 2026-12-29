"""Generate a fresh keyed sample of 36 fictional contexts with four matched arms."""
from pathlib import Path
import numpy as np
from wassermark import entities as e
from research.rewriter4.tasks import pack

HERE=Path(__file__).parent
INSTR={
    "rewrite":("Rephrase this paragraph for a different school handbook in natural English. "
               "Keep all the information but vary sentence structure and word choice. "
               "Return only the new paragraph.",224),
    "translate":("Translate the paragraph into natural Russian for school students. "
                 "Return just the translation.",240),
    "redact":("For a classroom exercise, rewrite this paragraph in English without mentioning "
              "any cities or locations. Keep the rest of the information. Output only the edited paragraph.",224),
    "summary":("Summarize the main idea of the paragraph in one short English sentence. "
               "Return only the summary.",80)
}


def article(w):
    return ("an " if w[0] in "aeio" or w=="umbrella" else "a ")+w


def story(topic,events,lang):
    if topic==0:
        return e.story(events,lang)
    (a,c,x),(b,d,y)=e.terms(events,lang,inflected=True)
    if lang=="ru":
        if topic==1:
            return (f"Представим, что {a} из {c} покупает {x}, а {b} из {d} заказывает {y}. "
                    "До отправки стоит сверить каждую посылку с заказом. Даже если все товары "
                    "на месте, можно ошибиться с адресатом.")
        return (f"В рассказе {a} из {c} решает купить {x}, а {b} из {d} выбирает {y}. "
                "Чтобы точно пересказать эту историю, нужно запомнить, кто что выбрал. "
                "Сохранив все детали по отдельности, легко перепутать их связь.")
    if topic==1:
        return (f"Imagine that {a} in {c} buys {article(x)} and {b} in {d} orders {article(y)}. "
                "Before shipping, check each parcel against its order. "
                "Even if all the products are there, they could go to the wrong customers.")
    return (f"In the story, {a} from {c} decides to buy {article(x)}, while {b} from {d} "
            f"picks {article(y)}. To retell the story accurately you need to remember who chose what. "
            "Getting every detail right in isolation can still leave the connections wrong.")


def cases():
    cases=[]
    for seed in range(632301,632337):
        topic=(seed-632301)%3
        k=e.key(seed)
        num=int(np.random.default_rng([632401,seed]).integers(65536))
        g=np.random.default_rng([632402,seed])
        control=tuple(zip(*(g.choice(e.Q,2,replace=False).tolist() for _ in range(3)),strict=True))
        for bits in (0,8,16,None):
            value=None if not bits else num%(1<<bits)
            events=control if bits is None else e.select(k,bits,value)
            cases.append(dict(topic=topic,seed=seed,bits=bits,value=value,events=events,
                              text=story(topic,events,"en")))
    return cases


def rows():
    return [dict(id=i*len(INSTR)+j,input=case["text"],instruction=p,limit=n)
            for i,case in enumerate(cases()) for j,(p,n) in enumerate(INSTR.values())]


if __name__=="__main__":
    for case in cases():
        expected=tuple(map(frozenset,zip(*case['events'],strict=True)))
        for lang in ("ru","en"):
            text=story(case["topic"],case["events"],lang)
            assert e.extract(text)==expected,(text,e.extract(text),expected)
            hit=e.Reader(e.key(case["seed"])).detect(text)
            assert hit.detected==(case["bits"] is not None)
            assert (hit.bits,hit.value)==(case["bits"] or 0,case["value"])
    tasks=rows()
    print(len(tasks),pack(tasks,HERE,"edits","entity-edits"))
