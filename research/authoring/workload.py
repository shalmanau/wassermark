"""S25 authoring methods with the same S17-G scenario in each marked arm."""
from hashlib import sha256
import json
from pathlib import Path
import re
import numpy as np
from wassermark.entities import terms
from research.paired_entities.workload import parameters,TASKS

HERE=Path(__file__).parent
ARMS=("plain","direct","alias","prefix")
NEUTRAL=(("Morgan","Austin","book"),("Casey","Bristol","lamp"))
SYSTEM=("Write the final text of a school textbook. Give a clear answer in ONE short English "
        "paragraph of three or four complete sentences in total. Teach with a concrete example "
        "of two fictional online orders. Show which person in which city ordered which item. "
        "Explain the reason simply and accurately. No headings, lists, programs, instructions, "
        "quotes or references to a conversation. The reader sees only the question and your paragraph.")


def phrase(x):
    return ("an " if x[0] in "aeiou" else "a ")+x


def opening(facts):
    (a,c,x),(b,d,y)=facts
    return f"Suppose {a} in {c} orders {phrase(x)}, while {b} in {d} orders {phrase(y)}."


def task(i,arm):
    _,_,encoded,plain=parameters(i)
    text=TASKS[i][0]
    facts=NEUTRAL if arm=="alias" else terms(plain if arm=="plain" else encoded)
    initial=""
    if arm=="prefix":
        initial=opening(facts)
    else:
        text+="\nInvent the scene using exactly these characters, locations and products. "
        text+=". ".join(", ".join(row) for row in facts)+"."
    return dict(prompt=text,system=SYSTEM,source=i,arm=arm,channel="plain",
                prefix=initial,bits=0,payload=None,key=0,seed=632921+i)


def plural(s):
    if s.endswith("y") and s[-2] not in "aeiou":
        return s[:-1]+"ies"
    if s.endswith(("ch","s","sh","x")):
        return s+"es"
    return s+"s"


def substitute(text,events):
    conv={a.casefold():b for line,new in zip(NEUTRAL,terms(events),strict=True)
          for a,b in zip(line,new,strict=True)}
    def change(m):
        art,name,suffix=m.groups()
        v=conv[name.lower()]
        if suffix:
            v=plural(v)
        if art:
            v=phrase(v)
        if (art or name)[0].isupper() and v[0].islower():
            v=v[:1].upper()+v[1:]
        return v
    return re.sub(r"\b(?:(a|an) +)?(book|lamp)(s?)\b",change,
                  re.sub(r"\b(morgan|austin|casey|bristol)\b",
                         lambda m:conv[m[1].lower()],text,flags=re.I),flags=re.I)


def final(i,arm,text):
    if arm=="alias":
        return substitute(text,parameters(i)[2])
    if arm=="prefix":
        return task(i,arm)["prefix"]+" "+text
    return text


def pack():
    data=[task(i,arm) for i in range(len(TASKS)) for arm in
          np.random.default_rng([632923,i]).permutation(ARMS).tolist()]
    raw="".join(json.dumps(a,ensure_ascii=False)+"\n" for a in data).encode()
    digest=sha256(raw).hexdigest()
    config=json.loads((HERE.parent/"paired_entities/gpu.json").read_bytes())
    config.update(entry="research/authoring/gpu.py",args=["/kaggle/temp/wassermark/questions.jsonl",
                        "/kaggle/temp/models","/kaggle/working/authoring",digest])
    (HERE/"gpu_input.jsonl").write_bytes(raw)
    (HERE/"gpu.json").write_text(json.dumps(config,indent=2)+"\n")
    print(len(data),digest)


if __name__=="__main__":
    pack()
