"""Fixed bilingual grammar exercise pilot. All GPU jobs use unmodified sampling."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from wassermark import grammar_verb as gv
from . import structure

HERE=Path(__file__).parent
ARMS=("plain","example","concepts")
MODELS=("ar","fast")
SYSTEM = (
    "Write one natural English paragraph for a pupil aged twelve. Begin with exactly one "
    "complete example sentence. Then answer the grammar question in two or three short, "
    "complete sentences that point to words in your example. Keep the whole paragraph "
    "under 70 words. No headings, lists, labels, or comments about the instructions."
)
TASKS = (
    ("How do I tell which adjective describes which noun? Show me two different adjective-noun pairs.",
     "Два прилагательных верно соотнесены с разными существительными."),
    ("How can I identify who performs an action and what they act on? Name both in one example.",
     "Указаны исполнитель и прямой объект, их функции разграничены."),
    ("How can the same sentence tell me both when and where something happened? Point out both phrases.",
     "Верно названы выражения времени и места либо направления."),
    ("What is the difference between an action verb and an adjective? Identify one of each and explain its job.",
     "Форма глагола и одно прилагательное указаны верно, названы роли действия и признака."),
    ("What is a noun phrase? Show how a noun and the adjective in front of it form part of one.",
     "Названа именная группа с признаком, понятно, почему слова образуют группу."),
    ("What is a direct object? Point it out and show what question I can ask about the verb to find it.",
     "Указано прямое дополнение и есть подходящий вопрос к действию."),
    ("How can a preposition introduce information about time? Identify the preposition and the phrase.",
     "Называет after и весь временной оборот либо однозначно поясняет его границы."),
    ("How can I tell a sentence's subject apart from the adjective that describes the person?",
     "Определены подлежащее и описывающее человека прилагательное, даже если названа вся группа."),
    ("What part of a sentence describes the thing affected by the action? Point out the adjective and the thing.",
     "Названы признак предмета и сам предмет, связаны друг с другом."),
    ("How can I find the main verb and tell whether the action has already happened?",
     "Назван смысловой глагол, его прошедшее время верно объяснено."),
    ("What is the difference between the object of an action and the place where it happens? Give me one of each.",
     "Прямой объект отличён от места или направления, оба названы верно."),
    ("How do I identify two different prepositions and tell what information each phrase gives me?",
     "Названы два уместных предлога и роль каждого оборота, время и место либо направление."),
)
CONTEXT="Begin with this example sentence exactly as written. "
NEUTRAL="Make up a suitable example on your own."
ROLES=("Time cue after", "Description of person", "Person", "Description of thing",
       "Thing", "Place", "Past-tense action")
BRIEF="Build your example sentence using all seven given words in the indicated roles."


def data(i):
    return np.random.default_rng([931007,i]).bytes(i%3) if i%3 else None


def reader(i):
    return gv.Exercise(gv.Key.demo(931001+i),mode="transfer")


def candidates(i,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm=="plain":
        rng=np.random.default_rng([931023,i])
        return tuple(zip(*(rng.permutation(n)[:3].tolist() for n in gv.CAPACITY),strict=True))
    return reader(i).proposals(data(i),rng=np.random.default_rng([931019,i]))


def row(i,arm):
    return structure.best(candidates(i,arm))


def concepts(i,arm):
    selected=row(i,arm)
    if not selected:
        return ()
    terms=gv.ge.concepts(selected[:6])
    return tuple(word["en"] for word in terms)+(gv.ACTIONS[selected[-1]][0],)


def sentence(i,arm):
    selected=row(i,arm)
    return structure.render(selected,"en",i//3%3) if selected else None


def instruction(i,arm):
    words=concepts(i,arm)
    if not words:
        return NEUTRAL
    if arm=="concepts":
        return BRIEF+"\n"+"\n".join(f"{r}: {w}" for r,w in zip(ROLES,words,strict=True))
    return CONTEXT+sentence(i,arm)


def task(i,arm):
    prompt=TASKS[i][0]+"\n\n"+instruction(i,arm)
    return dict(prompt=prompt,system=SYSTEM,source=i,arm=arm,channel="plain",
                prefix="",bits=0,payload=None,key=0,seed=931100+i)


def jobs():
    return [task(i,arm) for i in range(len(TASKS)) for arm in
            np.random.default_rng([931031,i]).permutation(ARMS).tolist()]


def check():
    assert len(TASKS)==12
    for part in (SYSTEM,CONTEXT,NEUTRAL,BRIEF,*ROLES,*[q for q,_ in TASKS]):
        if any(gv.extract(part)):
            raise ValueError("Content cue in instruction: "+part)
    overlap=0
    known={tuple(t) for name in ("verb","structure")
           for r in json.loads((HERE/(name+"_examples.json")).read_bytes())
           for t in r["candidates"]}
    for i in range(len(TASKS)):
        assert row(i,"example")==row(i,"concepts")
        for arm in ARMS:
            options=candidates(i,arm)
            assert all(len(set(col))==3 for col in zip(*options,strict=True))
            if arm!="concepts":
                overlap+=sum(z in known for z in options)
            expected=row(i,arm)
            target=gv.extract(task(i,arm)["prompt"])
            if expected is not None:
                assert target==tuple(frozenset({v}) for v in expected)
                if arm=="example":
                    out=reader(i).detect(sentence(i,arm))
                    assert out.detected and out.data==data(i)
            else:
                assert not any(target)
    return overlap


def pack():
    print("S30b-d proposal overlap",check())
    rows=jobs()
    raw="".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows).encode()
    file=HERE/"gpu_input.jsonl"
    if file.exists() and file.read_bytes()!=raw:
        raise ValueError("Input corpus changed")
    file.write_bytes(raw)
    print("No candidate",[(i,a) for i in range(len(TASKS)) for a in ARMS if row(i,a) is None])
    print("Frozen",len(rows),sha256(raw).hexdigest())


if __name__=="__main__":
    pack()
