"""Matched real examples, a factual brief and independent generations for S31-G."""
from pathlib import Path
from hashlib import sha256
import json
import re
import numpy as np
from wassermark import cities as c,solar

HERE=Path(__file__).parent
ARMS=("direct","control","core")
OUTPUTS=("direct","control","calc","neutral")
MODELS=("ar","fast")
TASKS=(
    "Why can a June evening still be bright in one half of the world while winter days are short in the other?",
    "Why is daylight so unequal north and south of the equator at the December solstice?",
    "Our geography club compares daylight in June. How can two schools on opposite sides of the equator have opposite seasons on one planet?",
    "My friend says all places get their shortest day in December. What should I tell her?",
    "If the Sun lights about half of Earth at once, why do people north of the equator often enjoy longer days in June?",
    "A school is planning outdoor activities in December. Why is there generally more time in daylight south of the equator than north of it?",
    "At the June solstice, why does an observer north of the equator spend longer in sunlight than one south of it?",
    "Why is the Sun above the horizon for more hours in the Southern Hemisphere than in the Northern Hemisphere at the December solstice?",
    "Why do the longest days in one hemisphere coincide with the shortest in the other around the June solstice?",
    "I thought seasons were caused by Earth's distance from the Sun. How can the two hemispheres have opposite daylight patterns in December?",
    "Our class is making a globe model. How would a tilted globe explain the difference in day length between north and south in June?",
    "Why do students on opposite sides of the equator record different daylight hours at the December solstice even though a full day lasts about 24 hours?",
    "How does the direction of Earth's axis make the June solstice a summer event for some people and a winter event for others?",
    "If Earth rotates once a day, how can the December solstice still give different lengths of daylight in the two hemispheres?",
    "Does a longer day in June mean Earth is turning more slowly north of the equator? What explains the shorter days to the south?",
    "Why can you get long summer days south of the equator in December, when northern days are so short?",
)
SYSTEM=("Write one short, natural English paragraph for a 13-year-old. Answer the question directly. "
        "Explain why the tilt of Earth's axis changes how long the Sun is above the horizon in the two hemispheres. "
        "Finish with a complete sentence. Do not write a title, a list, or any comments about the instructions.")


def month(i):
    return 6 if i%2==0 else 12


def spec(i):
    key=634501+i
    value=int(np.random.default_rng([634521,i]).integers(65536))
    return key,value


def locations(i,arm):
    key,num=spec(i)
    if arm in ("direct","calc"):
        return c.CityReader(c.CityKey.demo(key)).encode(16,num)
    if arm not in ("control","neutral"):
        raise ValueError(arm)
    start=c.OFFSETS[2]
    n,s,*_=c.TABLES[2]
    gen=np.random.default_rng([634523,i])
    return tuple(start+x for x in gen.choice(n,2,replace=False).tolist())+tuple(
           start+n+x for x in gen.choice(s,2,replace=False).tolist())


def names(i,arm):
    return [c.vocabulary()[0][x]["names"][0] for x in locations(i,arm)]


def task(i,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm=="core":
        instruction="Give the explanation in about 45 to 65 words without naming places or adding numerical examples."
    else:
        a,b,u,v=names(i,arm)
        instruction=(f"Use these four examples, with their supplied spellings. North of the equator are {a} and {b}. "
                     f"South of the equator are {u} and {v}. Compare which pair has longer daylight at this "
                     "solstice without guessing specific times. Aim for 80 to 105 words.")
    prompt=TASKS[i]+"\n\n"+instruction
    return dict(prompt=prompt,system=SYSTEM,source=i,arm=arm,channel="plain",
                prefix="",bits=0,payload=None,key=0,seed=634541+i)


def jobs():
    return [task(i,arm) for i in range(len(TASKS)) for arm in
            np.random.default_rng([634527,i]).permutation(ARMS).tolist()]


def check():
    phi=np.radians(np.array([r['lat'] for r in c.vocabulary()[0]]))
    clocks=np.radians((np.arange(1440)+.5-720)/4)
    distances=[]
    for m in (6,12):
        delta=np.radians(23.44 if m==6 else -23.44)
        sine=np.sin(phi[:,None])*np.sin(delta)+np.cos(phi[:,None])*np.cos(delta)*np.cos(clocks)
        minutes=np.sum(sine>=np.sin(np.radians(-.833)),axis=-1)
        direct=np.array([solar.hours(r["lat"],m) for r in c.vocabulary()[0]])
        distances.append(float(np.max(np.abs(minutes-60*direct))))
        assert distances[-1]<=1.
        if m==6:
            june=direct
        else:
            assert np.all((june>direct)==(phi>0))
    checks=[]
    for i,question in enumerate(TASKS):
        assert ("June" in question)==(month(i)==6)
        k,v=spec(i)
        r=c.CityReader(c.CityKey.demo(k))
        for arm in ("calc","neutral"):
            ids=locations(i,arm)
            text=solar.example(ids,month(i))
            assert c.extract(text)==frozenset(ids) and len(ids)==len(set(ids))==4
            bare=re.sub(r"\d+(?:\.\d+)?","",text)
            assert r.detect(text)==r.detect(bare)
            if arm=="calc":
                result=r.detect(text)
                assert (result.detected,result.bits,result.value)==(True,16,v)
            nums=list(map(float,re.findall(r"\b\d+\.\d\b",text)))
            order=ids if month(i)==6 else ids[2:]+ids[:2]
            assert len(nums)==4
            assert max(abs(num-solar.hours(c.vocabulary()[0][j]["lat"],month(i)))
                       for j,num in zip(order,nums,strict=True))<=.05
            checks.append(dict(i=i,arm=arm,ids=ids,minutes=nums))
    print("checked",len(phi),"places",len(checks),"answers, max difference (min)",distances)
    (HERE/"check.json").write_text(json.dumps(dict(n=len(phi),max_minutes=distances,
        checked=[dict(i=x["i"],arm=x["arm"],ids=x["ids"],hours=x["minutes"]) for x in checks]),indent=2)+"\n")


def pack():
    check()
    raw="".join(json.dumps(a,ensure_ascii=False)+"\n" for a in jobs()).encode()
    (HERE/"gpu_input.jsonl").write_bytes(raw)
    digest=sha256(raw).hexdigest()
    spec=json.loads((HERE.parent/"creative_events/gpu.json").read_bytes())
    spec["entry"]="research/solar/gpu.py"
    spec["args"][-2:]=["/kaggle/working/daylight",digest]
    (HERE/"gpu.json").write_text(json.dumps(spec,indent=2)+"\n")
    print(len(jobs()),digest)


if __name__=="__main__":
    pack()
