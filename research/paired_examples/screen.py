"""Preregistered scripted check of types, unit changes and missing facts."""
from collections import Counter, defaultdict
from decimal import Decimal
import itertools
from pathlib import Path
import json
import platform
import time
import numpy as np

from .code import DOMAINS, MODES, key, read, select


def fmt(x, factor, divisor):
    return format(Decimal(x*factor)/divisor, "f")


def numbers(d, steps, form):
    if form == "words":
        from num2words import num2words
    blocks = []
    for r in steps:
        x, y, z = DOMAINS[d].values(r)
        if form == "ru":
            if d == 0:
                row = f"{fmt(x,18,5)} км/ч", f"{y} с", f"{fmt(z,1,1000)} км"
            elif d == 1:
                row = f"{x*60} л/ч", f"{60*y} с", f"{fmt(z,1,1000)} м^3"
            else:
                row = f"{fmt(x,1,1000)} кВт", f"{y*60} мин", f"{fmt(z,1,1000)} кВт·ч"
        else:
            row = tuple(f"{num2words(n) if form=='words' else n} {unit}"
                        for n, unit in zip((x,y,z), DOMAINS[d].display, strict=True))
        blocks.append(row)
    return blocks


def render(d, steps, form="clean", position=None):
    if form == "order":
        steps = steps[::-1]
    u = numbers(d,steps,form)
    (a,b,c), (x,y,z) = u
    if form == "ru":
        return (
            f"За {b} поезд преодолел {c}. Его скорость была {a}. Затем он ехал со скоростью {x}, "
            f"так что за следующие {y} проехал {z}. Чтобы узнать весь путь, надо сложить расстояния." if d == 0 else
            f"Сначала за {b} насос перекачал {c} воды при расходе {a}. Затем он работал ещё {y} при "
            f"расходе {x} и за это время перекачал ещё {z}. Теперь можно сложить объёмы." if d == 1 else
            f"При мощности {a} прибор израсходовал {c} энергии за {b}. Во втором режиме за {y} "
            f"он потребил {z} при мощности {x}. Так можно определить вклад каждого режима."
        )
    if position is not None:
        m = list(itertools.chain(*u))
        n, suffix = m[position].split(" ",1)
        if form == "delete":
            m[position] = "an unspecified amount"
        elif form == "replace":
            m[position] = f"{int(n)+1} {suffix}"
        else:
            raise ValueError(form)
        a,b,c,x,y,z = m
    if d == 0:
        return (f"The train travels at {a} for {b}, covering {c}. During the next {y} it moves at "
                f"{x} and covers another {z}. Add the two distances for the length of the trip.")
    if d == 1:
        return (f"A pump delivers water at {a} for {b}, moving {c}. It then runs for {y} at "
                f"{x} and moves another {z}. Add the two volumes to find the total.")
    return (f"A heater draws {a} for {b}, using {c} of energy. It then runs at {x} for {y}, "
            f"using a further {z}. Its total energy use is the sum of those amounts.")


def trial():
    summary = defaultdict(Counter)
    times = defaultdict(list)
    mismatches = []
    for seed, d, bits in itertools.product(range(631611,631635),range(3),(0,8,16)):
        field = key(seed)
        value = int(np.random.default_rng([631650,seed,d]).integers(65536))
        value = value%(1<<bits) if bits else None
        stages = select(d,field,bits,value)
        for form in ("clean","order","words","ru","delete","replace"):
            for i in (range(6) if form in ("delete","replace") else [None]):
                text = render(d,stages,form,i)
                for method in MODES:
                    t0 = time.process_time_ns()
                    decision = read(text,field,method=method,alpha=.01)
                    elapsed = time.process_time_ns()-t0
                    times[method].append(elapsed/1e6)
                    for alpha in (.001,.01):
                        accepted = decision.detected and decision.p <= alpha
                        ok = accepted and (decision.domain,decision.bits,decision.value) == (
                            DOMAINS[d].name,bits,value)
                        column = "correct" if ok else "wrong" if accepted else "refused"
                        summary[form,method,alpha][column] += 1
                        if alpha == .001 and method == "S16" and not ok:
                            mismatches.append([seed,d,bits,form,i,decision.reason])
    rows = [dict(form=f,method=m,alpha=a,**dict(c),n=sum(c.values()))
            for (f,m,a), c in summary.items()]
    return {"numpy":np.__version__, "python":platform.python_version(), "results":rows,
            "cpu_ms_warm":{m:dict(zip(["q50","q95","q99"],np.percentile(v[1:],[50,95,99]),strict=True))
                           for m,v in times.items()},
            "failures":mismatches}


if __name__ == "__main__":
    result = trial()
    Path(__file__).with_name("screen.json").write_text(json.dumps(result, indent=2)+"\n")
    for row in result["results"]:
        if row["alpha"] == .001 and row["method"] == "S16":
            print(row)
    print(result["cpu_ms_warm"]["S16"])
