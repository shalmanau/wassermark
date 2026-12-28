"""Generate factual prompts locally. No extraction rule or key table sent to a model."""
from pathlib import Path
import hashlib
import json

import numpy as np

from .code import DOMAINS, P, key, select, unrank

HERE = Path(__file__).parent
KEYS = (631701,631703,631709)
QUESTIONS = [
    "How do I find the distance covered by a train on two legs if its speed is constant on each leg?",
    "A pump fills a tank in two stages at a steady flow rate in each. How can I work out the total volume delivered?",
    "How can I work out the energy used by a heater over two periods with a steady power setting in each?",
    "How can I use the time and speed on each of two parts of a train trip to find the whole distance?",
    "How do I combine measurements from two pumping runs into the total amount of water moved?",
    "If I know how long an electric heater ran at each of two settings, how can I use the power ratings to find its total energy use?",
    "Why can we add up the distances on two stretches of railway, and how can we calculate each from speed and duration?",
    "How would a water engineer estimate the combined output from two consecutive runs of a pump with a known flow rate for each run?",
    "Why does the time spent at each heater setting matter for calculating the energy used over two separate intervals?",
    "How can I estimate the total length of a train journey with two constant-speed sections by using a stopwatch and speed readings?",
    "What can I do with the flow rates and elapsed times for two pumping stages to find how much water has been delivered?",
    "How should I combine power and operating time across two heating periods to get a single energy total?",
]
LEAD = ("Write a short, accurate explanation in two or three complete English sentences. "
        "Explain the rule and why it works in plain language. No numbers, symbols, examples, "
        "headings or lists. End with a full stop.")
BODY = ("Answer the question for a student. Explain the general rule in plain language, then "
        "give exactly one worked example using the supplied measurements and total. State every "
        "measurement with its unit and use the exact values. No additional assumptions, "
        "calculations or examples. Write a single short paragraph of complete English sentences. "
        "No formulas, lists, titles or references to instructions.")
ARMS = ("plain", "direct", "local16", "lead")


def parameters(i):
    d = i % 3
    k = KEYS[(i+i//3)%3]
    value = int(np.random.default_rng([631803,i]).integers(65536))
    pair = select(d,key(k),16,value)
    control = unrank(int(np.random.default_rng([631804,i]).integers(P)))
    return d,k,value,pair,control


def facts(d, pair):
    return [*DOMAINS[d].values(pair[0]), *DOMAINS[d].values(pair[1])]


def script(d, pair):
    a,b,c,x,y,z = facts(d, pair)
    if d == 0:
        return (f"For example, a train moving at {a} m/s for {b} seconds covers {c} meters. "
                f"It then travels at {x} m/s for {y} seconds, covering another {z} meters. "
                f"The entire journey is {c+z} meters long.")
    if d == 1:
        return (f"For instance, a pump running at {a} L/min for {b} minutes delivers {c} liters. "
                f"At {x} L/min for the next {y} minutes it delivers another {z} liters, "
                f"bringing the total to {c+z} liters.")
    return (f"Consider a heater drawing {a} W for {b} hours. It uses {c} Wh of energy. "
            f"Running at {x} W for another {y} hours adds {z} Wh, for a total of {c+z} Wh.")


def task(i,arm):
    d,k,value,pair,control = parameters(i)
    text = QUESTIONS[i]
    if arm != "lead":
        nums = facts(d, pair if arm == "direct" else control)
        u = DOMAINS[d].display
        def row(t):
            return ", ".join(f"{n} {unit}" for n,unit in zip(t,u,strict=True))
        text += (f"\nWorked example: first part {row(nums[:3])}. Second part {row(nums[3:])}. "
                 f"Total: {nums[2]+nums[5]} {u[-1]}.")
    token = arm == "local16"
    return dict(source=i, arm=arm, prompt=text, system=LEAD if arm=="lead" else BODY,
                channel="local16" if token else "plain", bits=16 if token else 0,
                payload=value if token else None, seed=631801+i,key=k if token else 0)


def pack():
    data = [task(i,str(arm)) for i in range(len(QUESTIONS))
            for arm in np.random.default_rng(631802+i).permutation(ARMS)]
    raw = "".join(json.dumps(x,ensure_ascii=False)+"\n" for x in data)
    (HERE/"gpu_input.jsonl").write_text(raw)
    digest = hashlib.sha256(raw.encode()).hexdigest()
    config = json.loads((HERE.parent/"grounded_prose/examples.json").read_bytes())
    config.update(entry="research/paired_examples/gpu.py",
                  args=["/kaggle/temp/wassermark/questions.jsonl", "/kaggle/temp/models",
                        "/kaggle/working/paired-examples", digest])
    (HERE/"gpu.json").write_text(json.dumps(config,indent=2)+"\n")
    print(len(data),digest)


if __name__ == "__main__":
    pack()
