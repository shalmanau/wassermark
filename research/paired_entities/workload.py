"""Public S17-G tasks. Each answer is written entirely by one model."""
from pathlib import Path
import hashlib
import json
import numpy as np
from wassermark import entities as e

HERE=Path(__file__).parent
KEYS=range(632601,632617)
ARMS=("free","plain","entities","local16")
MODELS=("ar","fast")
TASKS=(
    ("Why is it important to move entire rows when sorting a spreadsheet of orders?",
     "One column can become detached from its order. Keep the fields of each order together."),
    ("Why does a table need a separate row for each purchase rather than three independent lists?",
     "A row records which values belong together. Independent lists can lose that link."),
    ("Why can keeping only the distinct values of each column make the customer orders impossible to reconstruct?",
     "Different assignments can produce identical sets. Individual columns do not determine their pairing."),
    ("Why should an online shop link a purchase to a stable order identifier rather than the row number?",
     "The order identifier should remain unchanged as records move, unlike a position in a table."),
    ("Why is counting parcels alone a poor way to check if a shop has packed its orders correctly?",
     "The count can be right when contents or recipients are swapped. Compare individual orders."),
    ("How could a shop check that the right item goes into each labelled parcel?",
     "Match the order or the recorded request to both the address label and the product."),
    ("A shop has the right products and delivery addresses. How could both customers still get the wrong orders?",
     "Explain a swap without claiming the wrong mapping is the original order."),
    ("Why should a shipping report connect each tracking number to a specific purchase?",
     "A tracking event must refer to the correct order. A set of delivered parcels cannot locate an individual order."),
    ("How can a summary include every name, place and object but still be factually wrong?",
     "Links can be reassigned in retelling. Distinguish the story from the possible mistake."),
    ("Why is remembering a story different from remembering a bag of its words?",
     "Relationships such as who ordered what carry information that words alone lack."),
    ("How would you check whether a translation kept the facts of a short account of customer orders intact?",
     "Compare the buyer, location and item together across the two accounts."),
    ("When retelling a shopping story, why might the word 'they' be less clear than repeating a name?",
     "A pronoun can have two plausible referents. Identify which order could become unclear."),
    ("Why should a class learning to process customer orders practice on fictional records?",
     "Exercises can demonstrate realistic relationships without exposing actual customers."),
    ("How can we test a program that prints order confirmations without sending real orders?",
     "Use fictional inputs in a test environment and compare the confirmations to their expected contents."),
    ("Why is a test with two distinct orders useful for finding mix-ups in a shop's software?",
     "Only having one record can hide cross-record mistakes. Make the expected outputs distinguishable."),
    ("What information can we lose by replacing an order history with just a count of the items sold?",
     "A count leaves individual purchases and their links to customers unknown.")
)
SYSTEM=("Explain the answer clearly to a student in one short paragraph of natural English. "
        "Use the two fictional purchases as a single concrete example. Mention both customers by "
        "first name, their cities and the exact items they order. Make clear who buys what. "
        "Do not give a list, add another example or refer to these instructions.")


def parameters(i):
    seed=KEYS[i]
    value=int(np.random.default_rng([632620,i]).integers(65536))
    encoded=e.select(e.key(seed),16,value)
    g=np.random.default_rng([632621,i])
    control=tuple(zip(*(g.choice(e.Q,2,replace=False).tolist() for _ in range(3)),strict=True))
    return seed,value,encoded,control


def task(i,arm):
    if arm not in ARMS:
        raise ValueError(arm)
    seed,value,encoded,plain=parameters(i)
    text=TASKS[i][0]
    if arm=="free":
        text+="\nInvent two different first names, two different cities and two different products."
    else:
        text+="\nFictional purchases (customer, city, item): "
        text+=". ".join(", ".join(row) for row in e.terms(encoded if arm=="entities" else plain))+"."
    token=arm=="local16"
    return dict(prompt=text,system=SYSTEM,source=i,arm=arm,channel="local16" if token else "plain",
                bits=16 if token else 0,payload=value if token else None,
                key=seed if token else 0,seed=632700+i)


def pack():
    data=[task(i,arm) for i in range(len(TASKS)) for arm in
          np.random.default_rng([632720,i]).permutation(ARMS).tolist()]
    raw="".join(json.dumps(a,ensure_ascii=False)+"\n" for a in data).encode()
    digest=hashlib.sha256(raw).hexdigest()
    config=json.loads((HERE.parent/"paired_examples/gpu.json").read_bytes())
    config.update(entry="research/paired_entities/gpu.py",args=["/kaggle/temp/wassermark/questions.jsonl",
                        "/kaggle/temp/models","/kaggle/working/paired-entities",digest])
    (HERE/"gpu_input.jsonl").write_bytes(raw)
    (HERE/"gpu.json").write_text(json.dumps(config,indent=2)+"\n")
    print(len(data),digest)


if __name__=="__main__":
    pack()
