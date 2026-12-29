"""S37-G. Assemble 80 independent story pairs without running any detector."""
from pathlib import Path
import numpy as np

from research.rewriter4.tasks import pack
from wassermark.event_code import EventKey, EXTENDED
from wassermark.event_text import EventText, article
from wassermark import event_extra as lex


HERE = Path(__file__).parent
TARGETS = ("ru", "en")


def cases():
    for i in range(80):
        seed = 637401 + i
        block = i // 20
        rng = np.random.default_rng([637491, i])
        data = rng.bytes(block) if block in (1, 2) else None
        marked = block < 3
        if marked:
            sender = EventText(EventKey.demo(seed, q=EXTENDED), version="insert")
            original = sender.encode(data, n=2)
        else:
            original = tuple(zip(*(rng.choice(EXTENDED, 2, replace=False).tolist()
                                   for _ in range(3)), strict=True))
        new = tuple(zip(*(rng.choice(sorted(set(range(EXTENDED))-set(col)), 2, replace=False).tolist()
                          for col in zip(*original, strict=True)), strict=True))
        assert all(len(set(col)) == 4 for col in zip(*(original+new), strict=True))
        yield dict(i=i, seed=seed, data=data, marked=marked, original=original,
                   new=new, bits=None if not marked else block*8)


def arrangement():
    order = np.random.default_rng(637493).permutation(160)
    return {(i, target): int(order[2*i+j]) for i in range(80) for j, target in enumerate(TARGETS)}


def task(case, target, idx):
    if target == "ru":
        src, language, limit = "en", "Russian", 640
        extra = " ".join(f"{name} from {city} orders {article(item)}."
                         for name, city, item in lex.terms(case["new"], src))
    else:
        src, language, limit = "ru", "English", 384
        extra = " ".join(f"{name} из {city} заказывает {item}."
                         for name, city, item in lex.terms(case["new"], src))
    instruction = (
        f"Translate the shop's example into natural {language} for a new employee. "
        f"Add exactly two new orders to the example, translating these as well: {extra} "
        "Keep both original orders, preserve the name, city and item for each of the four "
        "customers, and retain the practical lesson. Return just one paragraph in "
        f"{language}."
    )
    text = lex.render(case["original"], src)
    assert lex.extract(text) == case["original"] and lex.extract(extra) == case["new"]
    return dict(id=idx, instruction=instruction, input=text, limit=limit)


def jobs():
    lookup = arrangement()
    inputs = [task(c, target, lookup[c["i"], target]) for c in cases() for target in TARGETS]
    assert sorted(d["id"] for d in inputs) == list(range(160))
    assert len({d["input"] for d in inputs}) == 160
    return sorted(inputs, key=lambda x: x["id"])


if __name__ == "__main__":
    print(pack(jobs(), folder=HERE, filename="gpu", out="extra"))
