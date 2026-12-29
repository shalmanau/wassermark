"""Public support check: can the R7c game preempt canonical S26b? No key needed."""
from collections import Counter
from fractions import Fraction
import json
from math import factorial, perm
from pathlib import Path
import unicodedata

from wassermark import event_extra as events
from wassermark import relation_payload as source
from wassermark import relation_picnic as picnic


def inventory(text):
    """Use the game parser's normalization and its own tokenization."""
    value = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    tokens = {w for w in source._WORD.findall(value) if w.isalpha()}
    active = Counter(c[0] for w in tokens if (c := source._entity(w)) is not None)
    if active[0] or any(h for h, _ in source.mentions(text)):
        raise AssertionError("A canonical spelling can name an animal")
    return dict(words=len(tokens), roles=[active[j] for j in range(5)])


def inspect(text):
    if picnic.public_search(text).cost:
        raise AssertionError("Unexpected game support")
    return dict(concert=inventory(text), picnic=inventory(picnic.recode(text)))


def prices(n):
    roles = source._profile(n)
    num = source.count(n)
    space = factorial(n)**roles
    data = []
    for k in range(n+1):
        mass = factorial(n-k)**roles
        price = Fraction(mass * num, space)
        assert price == Fraction(num, perm(n,k)**roles)
        # Disjoint edges (j,j) realize the lower bound until k=n-1.
        # At the final step, the minimum shell can merge with its neighbours.
        simple = picnic._simple_sizes(n,(k,)*roles)[0][1]
        matching = source._Matching(n, frozenset((i,i) for i in range(k)))
        general = next(iter(source._volumes([matching]*roles).values()))
        assert simple == general and general >= mass
        data.append(dict(animals=k, numerator=price.numerator,
                         denominator=price.denominator, lower=float(price)))
    return dict(roles=roles, labels=num, bounds=data,
                required_for_001=next(r["animals"] for r in data if 1000*r["numerator"] <= r["denominator"]),
                required_for_01=next(r["animals"] for r in data if 100*r["numerator"] <= r["denominator"]))


def check():
    # A synthetic concatenation to cover all realizable words, not an actual code.
    matrix = tuple((j,j,j) for j in range(events.Q))
    lexical = {lang:inspect(events.render(matrix,lang)) for lang in ("en","ru")}
    lexical["all_aliases"] = inspect(" ".join(events.aliases()))
    return dict(q=events.Q, aliases=len(events.aliases()), inventory=lexical,
                games={str(n):prices(n) for n in source.WIDTH})


if __name__ == "__main__":
    result = check()
    Path(__file__).with_name("compat.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result["inventory"])
    for n,r in result["games"].items():
        print(n, r["required_for_001"], r["required_for_01"])
