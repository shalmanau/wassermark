"""S84-R. Forced retrieval against all summaries of the same article."""
from collections import Counter
import re
import numpy as np
from .abstract_code import book, read


def words(s):
    return {x[:5] for x in re.findall(r'\w+',s.casefold())}


def search(source, observed, encode):
    if not 16 <= len(source) <= 32:
        raise ValueError("Для поиска по пересказу нужно от 16 до 32 предложений в источнике.")
    code = book(len(source))
    x, y = encode(source), encode(observed)
    try:
        regular = read(code,y@x.T,8).value
    except ValueError:
        regular = None
    ids = np.asarray([code.select(x,i,8) for i in range(256)])
    units = list(map(words,source))
    frequency = Counter(t for terms in units for t in terms)
    items = words(' '.join(observed))
    def score(terms):
        mass = {t:np.log((len(source)+1)/(frequency[t]+1)) for t in sorted(terms)}
        return sum(a for t,a in mass.items() if t in items)/max(1e-8,sum(mass.values()))
    def z(a):
        return (a-a.mean())/max(1e-8,a.std())
    lexical = z(np.array(list(map(score,units))))
    phrases = observed + [a+' '+b for a,b in zip(observed,observed[1:])]
    semantic = z((x @ encode(phrases).T).max(axis=1))
    result = dict(regular=regular)
    for name,evidence in [('words',lexical),('meaning',semantic),('both',lexical+semantic)]:
        scores = evidence[ids].sum(axis=1)
        result[name] = int(np.round(scores,10).argmax())
    return result
