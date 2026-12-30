"""S85. A shared, source-specific book of small editorial omissions."""
from itertools import combinations
import re

import numpy as np


# Anaphoric and discourse cues for risk estimation, never substituted in text.
_LINK = re.compile(
    r'^(?:he|she|they|it|its|his|her|their|that|this|these|those|but|however|also|'
    r'on the other hand|therefore|meanwhile|then|the latter|such|which|'
    r'он[иао]?|ег[оа]|е[её]|им|ему|ей|их|это[тйм]?|эт[иа]|но|однако|также|'
    r'поэтому|между тем|так|затем|при этом|ведь|кроме того|зато|там|тогда)\b',
    re.I,
)


def _costs(source):
    """Integer penalties keep sender and receiver orderings reproducible."""
    tokens = [re.findall(r'\w+', text.casefold()) for text in source]
    sets = [{w for w in words if len(w) >= 4} for words in tokens]
    n = len(source)
    price, boundaries = [], [0]
    depth = straight = 0
    for i, text in enumerate(source):
        depth += sum(text.count(a)-text.count(b) for a,b in [('(',')'),('«','»'),('“','”')])
        straight = (straight + text.count('"')) % 2
        boundaries.append(700 * int(bool(depth or straight)))
        price.append(100 + min(60,len(tokens[i]))*2 + 220//(i+1) + 35*(n-i)//n)
    gaps = {}
    for i in range(1,n):
        for j in range(i+1,min(n,i+4)+1):
            cost = boundaries[i] + boundaries[j]
            if j < n:
                omitted = set.union(*sets[i:j])
                loss = len((omitted - sets[i-1]) & sets[j])
                cost += 65 + min(3,loss)*22 + 180*bool(_LINK.match(source[j]))
                if source[j].startswith(('"','«','“','—')):
                    cost += 110
            gaps[i,j] = cost
    return price,gaps


def codebook(source):
    """Index by byte to obtain retained source indices. First sentence required."""
    n = len(source)
    if not 11 <= n <= 32 or not all(isinstance(s,str) and s.strip() for s in source):
        raise ValueError('Нужно от 11 до 32 непустых предложений.')
    price,gaps = _costs(source)

    def loss(removed):
        start = prev = removed[0]
        penalty = 0
        for i in removed:
            penalty += price[i]
            if i > prev+1:
                penalty += gaps[start,prev+1]
                start = i
            prev = i
        return penalty + gaps[start,prev+1]

    candidates = (c for size in range(1,5) for c in combinations(range(1,n),size))
    best = sorted(candidates,key=loss)[:256]
    return tuple(tuple(i for i in range(n) if i not in omit) for omit in best)


def read(book, scores):
    """Return one byte, or raise on weak/ambiguous alignment. No payload hint."""
    a = np.asarray(scores, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all() or len(book) != 256:
        raise ValueError('Неверные сходства или таблица.')
    m,n = a.shape
    if not 11 <= n <= 32 or not n-7 <= m <= n+2 or any(
            len(rows) < n-4 or len(rows) >= n or rows[0] < 0 or rows[-1] >= n
            for rows in book):
        raise ValueError('Не совпадает размер текста.')
    # Compare every candidate via global alignment with gaps in either sequence.
    lengths = np.array([len(rows) for rows in book])
    width = max(lengths)
    indices = np.zeros((width,256),dtype=int)
    for i,rows in enumerate(book):
        indices[:len(rows),i] = rows
    gap = .21
    dp = np.repeat((-gap*np.arange(width+1))[:,None],256,axis=1)
    for i in range(m):
        old = dp
        dp = np.empty_like(old)
        dp[0] = -(i+1)*gap
        matches = a[i,indices] - .44
        for j in range(width):
            dp[j+1] = np.maximum(old[j]+matches[j],np.maximum(dp[j],old[j+1])-gap)
    totals = dp[lengths,np.arange(256)]
    best = int(totals.argmax())
    if totals[best] < .05*m or totals[best] - np.partition(totals,-2)[-2] < .05:
        raise ValueError('Неоднозначное чтение или неподходящий источник.')
    return best
