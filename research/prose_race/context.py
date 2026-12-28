"""P8d. Addresses computed only from the canonical prefix before a choice."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.diffusion.align import dense_ids, digest
from research.prose_token.fit import DATA, TOKENIZER, pairs
from wassermark.prose_token import VOCAB
from wassermark.wordcode import lexical_text

METHODS = ('position', 'count1', 'count2', 'adaptive', 'first', 'reset')
RARE_LIMIT, COMMON_CUTOFF = 10, .005
BOS = -1


def corpus(path, tok):
    train, _ = pairs(path)
    frequencies, words = np.zeros(VOCAB, dtype=np.int64), Counter()
    for start in range(0, len(train), 2048):
        texts = [lexical_text(v) for row in train[start:start+2048] for v in row]
        words.update(word for text in texts for word in text.split())
        for seq in dense_ids(texts, tok):
            np.add.at(frequencies, seq, 1)
    common = np.flatnonzero(frequencies >= frequencies.sum()*COMMON_CUTOFF)
    nonrare = sorted(word for word, count in words.items() if count > RARE_LIMIT)
    return dict(data_sha256=DATA, tokenizer_sha256=TOKENIZER, n_train=len(train),
                n_tokens=int(frequencies.sum()), n_words=words.total(), n_types=len(words),
                freq_limit=COMMON_CUTOFF, rare_limit=RARE_LIMIT, common=common.tolist(),
                nonrare=nonrare)


class AddressBook:
    def __init__(self, tok, common, nonrare):
        self.tok = tok
        self.common, self.nonrare = frozenset(common), frozenset(nonrare)
        self.starts = frozenset(i for i in range(VOCAB) if tok.id_to_token(i).startswith("Ġ"))

    @classmethod
    def load(cls, tok, path):
        data = json.loads(path.read_text())
        if (data['data_sha256'] != DATA or data['tokenizer_sha256'] != TOKENIZER
                or data['freq_limit'] != COMMON_CUTOFF or data['rare_limit'] != RARE_LIMIT):
            raise ValueError("Wrong address corpus version")
        return cls(tok, data['common'], data['nonrare'])

    def tags(self, ids):
        """One tuple before each ID, plus the next one after the last ID."""
        tags = [(0, (BOS, 0), ((BOS, BOS), 0), ((BOS,), 0), BOS, ('', 0))]
        c1, c2 = Counter(), Counter()
        parent = BOS
        anchor, birth, start = '', 0, 0
        for i, current in enumerate(ids):
            if current in self.starts:
                word = self.tok.decode(ids[start:i]).strip()
                if len(word) >= 4 and word not in self.nonrare:
                    anchor, birth = word, i+1
                start = i
            pair = (parent, current)
            a1, a2 = c1[current], c2[pair]
            adaptive = (pair, a2) if current in self.common else ((current,), a1)
            tags.append((i+1, (current, a1), (pair, a2), adaptive,
                         current if not a1 else None, (anchor, i+1-birth)))
            c1[current] += 1
            c2[pair] += 1
            parent = current
        return tags

    def cells(self, ids):
        tags = self.tags(ids)
        fields = {m: {} for m in METHODS}
        for t, symbol in zip(tags[:-1], ids, strict=True):
            for m, tag in zip(METHODS, t, strict=True):
                if tag is not None:
                    fields[m].setdefault(tag, symbol)
        for m in METHODS[:4]:
            if len(fields[m]) != len(ids):
                raise ValueError("Address collision in a fresh method")
        return fields


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'tokenizer', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    args = p.parse_args()
    if digest(args.tokenizer) != TOKENIZER:
        raise ValueError("Wrong tokenizer")
    result = corpus(args.data, Tokenizer.from_file(str(args.tokenizer)))
    args.out.write_text(json.dumps(result, ensure_ascii=False)+'\n')
    print(result['n_tokens'], len(result['common']), len(result['nonrare']))
