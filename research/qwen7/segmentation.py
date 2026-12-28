"""Fixed, non-keyed end-of-sentence rule for R2. Never query detection scores."""
from __future__ import annotations

from dataclasses import dataclass
import re

from wassermark.wordcode import words

STOP = 125
PUNCT = re.compile(r'''(?P<mark>[.?!]+)[”"'’)\]}]*(?=\s|$)''')
SKIP = re.compile(r'(?<![A-Za-z])(?:e\.g|i\.e|etc|Mr|Mrs|Dr|Prof|Fig|St|vs|U\.S|[A-Za-z])\.$', re.I)


def boundaries(text):
    """Stop only at observable punctuation followed by whitespace or the end."""
    clean = text.rstrip()
    for hit in PUNCT.finditer(clean):
        if (hit.end() < len(clean) and hit['mark']=='.' and
                SKIP.search(clean[:hit.end('mark')])):
            continue
        yield hit.end()


def finished(text):
    clean = text.rstrip()
    return bool(clean) and any(x==len(clean) for x in boundaries(clean)) and bool(words(clean))


def trim(text, *, threshold=None):
    if threshold is not None and threshold<1:
        raise ValueError('A positive word count is required')
    prefix = ''
    for end in boundaries(text):
        prefix = text[:end]
        if threshold is not None and len(words(prefix))>=threshold:
            return prefix
    return prefix if words(prefix) else ''


@dataclass(frozen=True)
class Slice:
    text: str
    bpe_seen: int
    capped: bool
    incomplete_utf8: bool
    removed: int


def frames(tokenizer, ids, limit):
    """Capped refers to the source trajectory at that slice, including exact boundary hits."""
    if len(ids)>limit or limit not in (384,512):
        raise ValueError('Different maximum length')
    levels = [('full',limit)] + ([('first384',384)] if limit>384 else [])
    for name,k in levels:
        raw = tokenizer.decode(ids[:k]).strip()
        text = raw.rstrip('\ufffd')
        if '\ufffd' in text:
            raise ValueError('Internal UTF-8 damage')
        n = len(words(text))
        common = dict(bpe_seen=min(len(ids),k), capped=len(ids)>=k)
        yield name, Slice(text, **common, incomplete_utf8=raw!=text, removed=0)
        clean = trim(text)
        yield name+'_trim', Slice(clean, **common, incomplete_utf8=False, removed=n-len(words(clean)))
        if name=='full':
            early = trim(text, threshold=STOP)
            yield 'stop125', Slice(early, **common, incomplete_utf8=False, removed=n-len(words(early)))
