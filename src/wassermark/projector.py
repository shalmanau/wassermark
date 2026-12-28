"""Incremental canonical projection for the verified Qwen BPE vocabulary."""
from __future__ import annotations

from functools import lru_cache

from .projected_race import next_codes
from .wordcode import _PATTERN, lexical_text


class QwenProjector:
    """Cache only publicly enumerable single-token effects, never an answer.

    A fresh instance is per request. For canonical English and Russian words
    the Qwen Split regex isolates each word plus a possible preceding space.
    Once followed by punctuation or whitespace, a word cannot be extended.
    """
    vocab = 151643

    def __init__(self, race):
        self.race = race
        self.tok = race.tok
        # The closures live only as long as this instance. Avoid decorating
        # a method, which would keep tokenizers and keys alive globally.
        tok = self.tok

        @lru_cache(maxsize=16384)
        def decoded(i):
            return tok.decode([i], skip_special_tokens=False)

        @lru_cache(maxsize=32768)
        def tokenize(fragment):
            return tuple(tok.encode(fragment,add_special_tokens=False).ids)

        @lru_cache(maxsize=32768)
        def extension(tail, after_first, token):
            raw = decoded(token)
            if raw.endswith('\ufffd'):
                return None
            changed = lexical_text(tail+raw)
            if not changed:
                return None
            prefix = ' ' if after_first else ''
            original = tokenize(prefix+tail) if tail else ()
            new = tokenize(prefix+changed)
            k = len(original)
            if k >= len(new) or new[:k] != original:
                return None
            return new[k]

        self.extension = extension

    def __call__(self, ids, candidates):
        if not ids:
            return self.race.address([]), [self.extension('',False,int(t)) if t < self.vocab else None
                                            for t in candidates]
        raw=self.tok.decode(ids,skip_special_tokens=False)
        if raw.endswith('\ufffd'):
            # A trailing incomplete byte sequence can combine with a new token.
            return next_codes(self.race,ids,candidates)
        lower=raw.lower().replace('ё','е')
        words=list(_PATTERN.finditer(lower))
        tail=words[-1].group() if words and words[-1].end()==len(lower) else ''
        after_first=len(words)>int(bool(tail))
        canonical=' '.join(m.group() for m in words)
        base=self.tok.encode(canonical,add_special_tokens=False).ids
        return self.race.address(base), [self.extension(tail,after_first,int(t)) if t < self.vocab else None
                                         for t in candidates]
