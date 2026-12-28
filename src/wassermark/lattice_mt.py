"""Incremental Marian beam search for ordinary lexical alternatives.

A candidate must pass explicit checks; callers may get fewer than k options.
These checks are a screen, not semantic entailment or a guarantee of accuracy.
No sentence text, prompt or candidate list is logged or retained.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
import unicodedata

import torch

from .live_diffusion import _cancel, _translator

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?|\d+(?:[.,]\d+)?")
_LEXICAL = re.compile(r"[а-я]+|[a-z]+")
_NUMBER = re.compile(r"[+−-]?\d+(?:[.,]\d+)?(?:\s*%)?")
_NEG = frozenset("no not never none neither nor nobody nothing nowhere without cannot "
                 "не нет никогда ни нигде нельзя никто ничего без невозможно отсутствует отсутствуют".split())
_START = frozenset(("the a an as at on in if by from of to for while although when with without "
                    "i it its he she we they you this these that those what why how where who "
                    "there here some most many first finally however so then but and or not no "
                    "в на у из и по для до как с к а о если при он она оно они мы я это эти "
                    "этот эта так но их его ее что когда некоторые однако поэтому не нет").split())


def _plain(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Provide one nonempty sentence")
    text = " ".join(unicodedata.normalize("NFC", text).split())
    if "\ufffd" in text or any(unicodedata.category(c) in {"Cf", "Cc", "Cs"} for c in text):
        raise ValueError("Unsupported hidden control or broken text")
    return text


def words(text):
    """Keep number and contraction boundaries for surface checks."""
    return tuple(t.casefold().replace("ё", "е").replace("’", "'") for t in _WORD.findall(text))


def lexical_key(text):
    """Count only different ordinary word sequences, matching wordcode.words."""
    return tuple(_LEXICAL.findall(text.lower().replace("ё", "е")))


def numbers(text):
    return tuple("".join(m.split()).replace(",", ".").replace("−", "-")
                 for m in _NUMBER.findall(text))


def negative(text):
    return any(t in _NEG or t.endswith("n't") for t in words(text))


def _names(text, include_leading):
    out = []
    for i, t in enumerate(_WORD.findall(text)):
        if len(t) < 2 or not any(c.isupper() for c in t):
            continue
        w = words(t)[0]
        if i or t.isupper() or not t.istitle() or (include_leading and w not in _START):
            out.append(w)
    return Counter(out)


def _contains_names(text, required):
    return not (required - Counter(words(text)))


def _surface_ok(source, candidate, language):
    if numbers(source) != numbers(candidate) or negative(source) != negative(candidate):
        return False
    if not words(candidate) or "http" in candidate.lower() or "<unk>" in candidate:
        return False
    english = len(re.findall("[A-Za-z]", candidate))
    russian = len(re.findall("[А-Яа-яЁё]", candidate))
    if (russian <= english if language == "ru" else english <= russian):
        return False
    if any(re.search("[A-Za-z]", w) and re.search("[А-Яа-яЁё]", w) for w in words(candidate)):
        return False
    if source.endswith((".", "!", "?")) and not candidate.endswith((".", "!", "?")):
        return False
    return True


def _near(anchor, candidate, include_leading):
    a, b = words(anchor), words(candidate)
    if not a or not .65*len(a) <= len(b) <= 1.45*len(a):
        return False
    if sum((Counter(a) & Counter(b)).values()) < .50*max(len(a), len(b)):
        return False
    if _names(anchor, include_leading) != _names(candidate, include_leading):
        return False
    if negative(anchor) != negative(candidate):
        return False
    grams = lambda seq: Counter(zip(seq, seq[1:], seq[2:]))
    before = grams(a)
    return all(n <= max(1, before[tri]) for tri, n in grams(b).items())


def _keep_running():
    return False


class LatticeMT:
    def __init__(self, models_path):
        root = Path(models_path)
        self.to_ru = _translator(root/"en-ru")
        self.to_en = _translator(root/"ru-en")

    @classmethod
    def from_loaded(cls, live_diffusion):
        obj = cls.__new__(cls)
        obj.to_ru = live_diffusion.to_ru
        obj.to_en = live_diffusion.to_en
        return obj

    @staticmethod
    @torch.inference_mode()
    def _beam(engine, text, count, cancelled):
        from transformers import StoppingCriteria, StoppingCriteriaList

        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                _cancel(cancelled)
                return False

        _cancel(cancelled)
        batch = engine.tokenizer([text], return_tensors="pt", truncation=False)
        n = int(batch.input_ids.shape[-1])
        if n > 160:
            raise ValueError("Split the input into individual sentences of at most 160 Marian tokens")
        options = dict(num_beams=count, num_return_sequences=count, use_cache=True, do_sample=False,
                       max_new_tokens=min(256, max(24, math.ceil(1.8*n+12))),
                       stopping_criteria=StoppingCriteriaList([Stop()]))
        if count > 1:
            options["early_stopping"] = True
        out = engine.net.generate(**batch, **options)
        _cancel(cancelled)
        return engine.tokenizer.batch_decode(out, skip_special_tokens=True)

    def candidates(self, text, *, source="en", target="ru", k=12, cancelled=_keep_running):
        if source not in ("en", "ru") or target not in ("en", "ru"):
            raise ValueError("Only English and Russian are supported")
        if type(k) is not int or not 1 <= k <= 24:
            raise ValueError("Expected 1 to 24 candidates")
        _cancel(cancelled)
        text = _plain(text)
        direct = self.to_ru if target == "ru" else self.to_en
        back = self.to_en if target == "ru" else self.to_ru
        requested_names = _names(text, include_leading=True)
        include_leading = bool(requested_names - _names(text, include_leading=False))
        same = source == target
        if same:
            if k == 1:
                return [text]
            pivot = self._beam(back, text, 1, cancelled)[0]
            if not _surface_ok(text, pivot, "en" if target == "ru" else "ru"):
                return [text]
            original = text
        else:
            pivot = text
            original = None
        width = 1 if k == 1 else min(32, math.ceil(k*1.5))
        raw = self._beam(direct, pivot, width, cancelled)
        seen = {lexical_key(text)} if same else set()
        result = [text] if same else []
        for candidate in raw:
            _cancel(cancelled)
            try:
                current = _plain(candidate)
            except ValueError:
                continue
            code = lexical_key(current)
            if code in seen or not _surface_ok(text, current, target):
                continue
            if original is None:
                # A cross-script name must also survive a separate reverse pass.
                # If literal names are intact this additional call is unnecessary.
                if requested_names and not _contains_names(current, requested_names):
                    reverse = self._beam(back, current, 1, cancelled)[0]
                    if not _contains_names(reverse, requested_names):
                        return []
                # A non-initial source name can move to the beginning in
                # translation. Keep that initial span fixed if necessary.
                if sum(_names(current, False).values()) < sum(requested_names.values()):
                    include_leading = True
                original = current
            if not _near(original, current, include_leading):
                continue
            seen.add(code)
            result.append(current)
            if len(result) == k:
                break
        return result[:k]
