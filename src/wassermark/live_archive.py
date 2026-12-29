"""Replay S36, S36-EN and the S43/S45 English prefixes without inference.

The public experiment ID selects exactly one rim1-3 key. The detection path
uses only that key and the submitted text. Reference answers and generation
traces are never passed to the reader.
"""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .live_mark import MarkError
from .word_track_profile import KINDS, profile
from .word_track_race import TrackRace
from .word_tracks import TrackReader
from .wordcode import words

_RESEARCH = Path(__file__).resolve().parents[2] / "research"
_SETS = {
    "ru": ("word_boundary", {"ar": "ar4"}),
    "en": ("word_boundary_en", {"ar": "ar7", "fast": "fast7"}),
}
_ARMS = ("plain", "tracks")


def _identifier(lang, model, source, arm):
    return f"{lang}-{model}-{source + 1:02d}-{arm}"


def _catalogue():
    """Only public task specifications are needed to select the reader."""
    examples, seeds = {}, {}
    for lang, (study, models) in _SETS.items():
        tasks = (_RESEARCH / study / "gpu_input.jsonl").read_text(encoding="utf-8")
        for line in tasks.splitlines():
            spec = json.loads(line)
            arm = spec["arm"]
            if arm not in _ARMS:
                continue
            for model in models.values():
                name = _identifier(lang, model, spec["source"], arm)
                if name in examples:
                    raise ValueError("Duplicate S36 experiment ID")
                examples[name] = dict(id=name, question=spec["prompt"], lang=lang,
                                      model=model, arm=arm)
                seeds[name] = spec["key"]
    if len(examples) != 72:
        raise ValueError("Incomplete S36 task specifications")
    return examples, seeds


@lru_cache(maxsize=1)
def _answers():
    """Keep only published strings and slice offsets. Called by load(), never detect()."""
    stops = json.loads((_RESEARCH / "stop_prefix" / "results.json").read_bytes())["rows"]
    prefix = {(r["model"], r["question"] - 1): r for r in stops}
    if len(prefix) != 24:
        raise ValueError("Incomplete S45 archive")
    answers = {}
    for lang, (study, models) in _SETS.items():
        rows = json.loads((_RESEARCH / study / "answers.json").read_bytes())
        for row in rows:
            arm = row["arm"]
            if arm not in _ARMS:
                continue
            model, source, text = row["model"], row["source"], row["text"]
            name = _identifier(lang, models[model], source, arm)
            if name in answers:
                raise ValueError("Duplicate S36 answer")
            answer = dict(text=text)
            if lang == "en" and arm == "tracks":
                cut = prefix.pop((model, source))
                if not (cut["key"] == row["key"] and cut["tokens"] == row["tokens"]
                        and 0 < cut["end"] <= cut["base_end"] <= len(text)):
                    raise ValueError("Mismatched S45 prefix and S36 answer")
                answer.update(stop43=text[:cut["base_end"]], stop45=text[:cut["end"]],
                              saved_tokens=cut["saved"])
            answers[name] = answer
    if prefix or len(answers) != 72:
        raise ValueError("Incomplete S36 answers")
    return answers


def _positions(reader, text, terms, alpha):
    """Word indices and insertion gaps are zero-based. Last gap is len(terms)."""
    refined = profile(reader, text)
    lower, upper = refined.interval()
    result = dict(words=terms, lower=lower, upper=upper, certified=upper <= alpha)
    for action in KINDS:
        result[action] = [dict(index=site.index, lower=site.lower, upper=site.upper,
                               state=site.state(alpha)) for site in getattr(refined, action)]
    return result


class Archive:
    """The ID is an explicit choice, never selected by searching for a small p."""

    def __init__(self, tokenizer):
        self._examples, self._seeds = _catalogue()
        self._tokenizer = tokenizer
        self._readers = {}

    def examples(self):
        return [self._examples[k].copy() for k in sorted(self._examples)]

    def _check(self, id):
        if not isinstance(id, str) or id not in self._seeds:
            raise MarkError("Выберите один из опубликованных примеров эксперимента.")

    def load(self, id):
        self._check(id)
        return {**self._examples[id], **_answers()[id]}

    def showcase(self, id):
        item = self.load(id)
        if item['lang'] == 'ru':
            # S44 revisions are reader inputs only if selected by the user.
            from research.editor_words.extract import overwrite, sources
            key = int(id.split('-')[2]) - 1, item['arm']
            original, revised = sources()[key]
            if original != item['text']:
                raise ValueError('Mismatched S44 source')
            rows = json.loads((_RESEARCH / 'editor_words' / 'edits.json').read_bytes())
            edits = next(r['edits'] for r in rows if (r['source'], r['arm']) == key)
            item['edited'] = revised
            item['changes'] = [dict(old=e['old'], new=e['new'], text=overwrite(original, [e]))
                               for e in edits]
        return item

    def detect(self, id, text, alpha=.01, *, detailed=False):
        self._check(id)
        if not isinstance(text, str) or len(text) > 24_000:
            raise MarkError("Нужен текст длиной до 24 000 символов.")
        if alpha not in (.01, .001):
            raise MarkError("Выберите уровень 1% или 0,1%.")
        terms = words(text)
        if len(terms) > 600:
            raise MarkError("В эксперименте можно проверить не более 600 слов.")
        seed = self._seeds[id]
        if seed not in self._readers:
            key = np.random.default_rng([8, seed]).bytes(32)
            race = TrackRace(self._tokenizer, key)
            self._readers[seed] = TrackReader(race, mode="rim1", scale=3)
        reader = self._readers[seed]
        bound = reader.certify(text)
        certificate = dict(clean=bound.clean, substitution=bound.substitution,
                           insertion=bound.insertion, deletion=bound.deletion,
                           worst=bound.worst, certified=bound.worst <= alpha)
        result = dict(channel="experiment", profile="rim", detected=bound.clean <= alpha,
                      count=bound.count, bits=0, number=None, p=bound.clean, nominal=alpha,
                      certificate=certificate)
        if detailed:
            result["positions"] = _positions(reader, text, terms, alpha)
        return result
