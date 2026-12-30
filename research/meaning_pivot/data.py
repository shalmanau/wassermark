"""Only the sender and experiment runner use these frozen S89-E choices."""
import hashlib
import json
from pathlib import Path

from research.meaning_joint.editor import unpack, EDITS
from research.meaning_joint.editor_prepare import FROZEN
from research.meaning_joint.prepare import tidy
from research.meaning_prior.prepare import N, load_corpus
from .reader import normal


def sources(corpus):
    if hashlib.sha256(EDITS.read_bytes()).hexdigest() != FROZEN:
        raise ValueError('Different S89-E deltas')
    docs = load_corpus(corpus)
    alternatives = unpack(docs)
    return {d['id']:[[tidy(t)]+(alternatives[d['id']][i] if i < N else [])
                     for i,t in enumerate(d['sentences'])]
            for d in docs if d['id'] in alternatives}


def cached(root, kind):
    result = {}
    for folder in ('joint', 'editor'):
        raw = json.loads((root/folder/f'ru-{kind}.json').read_text())['data']
        for key, value in raw.items():
            value = normal(value)
            if result.setdefault(key, value) != value:
                raise ValueError('Translations differ between caches')
    return result


def digest(mapping):
    return hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()


PROJECT = Path(__file__).parent
