"""Reproduce the registered first vocabulary after deploying the stricter K3."""
from functools import partial

from wassermark import prose_topics as pt

topics = partial(pt.topics, legacy=True)
_occurrences = partial(pt._occurrences, legacy=True)
