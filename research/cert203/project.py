"""Original benchmark channel omits targets in singleton groups by default."""

from wassermark.meaning_resilience import local as _local


def local(text, active, *, include_singletons=False, excluded_groups=frozenset()):
    return _local(
        text, active, include_singletons=include_singletons, excluded_groups=excluded_groups
    )
