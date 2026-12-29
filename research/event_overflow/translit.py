"""S41 fixed public preprocessing. The text is rewritten once before any keyed call."""
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.metadata import version
import re

from text_unidecode import unidecode
from wassermark import entities as ep, event_extra as lex


# Do not match the final/first part of a hyphenated word or apostrophe compound.
_PATTERN = re.compile(
    r"(?<![\w'’\-\u2010-\u2015])([^\W\d_]+)([ \t]+(из|from)[ \t]+)"
    r"([^\W\d_]+)(?![\w'’\-\u2010-\u2015])", re.IGNORECASE)


def roman(word):
    value = unidecode(ep.normalize(word)).casefold()
    return value if re.fullmatch("[a-z]+", value) else ""


@lru_cache(maxsize=1)
def _tables():
    if version("text-unidecode") != "1.3":
        raise RuntimeError("The S41 tables require text-unidecode==1.3")
    result = []
    for column in lex.vocabulary()[:2]:
        lookup = defaultdict(set)
        for i, record in enumerate(column):
            for form in record["aliases"]:
                key = roman(form)
                if key:
                    lookup[key].add(i)
        result.append({k: tuple(sorted(v)) for k, v in lookup.items()})
    return tuple(result)


def inventory():
    return [dict(keys=len(t), unique=sum(len(s) == 1 for s in t.values()),
                 aliases_by_multiplicity=dict(Counter(map(len, t.values()))))
            for t in _tables()]


def recover(word, role, lang):
    if ep.normalize(word) in lex.aliases():
        return word
    options = _tables()[role].get(roman(word), ())
    if len(options) != 1:
        return word
    return lex.vocabulary()[role][options[0]]["en" if lang == "en" else "form"]


def normalize(text):
    """Process only explicit single-word, one-to-one name/city links."""
    def substitute(match):
        name, space, prep, city = match.groups()
        lang = "en" if prep.casefold() == "from" else "ru"
        return recover(name, 0, lang) + space + recover(city, 1, lang)

    return _PATTERN.sub(substitute, text)
