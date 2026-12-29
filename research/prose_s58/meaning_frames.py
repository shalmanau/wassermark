"""S58c. Russian reading-comprehension prompts built from compatible questions."""
from collections import defaultdict
from dataclasses import dataclass

from .quotes import words


@dataclass(frozen=True)
class Clause:
    operation: str
    phrase: str
    tokens: tuple[str, ...]


def clauses():
    """Each phrase is immediately followed by a verbatim, complete quotation."""
    subj = ("фраза", "цитата", "этот отрывок", "отрывок", "фрагмент текста",
            "фрагмент", "это предложение")
    obj = ("фразу", "фразу из текста", "цитату", "отрывок", "этот отрывок",
           "фрагмент", "фрагмент текста", "предложение", "слова")
    gen = ("слов", "фразы", "цитаты", "отрывка", "фрагмента", "фрагмента текста",
           "этого предложения", "этого отрывка")
    dat = ("словам", "фразе", "цитате", "отрывку", "фрагменту",
           "фрагменту текста", "этому предложению")
    loc = ("словах", "фразе", "цитате", "отрывке", "фрагменте",
           "предложении", "этом отрывке", "фрагменте текста")
    stems = ("Как вы понимаете слова", "Каков смысл слов", "Что в этом рассказе означают слова",
             "О чём идёт речь в этом предложении", "Что означают в тексте слова")
    for start in stems:
        yield "meaning", start
    for start in ("Что вам запомнилось", "Что вы узнали", "Что мы узнаём",
                  "Что можно узнать", "Что вам стало понятно", "Что вы поняли",
                  "Что мы можем узнать", "Что вам стало известно",
                  "Какие сведения можно почерпнуть",
                  "Какие подробности мы узнаём", "Что нам стало известно",
                  "Какие подробности стали вам известны"):
        for noun in gen:
            yield "fact", f"{start} из {noun}"
    for start in ("Что означает", "О чём говорит", "Что сообщает нам", "О чём рассказывает",
                  "Какую деталь раскрывает", "Что описывает",
                  "О чём нам говорит", "Какую подробность раскрывает", "О чём нам рассказывает",
                  "Что помогает понять", "О чём говорит нам", "Какую деталь нам помогает заметить",
                  "Что помогает представить", "О какой подробности рассказывает",
                  "Какой факт сообщает", "Какие сведения содержит",
                  "Какие подробности сообщает нам", "Что в рассказе помогает понять",
                  "Какой смысл передаёт", "Что в тексте означает"):
        for noun in subj:
            yield "meaning" if start.startswith(("Что оз", "Что в тек", "Какой см")) else "fact", f"{start} {noun}"
    for start in ("О чём идёт речь", "О чём говорится", "Что именно описано",
                  "О чём нам рассказывает автор", "Что сказано", "Что вы отметили для себя",
                  "Что говорится", "Что в первую очередь бросается в глаза",
                  "Что вам запомнилось", "Что особенно важно", "Что привлекло ваше внимание",
                  "Какую подробность вы заметили", "Какие детали вы заметили",
                  "Что показалось вам главным", "Что вы считаете главным",
                  "Что вас заинтересовало", "Какие сведения содержатся",
                  "Что именно подчёркивает автор", "Что вам кажется важным",
                  "Что автор описывает", "Что бы вы выделили",
                  "О какой детали говорится", "О каком факте говорится"):
        for noun in loc:
            prep = "во" if noun.startswith("фр") else "в"
            yield "detail", f"{start} {prep} {noun}"
    for start in ("Как можно понять", "Как вы понимаете", "Как вы поняли",
                  "Как вы можете объяснить", "Как бы вы объяснили", "Как можно объяснить",
                  "Как понять в контексте всего рассказа", "Как понять",
                  "Как вы понимаете в контексте рассказа",
                  "Как можно истолковать", "Как объяснить"):
        for noun in obj:
            yield "meaning", f"{start} {noun}"
    for start in ("Как вы объясните смысл", "Как бы вы передали смысл",
                  "Как вы поняли смысл", "Как передать смысл", "Как передать содержание",
                  "Как кратко передать содержание", "Как понять смысл",
                  "Как вы передадите смысл", "Каков смысл", "Как можно передать смысл",
                  "Как своими словами объяснить смысл", "Как можно выразить смысл",
                  "Как можно передать содержание", "Как вы объясните значение",
                  "Как своими словами передать смысл", "Как бы вы объяснили смысл",
                  "Как бы вы передали содержание", "Как изложить содержание"):
        for noun in gen:
            if "содержание" in start and noun in ("слов", "фразы"):
                continue
            yield "paraphrase", f"{start} {noun}"
    for start in ("Как можно пересказать", "Как бы вы пересказали",
                  "Как бы вы кратко пересказали", "Как можно пересказать своими словами",
                  "Как вы перескажете", "Как своими словами пересказать",
                  "Как бы вы пересказали своими словами", "Как вы могли бы пересказать",
                  "Как кратко пересказать", "Как бы вы передали своими словами",
                  "Как можно передать своими словами", "Как передать своими словами"):
        for noun in ("фрагмент", "отрывок", "фрагмент текста", "этот отрывок"):
            yield "paraphrase", f"{start} {noun}"
    for start in ("Какой заголовок вы бы дали", "Какой заголовок подошёл бы к",
                  "Какое название можно дать", "Какое название вы бы дали",
                  "Какой заголовок можно подобрать к", "Какое название подошло бы к",
                  "Какой заголовок вы бы подобрали к"):
        for noun in ("фрагменту", "отрывку", "фрагменту текста", "этому отрывку"):
            yield "title", f"{start} {noun}"
    for start in ("Как вы озаглавите", "Как можно озаглавить", "Как бы вы озаглавили",
                  "Как бы вы назвали", "Как можно назвать"):
        for noun in ("фрагмент", "отрывок", "фрагмент текста", "этот отрывок"):
            yield "title", f"{start} {noun}"
    for start in ("О чём можно судить по", "Что можно понять по",
                  "Какие выводы можно сделать по", "О чём вы можете судить по",
                  "О чём мы можем судить по"):
        for noun in dat:
            yield "detail", f"{start} {noun}"


def pack():
    chosen = defaultdict(list)
    for operation, phrase in clauses():
        seq = words(phrase)
        if all(sum(x != y for x, y in zip(other.tokens, seq)) >= 3 for other in chosen[len(seq)]):
            chosen[len(seq)].append(Clause(operation, phrase, seq))
    return tuple(c for group in chosen.values() for c in group)


HEADS = pack()


def _label(c):
    # “Своими словами” may precede the *actual* quotation noun.
    for token in reversed(c.tokens):
        for stem in ("фрагмент", "слов", "отрыв", "цитат", "фраз", "предложени"):
            if token.startswith(stem):
                return stem
    raise AssertionError(c)


def _pairings():
    labels = tuple(map(_label, HEADS))
    for i, first in enumerate(HEADS):
        for j, second in enumerate(HEADS):
            if labels[i] == labels[j]:
                continue
            if first.tokens[:2] == second.tokens[:2]:
                continue
            if first.operation == second.operation and first.operation in ("title", "meaning", "paraphrase"):
                continue
            # Keep two distinct reading tasks. Avoid two synonymous requests
            # for a gloss and avoid switching between “we” and “you”.
            if {first.operation, second.operation} == {"meaning", "paraphrase"}:
                if "смысл" in first.tokens or "смысл" in second.tokens:
                    continue
            if (("мы" in first.tokens and "вы" in second.tokens) or
                    ("вы" in first.tokens and "мы" in second.tokens)):
                continue
            yield i, j


PAIRS = tuple(_pairings())
INV = {pair: j for j, pair in enumerate(PAIRS)}
F = len(PAIRS)
BY_LENGTH = {n: tuple((i, c.tokens) for i, c in enumerate(HEADS) if len(c.tokens) == n)
             for n in {len(c.tokens) for c in HEADS}}
