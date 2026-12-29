"""S64b. Explicitly one pattern per tile. The joint code and the reader are unchanged."""
from __future__ import annotations

from . import tasks as t
from .code import Book, Bundle, Refusal


def _extended():
    words = dict(t.LEXICON)
    for symbol, forms in enumerate((
        "окружность окружности окружностью окружностей окружностям окружностями окружностях "
        "кружок кружка кружку кружком кружке кружки кружков кружкам кружками кружках "
        "кружочек кружочка кружочку кружочком кружочке кружочки кружочков кружочкам кружочками кружочках",
        "квадратик квадратика квадратику квадратиком квадратике квадратики квадратиков квадратикам квадратиками квадратиках",
        "треугольничек треугольничка треугольничку треугольничком треугольничке треугольнички "
        "треугольничков треугольничкам треугольничками треугольничках",
        "звёздочка звёздочку звёздочки звёздочкой звёздочкою звёздочке звёздочек звёздочкам звёздочками звёздочках",
    )):
        for tok in forms.split():
            k = tok.casefold().replace("ё", "е")
            if not t.TOKEN.fullmatch(k) or words.setdefault(k, (2, symbol)) != (2, symbol):
                raise AssertionError(tok)
    return words


LEXICON = _extended()


def find(text):
    if not isinstance(text, str) or len(text) > 16000:
        raise Refusal("Недопустимый размер текста")
    for x in t.TOKEN.finditer(text):
        entry = LEXICON.get(x.group().casefold().replace("ё", "е"))
        if entry is not None:
            yield t.Hit(x.start(), x.end(), *entry)


def extract(text: str) -> Bundle:
    tapes = ([], [], [])
    for x in find(text):
        tapes[x.role].append(x.symbol)
    return tuple(tuple(s) for s in tapes)


def render(tapes: Bundle, lang="ru"):
    if lang not in ("ru", "en"):
        raise Refusal("Неизвестный язык")
    if len(tapes) != 3 or any(len(z) != t.N or any(not 0 <= v < 4 for v in z) for z in tapes):
        raise Refusal("Неверное число шагов или признаков")
    cells = tuple(zip(*tapes, strict=True))
    phrases = []
    for i, row in enumerate(cells):
        p = t._entry("tiles", lang, *row)
        # When adjacent tiles repeat the same design, make their separation
        # explicit. Neither marker is required for decoding.
        if i % 4 and cells[i-1][1:] == row[1:]:
            p = ("ещё " if lang == "ru" else "another ") + p
        phrases.append(p)
    a, b, d, e, f, g, h, j, k, l, m, n, o, p, q, r = phrases
    if lang == "ru":
        text = (
            "Для школьной выставки собирают панно из шестнадцати плиток. "
            "На каждой плитке будет группа одинаковых фигур. "
            "Нарисуйте эскиз по рядам слева направо. "
            f"Вверху слева нарисуйте {a}, а на соседней плитке — {b}. "
            f"Правее поместите {d}, а в конце ряда — {e}. "
            f"В следующем ряду слева изобразите {f}, рядом с ними — {g}. "
            f"На остальных плитках этого ряда изобразите сначала {h}, затем {j}. "
            f"В ряду ниже на первой плитке нарисуйте {k}, на следующей — {l}. "
            f"Дальше идут {m}, а у правого края — {n}. "
            f"Внизу слева поместите {o}, а на соседней плитке — {p}. "
            f"На предпоследней плитке изобразите {q}, на последней — {r}. "
            "Каких фигур на панно больше всего, если не учитывать их цвет?"
        )
    else:
        text = (
            "The art club is making a panel of sixteen tiles for a school exhibition. "
            "Each tile will have a group of identical shapes. "
            "Sketch the design one row at a time, working from left to right. "
            f"Draw {a} at the top left and put {b} on the next tile. "
            f"Add {d} to the right and finish the row with {e}. "
            f"Start the next row with {f} and put {g} beside them. "
            f"On the remaining tiles in this row, draw {h} followed by {j}. "
            f"In the row below, draw {k} on the first tile and {l} on the next. "
            f"Then add {m} and finish with {n} on the right. "
            f"At the bottom left, draw {o} and place {p} on the next tile. "
            f"Draw {q} on the penultimate tile and {r} on the last. "
            "Which shapes appear most often, counting all colours together?"
        )
    if extract(text) != tuple(tuple(z) for z in tapes):
        raise Refusal("Самопроверка ролей не прошла")
    return text


def issue(book: Book, raw: bytes | None, lang="ru"):
    text = render(book.write(raw), lang)
    if book.read(extract(text)) != raw:
        raise Refusal("Самопроверка записи не прошла")
    return text
