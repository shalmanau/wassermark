"""Two classroom tasks using the same three ordered factual streams."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from .code import Book, Bundle, N, Refusal

TOKEN = re.compile(r"[^\W_]+(?:[-‐‑][^\W_]+)*")
COUNTS = ("two", "three", "four", "five")
COLOURS = ("red", "green", "blue", "yellow")
SHAPES = ("circles", "squares", "triangles", "stars")
WIND = ("north", "east", "south", "west")
RU_COUNTS = ("два", "три", "четыре", "пять")
RU_SHAPES = (("круга", "квадрата", "треугольника", "звезды"),
             ("кругов", "квадратов", "треугольников", "звёзд"))
RU_CASE = ("красным", "зелёным", "синим", "жёлтым")
RU_GEN = ("красных", "зелёных", "синих", "жёлтых")
RU_NOM = ("красные", "зелёные", "синие", "жёлтые")
RU_WIND = ("север", "восток", "юг", "запад")
DELTAS = ((0, 1), (1, 0), (0, -1), (-1, 0))


def _lexicon():
    table = {}

    def add(role, c, terms):
        for t in terms.split():
            k = t.casefold().replace("ё", "е")
            if not TOKEN.fullmatch(k) or table.setdefault(k, (role, c)) != (role, c):
                raise AssertionError(t)

    for i, t in enumerate(("два две двух двум двумя", "три трёх трём тремя",
                           "четыре четырёх четырём четырьмя", "пять пяти пятью")):
        add(0, i, f"{i+2} {COUNTS[i]} {t}")
    for i, stem in ((0, "красн"), (1, "зелён"), (2, "голуб"), (3, "жёлт")):
        add(1, i, COLOURS[i]+" "+" ".join(stem+s for s in (
            "ой" if i == 2 else "ый", "ая", "ое", "ую", "ой", "ою", "ого", "ому",
            "ом", "ым", "ые", "ых", "ыми")))
    add(1, 2, "синий синяя синее синюю синей синею синего синему синем синим синие синих синими")
    for i, t in enumerate((
        "circle circles круг круга кругу круге кругом круги кругов кругам кругами кругах",
        "square squares квадрат квадрата квадрату квадрате квадратом квадраты квадратов квадратам квадратами квадратах",
        "triangle triangles треугольник треугольника треугольнику треугольнике треугольником треугольники "
        "треугольников треугольникам треугольниками треугольниках",
        "star stars звезда звезды звезду звезде звездой звездою звёзды звёзд звёздам звёздами звёздах",
    )):
        add(2, i, t)
    for i, t in enumerate(("север севера северу севере севером", "восток востока востоку востоке востоком",
                           "юг юга югу юге югом", "запад запада западу западе западом")):
        direction = WIND[i]
        add(2, i, f"{direction} {direction}ward {direction}wards {t}")
    return table


LEXICON = _lexicon()


@dataclass(frozen=True)
class Hit:
    start: int
    end: int
    role: int
    symbol: int


def find(text):
    if not isinstance(text, str) or len(text) > 16000:
        raise Refusal("Недопустимый размер текста")
    for t in TOKEN.finditer(text):
        entry = LEXICON.get(t.group().casefold().replace("ё", "е"))
        if entry is not None:
            yield Hit(t.start(), t.end(), *entry)


def extract(text: str) -> Bundle:
    tapes = ([], [], [])
    for t in find(text):
        tapes[t.role].append(t.symbol)
    return tuple(tuple(z) for z in tapes)


def _entry(theme, lang, size, tint, kind):
    if lang == "en":
        if theme == "tiles":
            return f"{COUNTS[size]} {COLOURS[tint]} {SHAPES[kind]}"
        return f"{COUNTS[size]} steps {WIND[kind]} in {COLOURS[tint]}"
    if theme == "tiles":
        count = "две" if size == 0 and kind == 3 else RU_COUNTS[size]
        color = RU_NOM[tint] if size < 3 and kind == 3 else RU_GEN[tint]
        return f"{count} {color} {RU_SHAPES[size == 3][kind]}"
    unit = "шагов" if size == 3 else "шага"
    return f"{RU_CASE[tint]} {RU_COUNTS[size]} {unit} на {RU_WIND[kind]}"


def _join(items, lang):
    return ", ".join(items[:-1]) + (" и " if lang == "ru" else " and ") + items[-1]


def render(tapes: Bundle, theme="tiles", lang="ru"):
    if theme not in ("tiles", "trail") or lang not in ("ru", "en"):
        raise Refusal("Неизвестный язык или тема")
    if len(tapes) != 3 or any(len(z) != N or any(not 0 <= t < 4 for t in z) for z in tapes):
        raise Refusal("Неверное число шагов или признаков")
    steps = [_entry(theme, lang, *row) for row in zip(*tapes)]
    a, b, c, d = [_join(steps[i:i+4], lang) for i in range(0, N, 4)]
    if theme == "tiles" and lang == "ru":
        text = (
            "Составьте узор для панно. В каждой строке выкладывайте фигуры группами слева направо. "
            f"В верхней строке выложите {a}. В следующей расположите {b}. "
            f"Под ними поместите {c}. В нижней строке выложите {d}. "
            "Каких фигур получилось больше всего, если считать каждую отдельно?"
        )
    elif theme == "tiles":
        text = (
            "Design a mosaic. In each row, lay out the groups of shapes from left to right. "
            f"Fill the top row with {a}. In the next row place {b}. "
            f"Below them arrange {c}. Finish the bottom row with {d}. "
            "Which shapes appear most often if you count each piece separately?"
        )
    elif lang == "ru":
        text = (
            "Начните в центре сетки. Чертите маршрут карандашом указанного цвета, шаг за шагом соединяя соседние точки. "
            f"Пройдите {a}. Затем пройдите {b}. "
            f"Дальше двигайтесь {c}. В конце пройдите {d}. "
            "Сколько шагов понадобится, чтобы вернуться к началу кратчайшим путём по сетке?"
        )
    else:
        text = (
            "Start at the centre of the grid. Trace the route in the colours indicated, moving between neighbouring points. "
            f"Go {a}. Next, move {b}. "
            f"Continue {c}. Finally, go {d}. "
            "How many steps would you need to get back to the start by the shortest route along the grid?"
        )
    if extract(text) != tuple(tuple(z) for z in tapes):
        raise Refusal("Самопроверка ролей не прошла")
    return text


def answer(tapes: Bundle, theme="tiles"):
    entries = tuple(zip(*tapes))
    if theme == "tiles":
        totals = Counter()
        for size, _, kind in entries:
            totals[kind] += size+2
        return dict(counts=[totals[k] for k in range(4)],
                    winners=[k for k in range(4) if totals[k] == max(totals.values())])
    if theme == "trail":
        x = sum((size+2)*DELTAS[d][0] for size, _, d in entries)
        y = sum((size+2)*DELTAS[d][1] for size, _, d in entries)
        return dict(east=x, north=y, shortest=abs(x)+abs(y))
    raise Refusal("Неизвестная тема")


def issue(book: Book, raw: bytes | None, theme="tiles", lang="ru"):
    text = render(book.write(raw), theme, lang)
    if book.read(extract(text)) != raw:
        raise Refusal("Самопроверка записи не прошла")
    return text
