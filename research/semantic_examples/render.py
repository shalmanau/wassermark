"""Independent realization of exact scripted changes. Not used by the detector."""
from __future__ import annotations

from decimal import Decimal

from .worlds import DOMAINS

_ALTERNATIVE = (
    (("3.6", "km/h"), ("1000", "ms"), (".001", "kilometers")),
    (("60", "liters per hour"), ("60", "seconds"), (".001", "m³")),
    ((".001", "kilowatts"), ("60", "minutes"), (".001", "kilowatt-hours")),
    (("100", "centimeters"), ("100", "cm"), (".0001", "hectares")),
    (("100", "cents"), ("1", "attendees"), ("100", "cents")),
    ((".001", "kilograms"), ("1", "loaves"), (".001", "kg")),
)
_RUSSIAN = (
    ("м/с", "с", "м"), ("л/мин", "мин", "л"), ("Вт", "ч", "Вт·ч"),
    ("м", "м", "м²"), ("долл.", "билет", "долл."), ("г", "буханка", "г")
)
_VARIANTS = {"digits", "words", "units", "russian"}


def plural(n: int, forms: tuple[str, str, str]) -> str:
    end = n % 10
    idx = 2 if 11 <= n % 100 <= 14 else 0 if end == 1 else 1 if 2 <= end <= 4 else 2
    return forms[idx]


def numeric(value: int, multiplier: str) -> str:
    text = format(Decimal(value) * Decimal(multiplier), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def labels(domain: int, index: int, variant: str) -> tuple[str, str, str]:
    if variant not in _VARIANTS:
        raise ValueError(variant)
    spec = DOMAINS[domain]
    values = spec.values(index)
    names = list(spec.display)
    if domain == 2 and values[1] == 1:
        names[1] = "hour"
    if variant == "units":
        return tuple(f"{numeric(v, f)} {u}" for v, (f, u) in zip(values, _ALTERNATIVE[domain]))
    if variant == "russian":
        names = list(_RUSSIAN[domain])
        if domain == 4:
            names[1] = plural(values[1], ("билет", "билета", "билетов"))
        if domain == 5:
            names[1] = plural(values[1], ("буханка", "буханки", "буханок"))
    if variant == "words":
        from num2words import num2words
        converter = num2words
        if domain in (0, 1, 2):
            names[0] = ("meters per second", "liters per minute", "watts")[domain]
        if domain == 2:
            names[2] = "watt-hours"
    else:
        converter = str
    return tuple(f"{converter(v)} {u}" for v, u in zip(values, names))


def paragraph(domain: int, index: int, variant: str = "digits", drop: int | None = None) -> str:
    """Deletions replace one reference with an indefinite expression."""
    if drop is not None and (drop not in (0, 1, 2) or variant != "digits"):
        raise ValueError("deletion requires the digit form and an existing role")
    a, b, c = labels(domain, index, variant)
    if variant == "russian":
        return (
            f"Пусть поезд идёт со скоростью {a} без разгона и торможения. За {b} он пройдёт {c}, поскольку на каждом равном промежутке времени проезжает одинаковый путь.",
            f"Если насос подаёт воду в бак с постоянным расходом {a}, то за {b} в бак поступит {c}. Объём растёт равномерно, пока насос включён.",
            f"При постоянной мощности {a} за {b} работы прибор израсходует {c} энергии. При удвоении времени расход тоже удвоится.",
            f"Прямоугольный участок имеет ширину {a} и длину {b}. Перемножив стороны, получим площадь {c}.",
            f"Пусть вход стоит {a}. Касса продала {b} без скидок и сборов, поэтому выручка составила {c}.",
            f"На одну буханку пекарь берёт {a} муки. Если на заказ потребуется {b}, по тому же рецепту уйдёт {c} муки.",
        )[domain].replace("долл.", "USD")
    if drop is not None:
        alternatives = (
            ("a steady speed", "a fixed interval", "some distance"),
            ("a steady flow rate", "a set period", "some water"),
            ("a fixed power level", "a set time", "some energy"),
            ("some positive value", "some positive value", "the product of those lengths"),
            ("a fixed price", "a batch of tickets", "the price times the number sold"),
            ("a fixed amount", "a batch of identical loaves", "the amount per loaf times the batch size"),
        )
        vals = [a, b, c]
        vals[drop] = alternatives[domain][drop]
        a, b, c = vals
    return (
        f"A train cruising at {a} for {b} covers {c}. At constant speed, the distance grows in proportion to travel time.",
        f"A pump operating at {a} for {b} delivers {c} to a tank. Equal periods of operation add equal volumes of water.",
        f"A device drawing {a} for {b} consumes {c}. At constant power, doubling the operating time doubles the energy used.",
        f"A rectangular plot has a width of {a} and a length of {b}. Its area is {c}, since each strip spans the full width.",
        f"If each ticket costs {a} and {'the event draws' if variant == 'units' else 'the box office sells'} {b}, the gross revenue is {c}. There are no discounts or extra fees.",
        f"The baker uses {a} of flour per loaf. Making {b} takes {c} of flour because the recipe scales with the batch size.",
    )[domain]
