"""Live adapter for the installed CLI's R10c text profiles.

One fixed reader sees only the submitted string. No prompt, original text,
payload length or key search is used at the receiving end.
"""
from __future__ import annotations

from copy import copy
import json
import re

import numpy as np

from . import entities, paired_examples
from .combined import LIMIT, allocate, write_order
from .daylight_reader import reserve_request
from .exercise_reader import CompleteExerciseReader, ExerciseKey, complete_request
from .live_events import payload_fields
from .live_mark import MarkError
from .prose_payload import ProseResult
from .relation_payload import mentions
from .relation_picnic import public_search, recode
from .text_cli import example
from .word_payload import Pair


_DOMAINS = {domain.name: i for i, domain in enumerate(paired_examples.DOMAINS)}
_RULE = {
    **{name: "examples" for name in _DOMAINS},
    "story": "entities", "grammar": "grammar", "daylight": "daylight",
    "events": "events", "picnic": "game", "concert": "game",
    "order": "order", "edit": "editorial",
}
_WIDE = {"events", "picnic", "concert", "edit"}
_MAX_TEXT = 24_000
_MAX_PARTS = 512
_WORD = re.compile(r"[^\W\d_]+")
_STORIES = (
    frozenset("таблицу заказов столбец остальные получателей сортировке перемещать строки целиком".split()),
    frozenset("sorting product column purchase wrong customer entire rows together intact".split()),
)
_CHOICE = re.compile(r"\[([^\[\]|\r\n]+)\|([^\[\]|\r\n]+)\]([,.!?;:…]*)")
_SYNTAX = 'Запишите варианты как «[лево|право]» без вложенных скобок, по одному предложению в строке.'


def edit_example() -> str:
    """An editable, self-contained version of the SKY example plus an observation."""
    return """[В ясный день|В безоблачный день] [небо над нами|небо над головой] [кажется голубым,|выглядит голубым,] [а на закате|а под вечер] [у горизонта|вблизи горизонта] [мы часто видим|нередко можно увидеть] [оранжевые и красные оттенки.|красные и оранжевые тона.]
[Оба явления|И тот и другой эффект] [можно объяснить|удаётся объяснить] [тем, как|тем, каким образом] [воздух рассеивает|в атмосфере рассеивается] [солнечный свет.|свет Солнца.]
[Чтобы разобраться в этом,|Для начала] [представим,|вообразим,] [что мы|что мы сейчас] [смотрим|глядим] [на небо|на участок неба] [в стороне от Солнца.|далеко от солнечного диска.]
[Как в таком случае|Как же тогда] [солнечный свет|свет от Солнца] [достигает наших глаз?|попадает к нам в глаза?]
[На пути|По дороге] [сквозь атмосферу|через слой воздуха] [световая волна|волна света] заставляет [электрические заряды|заряженные частицы] [в молекулах воздуха|внутри молекул газа] [совершать колебания.|колебаться.]
[При этом|В результате] [молекулы|эти молекулы] [излучают свет|испускают световые волны] [в разных направлениях.|в разные стороны.]
[Часть|Небольшая доля] [этого рассеянного света|рассеянного излучения] [как раз|в итоге] [попадает в глаз|достигает глаза] [наблюдателя.|человека на земле.]
[Теперь|Дальше] [важно учесть,|стоит вспомнить,] [что белый свет|что привычный нам белый свет] [состоит из волн|представляет собой смесь волн] [разной длины.|различной длины.]
[В синей части спектра|В синей области спектра] [длина волны|длина световой волны] [меньше,|заметно меньше,] [чем в красной.|чем в красной части.]
[Молекулы азота и кислорода|Молекулы кислорода и азота] [намного меньше|во много раз меньше] [длины волны видимого света.|длины световой волны во всём видимом диапазоне.]
[В таких условиях|В этом случае] [интенсивность рассеяния|интенсивность рассеянного света] [при прочих равных|при одинаковых прочих условиях] [приблизительно|в хорошем приближении] обратно пропорциональна [четвёртой степени длины волны.|длине волны в четвёртой степени.]
[Например,|Так,] [свет с длиной волны|излучение с длиной волны] 450 нанометров рассеивается [примерно в четыре раза|приблизительно вчетверо] [сильнее,|интенсивнее,] [чем свет с длиной волны|чем излучение с длиной волны] 650 нанометров.
[Поэтому в свете,|В результате в свете,] [который приходит|который попадает к нам] [со стороны неба,|от небосвода,] [доля коротких волн|доля коротковолнового излучения] [особенно велика.|оказывается большой.]
[Фиолетовый свет|Свет в фиолетовой части спектра] [рассеивается ещё сильнее,|рассеивается ещё интенсивнее,] [но наши глаза|однако наши глаза] [менее чувствительны к нему,|гораздо менее чувствительны к нему,] [чем к синему.|чем к синему свету.]
[Кроме того,|К тому же] [у поверхности Земли|у земной поверхности] [до наших глаз доходит|в глаза попадает] [меньше фиолетового света,|меньше света из фиолетовой части спектра,] [чем синего.|чем света из синей части.]
[А что|Что же] [меняется|происходит] [на закате?|во время захода Солнца?]
[Когда Солнце|Когда солнечный диск] [находится низко|стоит низко] [над горизонтом,|над линией горизонта,] [его лучи|прямые лучи] [проходят через|пересекают] [гораздо более толстый слой воздуха.|более протяжённый слой атмосферы.]
[Пока свет проходит этот путь,|По пути] [значительная часть|большая доля] [синего света|коротковолнового излучения] [успевает рассеяться|рассеивается] [в стороны.|в других направлениях.]
[В прямом солнечном свете|В свете, дошедшем до нас по прямой,] [остаётся|оказывается] [относительно больше|сравнительно больше] [длинных волн.|длинноволнового излучения.]
[По этой причине|Именно поэтому] [само Солнце|солнечный диск] [у горизонта|около горизонта] [может казаться|часто кажется] [оранжевым или красным.|красным или оранжевым.]
[Точный оттенок|Конкретный цвет] [зависит ещё и от того,|зависит также от того,] [сколько в воздухе|как много в атмосфере] [пыли и мельчайших капель воды.|мельчайших капелек воды и пыли.]
[Разницу оттенков|Различие в цвете] [можно заметить|легко увидеть] [даже без приборов.|невооружённым глазом.]
[В ясную погоду|В безоблачный день] [встаньте|расположитесь] [спиной к Солнцу|так, чтобы Солнце было за спиной] и [выберите|найдите] [участок неба|небольшой участок неба] [у горизонта.|над линией горизонта.]
[Теперь|Затем] [сравните|сопоставьте] [этот оттенок|цвет этого участка] [с цветом неба|с оттенком неба] [над головой.|в зените.]
[Близ горизонта|У горизонта] [голубой цвет|синий цвет] [часто|нередко] [выглядит|кажется] [более бледным.|менее насыщенным.]
[Такое наблюдение|Этот опыт] [показывает,|помогает увидеть,] [как|насколько] [меняется|различается] [цвет неба|окраска небосвода] [в зависимости от направления взгляда.|при смене направления взгляда.]"""


def _text(text):
    if not isinstance(text, str) or not text.strip() or len(text) > _MAX_TEXT:
        raise MarkError("Нужен непустой текст длиной до 24 000 символов.")
    # JSON may contain a lone surrogate even when its transport was valid UTF-8.
    if re.search(r"[\ud800-\udfff]", text):
        raise MarkError("В тексте есть повреждённые символы.")


def _check_work(text):
    """Bound nearest-neighbour searches for both picture-game vocabularies."""
    _text(text)
    # Event pricing and correction have fixed caps. Relation extraction can
    # compare every animal with every detail in an unpunctuated clause.
    if len(text) > 1024:
        for version in (text, recode(text)):
            if sum(len(a)*len(d) for a,d in mentions(version)) > 50_000:
                raise MarkError("Слишком много связей в одной задаче. Проверьте её по частям.")


def _fragment(s):
    # Validate again after JSON decoding, which can introduce line breaks
    # or unpaired surrogates that were not present in the input string.
    return (isinstance(s, str) and bool(s.strip()) and s.splitlines() == [s]
            and not re.search(r"[\x00\ud800-\udfff]", s))


def _pair(left, right, punctuation=""):
    if not _fragment(left) or not _fragment(right):
        raise MarkError(_SYNTAX)
    return Pair(left.strip()+punctuation, right.strip()+punctuation)


def _marked_row(line):
    row = []
    pos = 0
    for match in _CHOICE.finditer(line):
        fixed = line[pos:match.start()]
        if any(c in fixed for c in "[]|"):
            raise MarkError(_SYNTAX)
        if fixed.strip():
            row.append(fixed.strip())
        if ((match.start() and not line[match.start()-1].isspace())
                or (match.end() < len(line) and not line[match.end()].isspace())):
            raise MarkError("Отделите скобки от соседних слов пробелами.")
        row.append(_pair(*match.groups()))
        pos = match.end()
    tail = line[pos:].strip()
    if any(c in tail for c in "[]|"):
        raise MarkError(_SYNTAX)
    if tail:
        row.append(tail)
    return row


def _json_rows(source):
    try:
        table = json.loads(source)
    except (ValueError, RecursionError):
        raise MarkError("Не удалось прочитать массив предложений JSON.") from None
    if not isinstance(table, list):
        raise MarkError(_SYNTAX)
    rows = []
    for row in table:
        if not isinstance(row, list) or not row:
            raise MarkError(_SYNTAX)
        parts = []
        for cell in row:
            if _fragment(cell):
                parts.append(cell)
            elif isinstance(cell, list) and len(cell) == 2:
                parts.append(_pair(*cell))
            else:
                raise MarkError(_SYNTAX)
        rows.append(parts)
    return rows


def _parts(source):
    _text(source)
    if re.match(r"\s*\[\s*\[", source):
        rows = _json_rows(source)
    else:
        rows = [_marked_row(s.strip()) for s in source.splitlines() if s.strip()]
    if not 1 <= len(rows) <= 32 or sum(map(len, rows)) > _MAX_PARTS:
        raise MarkError("Допустимо до 32 предложений и 512 фрагментов вместе с вариантами.")
    if not any(isinstance(c, Pair) for row in rows for c in row):
        raise MarkError(_SYNTAX)
    return rows


class _NoProse:
    @staticmethod
    def detect(text, *, alpha):
        return ProseResult(False, 0, None, 1., "outside")


def _fields(result, alpha):
    raw = None
    if result.detected and result.bits:
        raw = result.value.to_bytes(result.bits // 8, "big")
    return dict(channel="studio", detected=result.detected, nominal=alpha,
                p=result.p, rule="+".join(result.channels), rules=list(result.channels),
                reason=result.reason, **payload_fields(raw))


class Studio:
    """One reader per chosen key. The public example key is never a fallback."""

    def __init__(self, tokenizer, key: ExerciseKey, *, demo=False):
        self._key = key
        self._demo = demo
        self._reader = CompleteExerciseReader(tokenizer, key, fast_scores=True)
        # Keep the actual R10c pricing and priorities. A separate shallow copy
        # can skip the expensive prose branch without changing live requests.
        self._structure = copy(self._reader)
        self._structure.prose = _NoProse()

    @staticmethod
    def matches(text):
        """Public auto-routing hints. Ordinary prose and free lists stay eligible."""
        _check_work(text)
        for choose in (complete_request, reserve_request):
            request = choose(text)
            if request is not None:
                return bool(request[1])
        if public_search(text, alpha=LIMIT).cost > 0:
            return True
        terms = set(_WORD.findall(entities.normalize(text)))
        if any(len(frame - terms) <= 1 for frame in _STORIES):
            return sum(min(2, len(ids)) for ids in entities.extract(text)) >= 4
        tables = paired_examples.possible(paired_examples.facts_from(text))
        return allocate(tables, 0, 0.).examples > 0

    def detect(self, text, alpha=.001):
        _check_work(text)
        if alpha not in (.001, .01):
            raise MarkError("Выберите порог 0,1% или 1%.")
        return _fields(self._reader.detect(text, alpha=alpha), alpha)

    def structural(self, text, alpha=.001):
        """Price the structured tests before any legacy fallback, even on a miss.

        The price covers the entire family on this input. The nested grammar
        test can only spend up to the requested level. With no structured test
        the caller may use the entire original legacy budget.
        """
        _check_work(text)
        if alpha not in (.001, .01):
            raise MarkError("Выберите порог 0,1% или 1%.")
        scores = self._structure.evaluate(text)
        cost = min(alpha, scores.costs.total)
        if not cost:
            return None
        return dict(cost=cost, **_fields(scores.decide(alpha), alpha))

    def _render(self, profile, raw, lang, source):
        bits = 8 * len(raw or b"")
        value = int.from_bytes(raw, "big") if raw is not None else None
        r = self._reader
        if profile in _DOMAINS:
            i = _DOMAINS[profile]
            steps = paired_examples.select(i, self._key.examples, bits, value)
            return example(paired_examples.DOMAINS[i], lang, steps)
        if profile == "grammar":
            rng = np.random.default_rng([634963, 2039, bits, value or 0]) if self._demo else None
            try:
                text = r.grammar.write(bits, value, lang=lang, rng=rng)
            except RuntimeError as err:
                raise MarkError("Не удалось подобрать согласованные варианты упражнения.") from err
            if text is None:
                raise MarkError("Для этого сообщения нет согласованной фразы. Выберите другой вид задания.")
            return text
        if profile == "story":
            return entities.story(entities.select(self._key.entities, bits, value), lang)
        if profile == "daylight":
            return r.cities.write(bits, value, lang=lang)
        if profile == "events":
            return r.events.write(raw, lang=lang)
        if profile in ("concert", "picnic"):
            return r.game.encode(raw, animals=8 if bits <= 32 else 10, theme=profile)
        if profile == "order":
            _text(source)
            rows = [s.strip() for s in source.splitlines() if s.strip()]
            if not (13 if bits == 16 else 10) <= len(rows) <= 24:
                raise MarkError("Нужны 10–24 разные строки без нумерации. Для 16 бит нужно от 13 строк.")
            try:
                return "\n".join(write_order(self._key, rows, bits=bits, value=value))
            except ValueError:
                raise MarkError("Каждая строка должна содержать слова и отличаться ими от остальных.") from None
        parts = _parts(source)
        try:
            made = r.editorial.encode(parts, raw)
        except (ValueError, ArithmeticError):
            raise MarkError("Проверьте границы предложений. В каждой строке нужна одна фраза с конечным знаком.") from None
        if made is None:
            width = r.editorial.center(raw)[1]
            required = (width + 7) // 8
            raise MarkError(
                f"Вариантов недостаточно. Для этой длины нужно хотя бы {required} предложений. "
                f"Добавьте пары взаимозаменяемых фраз, ориентир — {width} независимых пар или больше."
            )
        return made.text

    def create(self, profile, raw: bytes | None, *, lang="ru", source=""):
        if not isinstance(profile, str) or profile not in _RULE:
            raise MarkError("Выберите доступный вид задания.")
        if raw is not None and (not isinstance(raw, bytes) or not 1 <= len(raw) <= 8):
            raise MarkError("Допустимы только метка или сообщение от 1 до 8 байтов.")
        if profile not in _WIDE and len(raw or b"") > 2:
            raise MarkError("Это задание поддерживает не больше 2 байтов.")
        if not self._reader.complete and (profile in _DOMAINS or profile in ("order", "edit")):
            raise MarkError("Для общей проверки этого режима нужен словарь Qwen3.")
        if profile in ("picnic", "concert") and lang != "en":
            raise MarkError("Задания с картинками доступны на английском языке.")
        if lang not in ("ru", "en") and not (profile == "daylight" and lang == "de"):
            raise MarkError("Этот язык недоступен для выбранного задания.")
        if profile not in ("edit", "order") and source:
            raise MarkError("Собственный текст доступен для фраз и списка.")
        text = self._render(profile, raw, lang, source)
        result = self.detect(text)
        if (not result["detected"] or _RULE[profile] not in result["rules"]
                or result["bits"] != 8 * len(raw or b"")
                or result["hex"] != (raw.hex() if raw is not None else None)):
            raise MarkError("Детектор не подтвердил точную передачу. Измените пример или выберите другое задание.")
        return dict(text=text, **result)
