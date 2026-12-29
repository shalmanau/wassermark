"""Stateless marking of an existing Russian paragraph in the private demo."""
from __future__ import annotations

import hashlib
import re

from .live_events import pack_payload, payload_fields
from .live_mark import MarkError
from .prose_variants import collect

LEVEL = .001
EXAMPLE = (
    "В 1978 году Мария родилась в семье учителей. С детства она увлекалась фотографией. "
    "В школьные годы Мария участвовала в организации выставок в местном музее. "
    "В 1995 году она переехала в город и поступила в институт. Во время учёбы Мария "
    "работала в редакции газеты. После окончания института она вернулась домой и "
    "начала работать в музее. Через два года она опубликовала в журнале очерк "
    "об истории старого вокзала. В 2004 году Мария вместе с коллегами открыла "
    "выставку архивных фотографий. Позже она начала преподавать историю в школе. "
    "Каждый год она участвовала в конференции краеведов. В последние годы Мария "
    "собирала воспоминания жителей о том, как менялась привокзальная площадь."
)


def _check(source):
    if not source.strip():
        raise MarkError("Вставьте свой текст или загрузите пример.")
    if len(source) > 24_000 or re.search(r"[\ud800-\udfff\x00]", source):
        raise MarkError("Вставьте до 24 000 символов обычного текста.")


def _payload(fmt, value):
    raw = pack_payload(fmt, value)
    # A number has no fixed width. Use HEX or binary for exact padded bytes.
    if fmt == "decimal":
        raw = raw.lstrip(b"\0") or b"\0"
    return raw


def _explain(info):
    if not info["slots"]:
        return ("Пока нет подходящих формулировок. Добавьте ещё один абзац "
                "по теме или задайте свои варианты фраз.")
    if not info["marker"]:
        return ("Для уверенной проверки метки пока мало вариантов. "
                "Попробуйте добавить ещё один абзац по теме.")
    if not (info["max_bytes"] or info["latin"] or info["russian"]):
        return "Пока помещается только метка. Для сообщения добавьте ещё один абзац."
    return "Для этого сообщения мало вариантов. Сократите его или добавьте ещё один абзац."


def _adjustments(original, result):
    before, after = collect(original), collect(result)
    if len(before) != len(after):
        raise MarkError("После правки изменился разбор текста. Исходник сохранён.")
    return [{"from": original[a.start:a.end], "to": result[b.start:b.end]}
            for a, b in zip(before, after, strict=True) if a.current != b.current]


class Paragraph:
    """The detector only consumes the displayed text and a dedicated local key."""
    def __init__(self, base_key):
        from .prose_codec import ProseCodec
        key = hashlib.blake2b(b"wassermark/paragraph/v1", key=base_key, digest_size=32).digest()
        self.codec = ProseCodec(key, alpha=LEVEL)

    def estimate(self, source, fmt, value):
        _check(source)
        cap = self.codec.capacity(source)
        info = {name: cap[name] for name in (
            "slots", "bits", "max_bytes", "latin", "russian", "marker")}
        if fmt != "only" and not value:
            return dict(info, fits=None, note=_explain(info) if not info["marker"] else "")
        raw = _payload(fmt, value)
        fits = self.codec.can_embed(source, raw)
        return dict(info, fits=fits, note="" if fits else _explain(info))

    def encode(self, source, fmt, value):
        _check(source)
        raw = _payload(fmt, value)
        if not self.codec.can_embed(source, raw):
            raise MarkError(_explain(self.codec.capacity(source)))
        answer = self.codec.write(source, raw)
        text = answer["text"]
        if len(text) > 24_000:
            raise MarkError("После замены текст длиннее 24 000 символов. Сократите исходник.")
        if re.findall(r"\d+", text) != re.findall(r"\d+", source):
            raise MarkError("Изменились числа в исходнике. Запись отменена.")
        proof = self.codec.read(text)
        if not proof["detected"] or proof["hex"] != payload_fields(raw)["hex"]:
            raise MarkError("Не удалось прочитать все данные после правок. Запись отменена.")
        return dict(proof, channel="prose", text=text, changes=_adjustments(source, text))

    def detect(self, text):
        _check(text)
        return dict(self.codec.read(text), channel="prose", profile="prose")

    def cost(self, text):
        _check(text)
        return self.codec.cost(text)
