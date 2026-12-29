"""Local OPUS-MT exercise. Keep line breaks and list labels outside the model.

The caller supplies the translators already used by LiveDiffusion and owns
the inference lock. No payload, source language detector or key is involved.
"""
from __future__ import annotations

import re
import time

from .live_mark import MarkError

_CHARACTERS = 24_000
_PARTS = 128
_SOURCE = 256
_TOTAL = 3_072
_TARGET = 384
_BATCH = 8
_SECONDS = 45

_LABEL = re.compile(r"^\s*(?:[-–—•*+▪◦‣]|\d{1,3}[).:]|\(\d{1,3}\))\s+")
_END = re.compile(r"""(?<![.?!…])[.?!…]+["'’”»\])]*(?=\s|$)""")
_ABBREVIATION = re.compile(r"(?i)\b(?:e\.g|i\.e|mr|mrs|ms|dr|prof|г|ул|[а-яёa-z])\.$")


def _spans(text):
    """Character offsets leave separators and non-verbal lines unchanged."""
    offset = 0
    for line in text.splitlines(keepends=True):
        prefix = _LABEL.match(line)
        start = prefix.end() if prefix else 0
        cuts = [m.end() for m in _END.finditer(line, start)
                if not _ABBREVIATION.search(line[max(start, m.start()-8):m.start()+1])]
        for end in (*cuts, len(line)):
            part = line[start:end]
            body = part.strip()
            if any(c.isalpha() for c in body):
                left = offset + start + len(part) - len(part.lstrip())
                yield left, left + len(body)
            start = end
        offset += len(line)


class _Deadline:
    """Checked before batches, on every decoder step and before returning."""

    def __init__(self):
        self.end = time.monotonic() + _SECONDS

    def __call__(self, input_ids=None, scores=None, **kwargs):
        if time.monotonic() >= self.end:
            raise MarkError("Время перевода истекло. Попробуйте меньший фрагмент.")
        return False


def _run(mt, parts, deadline):
    import torch
    from transformers import StoppingCriteriaList

    deadline()
    tok = mt.tokenizer
    encoded = tok(parts, truncation=False, verbose=False)["input_ids"]
    if len(encoded) != len(parts):
        raise MarkError("Переводчик получил неполный набор предложений.")
    if any(len(ids) > _SOURCE for ids in encoded):
        raise MarkError("Одно предложение длиннее 256 токенов. Разделите его на части.")
    if sum(map(len, encoded)) > _TOTAL:
        raise MarkError("Слишком много текста для одного перевода. Разделите его на части.")
    order = sorted(range(len(parts)), key=lambda i: len(encoded[i]))
    result = [""] * len(parts)
    with torch.inference_mode():
        for start in range(0, len(order), _BATCH):
            deadline()
            group = order[start:start + _BATCH]
            batch = tok.pad({"input_ids": [encoded[i] for i in group]},
                            padding=True, return_tensors="pt")
            # Marian normally forces EOS at the length limit. Disable that,
            # reserve a sentinel position and require genuine completion.
            out = mt.net.generate(
                **batch, do_sample=False, num_beams=1, max_new_tokens=_TARGET + 1,
                forced_eos_token_id=None, stopping_criteria=StoppingCriteriaList([deadline]),
            )
            deadline()
            ids = out.tolist()
            if len(ids) != len(group) or any(tok.eos_token_id not in row[1:_TARGET + 1] for row in ids):
                raise MarkError("Перевод не завершён. Разделите длинные предложения на части.")
            decoded = tok.batch_decode(ids, skip_special_tokens=True)
            if len(decoded) != len(group):
                raise MarkError("Переводчик вернул не все фрагменты.")
            for i, line in zip(group, decoded, strict=True):
                result[i] = " ".join(line.splitlines()).strip()
                if not result[i]:
                    raise MarkError("Один из фрагментов не удалось перевести. Проверьте текст.")
    return result


def translate(model, text, target) -> str:
    """Use the local ru-en or en-ru weights. Return all segments or raise MarkError."""
    if not isinstance(text, str) or not text.strip():
        raise MarkError("Введите текст для перевода.")
    if len(text) > _CHARACTERS:
        raise MarkError("Для перевода выберите текст до 24 000 символов.")
    if target not in ("ru", "en"):
        raise MarkError("Выберите русский или английский язык перевода.")
    mt = getattr(model, "to_" + target, None)
    if mt is None:
        raise MarkError("Локальная модель перевода недоступна.")
    deadline = _Deadline()
    spans = list(_spans(text))
    if not spans:
        raise MarkError("Для перевода нужны слова.")
    if len(spans) > _PARTS:
        raise MarkError("За один раз можно перевести до 128 предложений или строк.")
    try:
        translated = _run(mt, [text[i:j] for i,j in spans], deadline)
    except MarkError:
        raise
    except (ValueError, RuntimeError, TypeError, IndexError):
        raise MarkError("Локальный перевод не завершён. Проверьте текст и попробуйте ещё раз.") from None
    pieces, pos = [], 0
    for (i, j), converted in zip(spans, translated, strict=True):
        pieces.extend((text[pos:i], converted))
        pos = j
    pieces.append(text[pos:])
    output = "".join(pieces)
    if len(output) > _CHARACTERS:
        raise MarkError("Перевод длиннее 24 000 символов. Переведите текст по частям.")
    deadline()
    return output
