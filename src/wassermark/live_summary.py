"""One stateless request per summary operation. No messages are cached."""
from __future__ import annotations

from typing import Literal
import numpy as np
from pydantic import Field

from . import abstract_blind, abstract_dense, abstract_search, abstract_drop
from .abstract_code import book, read, split
from .live_mark import MarkError
from .live_tools import Params


class Summary(Params):
    source: str = Field(max_length=28000)
    text: str = Field(max_length=28000)
    value: str = Field(max_length=20, pattern=r"^[0-9]*$")
    bits: Literal[4,8,16,32,64]
    dense: bool = Field(default=False, strict=True)
    retelling: bool = Field(default=False, strict=True)
    blind: bool = Field(default=False, strict=True)


def process(data: Summary, encoder):
    source, parts = split(data.source), split(data.text)
    writing = bool(data.value)
    if writing == bool(parts) or (data.blind and not writing and source):
        raise MarkError('Для записи укажите число, для чтения — только конспект и параметры.')
    if data.dense and data.blind and data.bits == 4 and not data.retelling:
        if writing and not 5 <= len(source) <= 40:
            raise MarkError("Для этой записи нужны 5–40 предложений.")
    elif data.dense or data.retelling:
        if data.blind or data.bits != 8 or (data.retelling and (writing or data.dense)):
            raise MarkError('Для этого способа нужен исходник и ширина 8 бит.')
    if data.blind and data.bits > 8:
        raise MarkError('Без исходной статьи доступны 4 или 8 бит.')
    if not writing and not 2 <= len(parts) <= 48:
        raise MarkError('Для чтения нужны от 2 до 48 предложений конспекта.')
    if any(len(s)>1800 for s in source+parts):
        raise MarkError('Слишком длинное предложение. Проверьте разделители.')
    memo = {}

    def vectors(sentences):
        for s in sentences:
            if s not in memo:
                memo[s] = encoder.encode(s)
        return np.stack([memo[s] for s in sentences])

    try:
        if data.retelling:
            hit = abstract_search.search(source,parts,vectors)
            return dict(text=data.text,value=str(hit['both']),bits=8,capacity=8,
                        n=len(source),k=len(parts),corrected=False)
        if data.dense and not data.blind:
            table = abstract_dense.codebook(source)
            if writing:
                if int(data.value) > 255:
                    raise MarkError('Нужно число от 0 до 255.')
                parts = split(' '.join(source[i] for i in table[int(data.value)]))
            value = abstract_dense.read(table,vectors(parts) @ vectors(source).T)
            if writing and value != int(data.value):
                raise MarkError('Не удалось однозначно записать число в этой статье.')
            return dict(text=' '.join(parts),value=str(value),bits=8,capacity=8,
                        n=len(source),k=len(parts),corrected=False)
        if writing or not data.blind:
            code = book(len(source))
            if not data.blind:
                code.check(data.bits)
            if writing and int(data.value) >= 1 << data.bits:
                raise MarkError('Число не помещается в выбранную ширину.')
            ref = vectors(source)
            if writing:
                if data.blind and data.dense:
                    ids = abstract_drop.encode(source,ref,int(data.value))
                elif data.blind:
                    ids = abstract_blind.encode(ref,int(data.value),data.bits,code.k)
                else:
                    ids = code.select(ref,int(data.value),data.bits)
                parts = split(' '.join(source[i] for i in ids))
        obs = vectors(parts)
        if data.blind:
            value = abstract_blind.decode(obs,data.bits)
            corrected = False
        else:
            hit = read(code,obs@ref.T,data.bits)
            value, corrected = hit.value, hit.corrected
        if writing and value != int(data.value):
            raise MarkError('Проверка записи не прошла. Попробуйте меньшую нагрузку или режим с исходником.')
        return dict(text=' '.join(parts),value=str(value),bits=data.bits,
                    capacity=None if data.blind else code.capacity,n=len(source),
                    k=len(parts),corrected=corrected)
    except ValueError as exc:
        raise MarkError(str(exc)) from exc
