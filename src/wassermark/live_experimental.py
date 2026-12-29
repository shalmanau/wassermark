"""One preselected experimental reader for the live prose studio.

Use the same 32-byte prose key as R10c. The level is for a fixed text and
an independent key, and for the selected profile only. Trying several
profiles and keeping a hit does not preserve that level. In Russian Fast
answers the writer runs in the final translation decoder.
"""
from __future__ import annotations

import math

from scipy.special import gammaincc

from .live_mark import MarkError
from .prose_generate import ProseWriter
from .prose_payload import ProsePayload
from .score_powers import PowerLaw
from .walsh_clock import WEIGHTS, Decoding, decide, scores
from .walsh_local import cell
from .word_heads import Certificate, HeadReader
from .word_track_race import TrackRace
from .word_tracks import TrackReader
from .wordcode import MIN_WORDS, words


class _BoundaryPayload(ProsePayload):
    """S38-H. Keep full addresses, restrict only the two payload scores.

    This is the deployment counterpart of research/payload_boundary/boundary.py.
    The presence score uses the entire normalized text just as in S5-L0.
    """

    def candidates(self, text: str):
        terms = words(text)
        if len(terms) < MIN_WORDS:
            return {b: Decoding(0, 1., 1, 0, 0) for b in (0, 8, 16)}
        enc = self.local.tok.encode(" ".join(terms), add_special_tokens=False)
        ids = enc.ids
        addresses = self.local.addresses(ids)
        # In Qwen's byte alphabet Ġ represents the preceding ASCII space.
        # Computing occurrences *after* filtering would change writer addresses.
        selected = {
            cell(a, i): 1 for a, i, token in zip(addresses, ids, enc.tokens, strict=True)
            if token.startswith("Ġ")
        }
        h = len(selected)
        if h != len(terms) - 1 or enc.tokens[0].startswith("Ġ"):
            raise MarkError("Нарушена токенизация границ слов Qwen.")
        total = -math.fsum(math.log1p(-self.local.uniform(a, i))
                           for a, i in zip(addresses, ids, strict=True))
        n = len(ids)
        result = {0: Decoding(0, float(gammaincc(n, total)), 1, n, n)}
        for bits, encoder in self.encoders.items():
            values = scores(*encoder.tables(selected), bits)
            result[bits] = decide(values, units=h, types=h, count_words=len(terms),
                                  score_law=self.score_law)
        return result


def _certificate(c: Certificate, alpha: float) -> dict:
    return dict(clean=c.clean, substitution=c.substitution, insertion=c.insertion,
                deletion=c.deletion, worst=c.worst, certified=c.worst <= alpha)


def _check_profile(profile):
    if profile not in ("rim", "local", "heads"):
        raise MarkError("Выберите способ чтения метки.")


class Experimental:
    """Blind detection without the prompt, generation state or intended payload."""

    def __init__(self, tok, key: bytes):
        self._tok = tok
        self._key = key
        # Both certificate readers check the pinned Qwen3 tokenizer. Keep the
        # expensive vocabulary validation outside individual generation calls.
        self.rim = TrackReader(TrackRace(tok, key), mode="rim1", scale=3)
        law = PowerLaw(WEIGHTS)
        self.local = ProsePayload(tok, key, score_law=law)
        self.heads = _BoundaryPayload(tok, key, score_law=law)
        self._s32 = HeadReader(self.local.local)

    def writer(self, profile: str, bits: int, value: int | None):
        """Pass the return value as race with bit=None (AR) or number=None (Fast)."""
        _check_profile(profile)
        if type(bits) is not int or bits not in (0, 8, 16):
            raise MarkError("Укажите 0, 8 или 16 бит.")
        if profile == "rim" and bits:
            raise MarkError("Режим rim поддерживает только метку без сообщения.")
        if not bits and value is not None:
            raise MarkError("Для метки без сообщения оставьте поле пустым.")
        if bits and (type(value) is not int or not 0 <= value < 1 << bits):
            raise MarkError(f"Укажите целое число от 0 до {(1 << bits) - 1}.")
        if profile == "rim":
            return TrackRace(self._tok, self._key)
        # A and H differ only at reading time. Zero is a valid payload.
        return ProseWriter(self._tok, self._key, bits=bits, value=value)

    def detect(self, profile: str, text: str, alpha: float = .01) -> dict:
        if profile != "s32":
            _check_profile(profile)
        if not isinstance(text, str) or len(text) > 24_000:
            raise MarkError("Нужен текст длиной до 24 000 символов.")
        if type(alpha) not in (float, int) or not 0 < alpha < 1:
            raise MarkError("Порог должен быть больше нуля и меньше единицы.")
        result = dict(channel="experiment", profile=profile, nominal=alpha,
                      bits=0, number=None)
        if profile in ("rim", "s32"):
            reader = self.rim if profile == "rim" else self._s32
            c = reader.certify(text)
            hit = c.clean <= alpha
            reason = "presence" if hit else "short" if c.count < MIN_WORDS else "outside"
            return dict(result, p=c.clean, count=c.count, detected=hit, reason=reason,
                        certificate=_certificate(c, alpha), certificate_profile="rim1" if profile == "rim" else "S32",
                        certificate_scope="presence_only")

        reader = self.local if profile == "local" else self.heads
        hit = reader.detect(text, alpha=alpha)
        result.update(count=len(words(text)), detected=hit.detected, reason=hit.reason, p=hit.p)
        if hit.detected:
            result.update(bits=hit.bits, number=hit.value)
            if profile == "local" and hit.bits == 0:
                # S32 audits a separate presence statistic. Its bound cannot
                # certify the joint 0/8/16 decision, nor trigger acceptance.
                c = self._s32.certify(text)
                result.update(certificate=_certificate(c, alpha), certificate_profile="S32",
                              certificate_scope="presence_only")
        return result
