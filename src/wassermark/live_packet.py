"""A fragile byte carrier for the UI, deliberately distinct from semantic H8.

Uses the platform's AES-GCM. This is NOT a covert-channel security claim.
A detector user can read any message without an additional password.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
from pathlib import Path
import re
import secrets
import unicodedata

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from .live_mark import MarkError, material

# Restrict ourselves to a fixed supplementary range, distinct from emoji VS16.
_BASE = 0xE0100
_START = chr(_BASE + 66) + chr(_BASE + 67)
_END = chr(_BASE + 68)
_RANGE = re.compile('[\U000e0100-\U000e0144]')
_PACKET = re.compile(_START + '([\U000e0100-\U000e013f]{60,750})' + _END)
_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
_AAD = b'Wassermark-demo-packet-v1'
_PRIVATE = b'Wassermark-demo-user-v1'
_SOURCES = ('manual', 'ar', 'mdlm', 'ar4', 'fast', 'ar15')
MAX_MESSAGE = 160


def _visible_tag(text):
    normalized = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).strip()
    return hashlib.sha256(normalized.encode('utf8')).digest()[:16]


def _pass_key(password, salt):
    return Scrypt(salt=salt, length=32, n=2**14, r=8, p=1).derive(password.encode('utf8'))


def _keyed(cipher, raw, aad):
    nonce = secrets.token_bytes(12)
    return nonce + cipher.encrypt(nonce, raw, aad)


def _wrap(raw):
    b64 = base64.b64encode(raw).decode('ascii').rstrip('=')
    return _START + ''.join(chr(_BASE + _ALPHABET.index(c)) for c in b64) + _END


def _unwrap(raw):
    b64 = ''.join(_ALPHABET[ord(c) - _BASE] for c in raw)
    data = base64.b64decode(b64 + '=' * (-len(b64) % 4), validate=True)
    if _wrap(data) != _START + raw + _END:
        raise ValueError('Noncanonical packet')
    return data


def strip_packet(text):
    """Remove only complete demo packets, not legitimate Unicode selectors."""
    return _PACKET.sub('', text)


class PacketChannel:
    def __init__(self, key):
        self.cipher = AESGCM(key)

    @classmethod
    def load(cls, root):
        return cls(material(Path(root) / 'packet-v1.wmkey', 32))

    def mark(self, text, message='', password='', source='manual'):
        if not text.strip():
            raise MarkError('Нужен непустой текст.')
        if _RANGE.search(text):
            raise MarkError('В тексте уже есть служебные символы. Удалите их перед маркировкой.')
        if source not in _SOURCES:
            raise MarkError('Неизвестный источник.')
        body = message.encode('utf8')
        if len(body) > MAX_MESSAGE:
            raise MarkError('Скрытая фраза длиннее 160 байт. Сократите её.')
        if password:
            if len(password) < 8 or not body:
                raise MarkError('Введите сообщение и пароль длиной от 8 символов.')
            salt = secrets.token_bytes(16)
            body = salt + _keyed(AESGCM(_pass_key(password, salt)), body, _PRIVATE)
        content = bytes((_SOURCES.index(source), int(bool(password)))) + _visible_tag(text) + body
        code = _wrap(_keyed(self.cipher, content, _AAD))
        # One contiguous packet inside the text survives leading/trailing trim.
        spot = next((i + 1 for i, c in enumerate(text) if c.isalnum()), 1)
        return text[:spot] + code + text[spot:]

    def detect(self, text, password=''):
        if _START not in text and _END not in text:
            return None
        invalid = dict(channel='packet', detected=False, damaged=True)
        matches = list(_PACKET.finditer(text))
        if len(matches) != 1 or text.count(_START) != 1 or text.count(_END) != 1:
            return invalid
        try:
            raw = _unwrap(matches[0][1])
            plain = self.cipher.decrypt(raw[:12], raw[12:], _AAD)
            source, locked = plain[:2]
            if source >= len(_SOURCES) or locked > 1:
                return invalid
        except (InvalidTag, ValueError, binascii.Error):
            return invalid
        body = plain[18:]
        readable = not locked
        if locked and password:
            try:
                user = AESGCM(_pass_key(password, body[:16]))
                body = user.decrypt(body[16:28], body[28:], _PRIVATE)
                readable = True
            except InvalidTag:
                pass
        return dict(channel='packet', detected=True, intact=plain[2:18] == _visible_tag(strip_packet(text)),
                    protected=bool(locked), source=_SOURCES[source],
                    wrong_password=bool(password and not readable),
                    message=body.decode('utf8') if readable else None,
                    extra=len(matches[0][0]))
