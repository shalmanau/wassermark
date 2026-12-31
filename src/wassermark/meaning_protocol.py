"""One blind reader for all editor profiles. No retrieval or original is involved."""
from __future__ import annotations

from dataclasses import dataclass

from . import meaning_short_compat as compat
from .meaning_short import write_short
from .meaning_sparse import Found, read_secondary, write_sparse
from .meaning_text import SEED,_pieces,encode


@dataclass(frozen=True)
class Conflict:
    """Different candidate messages must not be presented as verified."""
    messages: tuple[str,...]


def read(text,*,key=SEED):
    first=compat.decode(text,key=key)
    if first.status=='ambiguous':
        return Conflict(first.messages)
    if first.status=='ok':
        item=first.records[0]
        return Found(item.message,'A' if item.protected else 'B',item.corrected)
    parts=_pieces(text)
    return read_secondary(parts,key) if parts.n else None


def protected(text,message,edits,*,key=SEED):
    if not edits:return None
    packet=compat.encode(text,message,edits,key=key,protect=True)
    return packet if packet and packet.edits else None


def choose(text,message,edits,*,short=False,key=SEED,compact=None):
    """Try this after the protected formats. Only explicit short allows weak reads."""
    options=tuple(edits)
    if not options:return None
    for mode in ('D','D-short','B','C'):
        if mode in ('C','D-short') and not short:continue
        if mode=='B':
            packet=compact or encode(text,message,options,key=key,protect=False)
        elif mode=='C':
            packet=write_short(text,message,options,key=key)
        else:
            packet=write_sparse(text,message,options,short=mode=='D-short',key=key)
        if not packet or not packet.edits:continue
        result=read(packet.text,key=key)
        if (isinstance(result,Found) and result.message==message and
                not result.corrected and (short or not result.tentative)):
            return packet
    return None


def recover(text, *, key=SEED):
    """Use the longer canonical A/B check in the native editor and small reader.

    Accept other current transition profiles unchanged. An old short A/B match
    which fails the extra check never triggers a search for a different answer.
    """
    from .meaning_text import _Profile, serialize, WIDTH, BITS

    record = read(text, key=key)
    if not isinstance(record, Found) or record.method not in ("A", "B"):
        return record
    profile = _Profile(_pieces(text), record.method == "A", key)
    code = profile.value()
    if profile.protected:
        code, _ = profile._repair(code)
    value, width = serialize(record.message)
    width += profile.check + 2
    if code is None or width > WIDTH or (profile.protected and width > profile.n * BITS):
        return None
    if code & ((1 << width) - 1) != value << profile.check:
        return None
    return record
