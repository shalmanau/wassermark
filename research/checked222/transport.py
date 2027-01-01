"""Checked 8-bit application of S217. Use the same rule for all documents."""

from research.outer217.outer import marker, send, decode
from research.landmark214.graph import Multi
from research.mixtures212.probe import materialize
from research.mixtures212.voices import entries
from wassermark.meaning_text import Edit, apply


def recover(text, forward):
    return decode(Multi(forward, 9, "cycle", emit=marker).read(text), guard=8)


def transmit(doc, forward, payload):
    packet = send(doc, forward, payload, guard=8)
    if not packet:
        return None, {}
    chosen, _ = packet
    text = materialize(doc, chosen, 0)
    ops = []
    for (vs, _, _), v in zip(entries(doc), chosen, strict=True):
        if v.j:
            candidate = vs[v.j]
            ops.extend(Edit(**e) for e in candidate.get("ops", [candidate["edit"]]))
    if (
        apply(doc["text"], ops) != text
        or recover(text, forward) != payload
        or recover(materialize(doc, chosen, -1), forward) != payload
    ):
        raise ValueError("Invalid deletion-correcting record")
    return text, dict(changes=[[e.start, e.end, len(e.text)] for e in ops])
