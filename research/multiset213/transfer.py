"""Research API for the combined T rule. No fallback to other formats."""

from .third_dev import T, read16, strong

__all__ = ("read16", "send16")


def send16(text, message, bank):
    """Use the highest protection offered, with S205's rule for the lower two."""
    state = T.geometry(text, bank)
    lower = T.send16(text, message, bank, geometry=state)
    third = strong(text, message, state)
    return third or lower


def _check_portable(public, text, packet, did):
    """Compare two implementations on original, issued and damaged prose."""
    from random import Random

    from research.confirm211.study import mix, tests as bursts
    from research.holdout198.attacks import local
    from wassermark.meaning_rank import features
    from wassermark.meaning_text import apply

    from .receiver import read16 as portable
    from .third_dev import merge2

    probes = [text]
    if packet:
        z = packet.text
        edits = list(packet.edits)
        del edits[Random(198781 + int(did)).randrange(len(edits))]
        probes.extend([z, *local(z, did).values(), apply(text, edits), mix(z, did)])
        for label, changed in bursts(z, did):
            if not label.endswith("2"):
                break
            probes.append(changed)
        merged = merge2(z, did)
        if merged:
            probes.append(merged)
    for probe in probes:
        reference = read16(probe)
        result = portable(probe, public, features)
        if result is None:
            assert reference is None
        else:
            assert (result[0], bool(result[1])) == (reference.message, reference.corrected)
    return len(probes)


def replay(root):
    """Verify that the single sender API reproduces each recorded selection."""
    from hashlib import sha256
    import json
    from pathlib import Path

    from research.holdout198.cache import documents, fetch
    from research.holdout198.study import messages, EVAL_HASH
    from wassermark.meaning_native import prepare, safe_bank

    from .extension import preferred
    from .pack_reader import parameters
    from .study import SPLITS
    from .third_dev import evaluate

    public = parameters(T)
    source = root / "test.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == EVAL_HASH
    for name, (start, stop) in SPLITS.items():
        path = Path(__file__).with_name("results") / ("third-" + name + ".jsonl")
        records = {r["index"]: r for r in map(json.loads, path.read_text().splitlines())}
        assert set(records) == set(range(start, stop))
        sent = checked = 0
        for i, did, _, text in documents(source, start, stop, [1000]):
            raw, _ = fetch(root / "cache" / "1000" / (did + ".json"), text)
            bank = safe_bank(text, prepare(text, raw))
            msg = messages(i, did, [None] * 160)["raw0"][-4:]
            packet = send16(text, msg, bank)
            checked += _check_portable(public, text, packet, did)
            if packet:
                assert read16(packet.text).message == msg
                sent += 1
            assert evaluate(packet, text, msg, did) == preferred(records[i]), i
        print(name, len(records), "matched,", sent, "sent,", checked, "readings", flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=replay.__doc__)
    parser.add_argument("root", type=Path)
    replay(**vars(parser.parse_args()))
