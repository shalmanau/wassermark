"""SemStamp transition control for a pre-generated K=4 panel, with Monte Carlo readout."""
from __future__ import annotations

import numpy as np
from denmark.baselines.semstamp import model as upstream

DRAWS = 1999


def table():
    allowed = np.zeros((8, 8), dtype=bool)
    for word in range(8):
        accept = upstream.valid_bins_from_previous_hash(word, 3, 0.25, rng_device="cpu")
        allowed[word, list(accept)] = True
    return allowed


def planes(seeds, d):
    return np.stack([upstream.build_lsh_hyperplanes(3, d, seed=s).numpy() for s in seeds])


def cells(x, directions):
    """One matrix multiply for many sets of three planes."""
    y = np.asarray(x, dtype=np.float32)
    y = y / np.linalg.norm(y, axis=-1, keepdims=True)
    directions = directions / np.linalg.norm(directions, axis=-1, keepdims=True)
    z = (directions.reshape(-1, y.shape[-1]) @ y.reshape(-1, y.shape[-1]).T).reshape(
        len(directions), 3, *y.shape[:-1],
    )
    code = np.einsum("ab...,b->a...", (z > 0).astype(np.int8), np.array([4, 2, 1], np.int8))
    return code, np.abs(z).min(axis=1)


def choose(codes, margins, starts, mask):
    n, m, k = codes.shape
    last = starts.copy()
    pick = np.empty((n, m), dtype=int)
    for i in range(m):
        ok = mask[last[:, None], codes[:, i]]
        large = ok & (margins[:, i] >= .02)
        # argmax returns 0 when no proposal is admissible.
        pick[:, i] = np.where(large.any(axis=1), large.argmax(axis=1), ok.argmax(axis=1))
        last = codes[np.arange(n), i, pick[:, i]]
    return pick


def pvalue(starts, codes, mask, pick):
    """Recompute every observed transition under each independently drawn reference."""
    n, m = pick.shape
    if len(codes) != n + DRAWS:
        raise ValueError("unexpected number of SemStamp reference keys")
    observed = np.zeros(n, dtype=np.int8)
    refs = np.zeros((DRAWS, n), dtype=np.int8)
    prev, other = starts[:n], starts[n:, None]
    for i in range(m):
        here = codes[np.arange(n), i, pick[:, i]]
        alt = codes[n:, i, pick[:, i]]
        observed += mask[prev, here]
        refs += mask[other, alt]
        prev, other = here, alt
    return (1 + (refs >= observed).sum(axis=0)) / (DRAWS + 1)


def simulate(index, q, x, versions, state):
    extra = np.random.default_rng([index, 117]).integers(1, 2**32, DRAWS)
    seeds = state["seed"] + [int(s) for s in extra]
    if len(set(seeds)) != len(seeds):
        raise ValueError("repeated SemStamp key")
    hyperplanes = planes(seeds, x.shape[-1])
    starts = cells(q[:1], hyperplanes)[0][:, 0]
    accepted = table()
    codes, margins = cells(x, hyperplanes[:-DRAWS])
    choice = choose(codes, margins, starts[:-DRAWS], accepted)
    result = {}
    for language, data in versions.items():
        labels = {"marked": choice, "unmarked": state["unmarked"]}
        if language == "en":
            data = np.concatenate((data[:, 1:], data[:, :1]), axis=1)
            labels["source"] = state["source"]
        read_codes = cells(data, hyperplanes)[0]
        result[language] = {
            label: (pvalue(starts, read_codes, accepted, idx), idx)
            for label, idx in labels.items()
        }
    return result


def selfcheck():
    """Compare the batched adaptation to DenMark's public CPU implementation."""
    import torch

    rng = np.random.default_rng(2027)
    seeds = [2027, 2039, 2053, 70031]
    x = rng.normal(size=(6, 4, 384))
    normals = planes(seeds, x.shape[-1])
    codes, margins = cells(x, normals)
    starts = np.arange(len(seeds))
    acceptance = table()
    selected = choose(codes, margins, starts, acceptance)
    for b in range(len(seeds)):
        z, width, _ = upstream.embedding_hashes_and_margins(
            torch.as_tensor(x.reshape(-1, 384), dtype=torch.float),
            torch.from_numpy(normals[b]),
        )
        np.testing.assert_array_equal(codes[b], z.numpy().reshape(6, 4))
        np.testing.assert_allclose(margins[b], width.numpy().reshape(6, 4), atol=1e-6)
        last = int(starts[b])
        for i in range(len(x)):
            admitted = np.flatnonzero(acceptance[last])
            for gap in (.02, .0):
                ans = upstream.first_accepted_candidate(
                    codes[b, i], margins[b, i], [True] * 4, admitted, gap,
                )
                if ans is not None:
                    break
            if (ans if ans is not None else 0) != selected[b, i]:
                raise AssertionError("candidate rule disagrees with DenMark")
            last = int(codes[b, i, selected[b, i]])
    generated = rng.integers(8, size=(len(seeds) + DRAWS, 6, 4))
    first = rng.integers(8, size=len(generated))
    actual = pvalue(first, generated, acceptance, selected)
    for b, pick in enumerate(selected):
        obs = generated[:, np.arange(6), pick]
        h = acceptance[np.column_stack((first, obs[:, :-1])), obs].sum(axis=-1)
        expected = (1 + (h[len(seeds):] >= h[b]).sum()) / (1 + DRAWS)
        if expected != actual[b]:
            raise AssertionError("reference p-value mismatch")


if __name__ == "__main__":
    selfcheck()
    print("P3 transition rule and reference scores verified.")

