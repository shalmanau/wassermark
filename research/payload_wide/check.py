"""Exhaustive coding checks beyond the small unit tests."""
import json
from pathlib import Path
import numpy as np

from wassermark import wide_list as w


def check():
    out = {}
    for n in range(10, 25):
        book = w._book(n)
        count = len(book)
        rng = np.random.default_rng([541029, n])
        verify_all = n <= 14
        indexes = range(count) if verify_all else rng.choice(count, 1000, replace=False)
        for j in indexes:
            word = w._code(n, int(j))
            if not np.array_equal(word, book[j]) or w._index(word) != j:
                raise ArithmeticError(f"index error {n} {j}")
        moved = range(count) if n == 12 else rng.choice(count, 8, replace=False)
        indices = w._moves(n)
        if len(indices) != w._ball(n) - 1 or len(np.unique(indices, axis=0)) != len(indices):
            raise ArithmeticError("move enumeration failed")
        for j in moved:
            for word in book[j][indices]:
                if w._hard(word.astype(np.int16)) != (j, "corrected"):
                    raise ArithmeticError(f"correction error {n} {j}")
        out[n] = dict(capacity=w._layout(n)[1], messages=count, rank_checks=len(indexes),
                      move_checks=len(moved)*len(indices), exact_p=w.exact_p(n, corrected=False),
                      corrected_p=w.exact_p(n), soft_bytes=book.nbytes)
    return out


if __name__ == "__main__":
    result = check()
    Path(__file__).with_name("check_current.json").write_text(json.dumps(result, indent=2) + "\n")
    print(sum(x["rank_checks"] for x in result.values()), "indices and",
          sum(x["move_checks"] for x in result.values()), "moves checked.")
