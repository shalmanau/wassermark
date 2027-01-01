"""Both audit values come from the article alone. The real output is the second."""

import json
import sys

from .codec import inspect


if __name__ == "__main__":
    for line in sys.stdin:
        text = json.loads(line)
        if not isinstance(text, str):
            raise TypeError("expected only the article")
        print(json.dumps(inspect(text)), flush=True)
