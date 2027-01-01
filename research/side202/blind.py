"""One fixed receiver for JSON-quoted article strings on stdin."""

import json
import sys

from .channel import read


if __name__ == "__main__":
    for line in sys.stdin:
        text = json.loads(line)
        if not isinstance(text, str):
            raise TypeError("expected an article string only")
        print(json.dumps(read(text, "joint")), flush=True)
