"""Freeze the midlength map from the independent edit-frequency count."""

from pathlib import Path
import json
from .learn import prune


def export():
    data = json.loads(Path(__file__).with_name("events.json").read_bytes())
    return json.dumps(prune(data, 0.08, 2, suffix=False), ensure_ascii=False, indent=2) + "\n"


if __name__ == "__main__":
    Path("src/wassermark/meaning_carriers.json").write_text(export())
