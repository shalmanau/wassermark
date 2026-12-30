"""Reproduce the two frozen precursors without modifying the source checkout."""
from hashlib import sha256
import importlib.util
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
MODULE = HERE.parents[1] / "src/wassermark/meaning_linearize.py"
HASHES = {
    "first": "e39d916dc11956d2d53b1143e62c60f3e3851313457eec7a00ec180bb83da602",
    "fronted": "fba756174f9df1d65677e64cfdd57aab12b52e6fbb7921c62d491235d094a45d",
    "train": "de520bd134cb5b9b37ccb76fd709a3523d413f38a9a1a6c27eb1c8493e225558",
}


def snapshot(version, directory):
    base = HERE / "train.py" if version == "train" else MODULE
    diff = (HERE / f"{version}.diff").read_bytes()
    restored = subprocess.check_output(
        ["patch", "--batch", "--silent", "--output=-", str(base)],
        input=diff, cwd=directory,
    )
    if sha256(restored).hexdigest() != HASHES[version]:
        raise ValueError(f"Unexpected historical source for {version}")
    dest = directory / base.name
    dest.write_bytes(restored)
    return dest


def main():
    if len(sys.argv) < 3 or tuple(sys.argv[1:3]) not in (
        ("first", "train"), ("first", "pilot"), ("fronted", "pilot"),
    ):
        raise SystemExit("Supply 'first train', 'first pilot' or 'fronted pilot', then regular arguments.")
    version, job = sys.argv[1:3]
    del sys.argv[1:3]
    with tempfile.TemporaryDirectory() as tmp:
        path = snapshot(version, Path(tmp))
        name = "wassermark.meaning_linearize"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        if job == "train":
            runpy.run_path(str(snapshot("train", Path(tmp))), run_name="__main__")
            return
        if version == "first":
            # The later dispatcher imports both methods, but only calls _search here.
            if "--profile" not in sys.argv or {"--slovnet", "--expanded"} & set(sys.argv):
                raise ValueError("The initial run used UDPipe with --profile only.")
            module._fronted_search = None
        runpy.run_module("research.meaning_linearize.pilot", run_name="__main__")


if __name__ == "__main__":
    main()
