# Browser demo

The static demo runs the same native encoder and independent decoder in a Pyodide worker.
The writer uses precomputed alternative spans for the public 1,000-word article. There
are no precomputed messages. It cannot propose changes to an arbitrary new article.
The decoder takes only the pasted text. Messages are public, not encrypted.

Build from the repository root with the local RU editor environment and its model directory.
Only the proposal bank, core Python modules, and demo files go into the output.
Use an empty output directory. Do not copy model files or credentials.

```sh
PYTHONPATH=src:. python scripts/share/build.py /path/to/local/models /tmp/wm-public
mkdir -p /tmp/wm-public/runtime
work=$(mktemp -d)
(
  cd "$work" || exit 1
  npm pack pyodide@0.27.7
  tar xzf pyodide-0.27.7.tgz
  cp package/{pyodide.js,pyodide.asm.js,pyodide.asm.wasm,pyodide-lock.json,python_stdlib.zip} /tmp/wm-public/runtime/
  curl -fsSL https://raw.githubusercontent.com/pyodide/pyodide/0.27.7/LICENSE -o /tmp/wm-public/runtime/LICENSE.txt
)
```

Serve the output over HTTP(S) with WebAssembly enabled. The writer and reader run locally.
For an independent check save a generated text as UTF-8 and run
`python -IS read.pyz result.txt` using the reader from scripts/pack_native.py.

Smoke check of Pyodide 0.27.7 on this single article: да, test, мя, sos, ok, а, help,
2026, Hi! and 🚀 all round-tripped and were read by the separate reader. The original
article gave no result. This checks interoperability only. It does not measure linguistic
quality, robustness to editing or success on other articles.
