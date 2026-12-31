"""Run the two-field Russian editor on the loopback interface."""

import argparse
import os
import sys
from hashlib import sha256
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Запустить локальный редактор Wassermark.")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("Номер порта должен быть между 1024 и 65535.")
    root = Path(__file__).resolve().parent
    for row in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", 1)
        if not name.startswith("models/"):
            continue
        path = (root / name).resolve()
        if (
            root not in path.parents
            or not path.is_file()
            or sha256(path.read_bytes()).hexdigest() != expected
        ):
            sys.exit("Не удалось проверить ресурсы редактора. Распакуйте архив заново.")
    sys.path.insert(0, str(root / "src"))
    for v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        import uvicorn

        from wassermark.meaning_app import app_for
        from wassermark.meaning_editor import Editor
        from wassermark.meaning_native import warmup

        editor = Editor(root / "models", threads=1)
        warmup(editor.path)
    except (ModuleNotFoundError, RuntimeError) as error:
        sys.exit(f"Проверьте установку из requirements.txt. {error}")
    print(
        f"Откройте http://127.0.0.1:{args.port}/ в браузере. Для остановки нажмите Ctrl+C.",
        flush=True,
    )
    uvicorn.run(
        app_for(editor), host="127.0.0.1", port=args.port, access_log=False, log_level="warning"
    )


if __name__ == "__main__":
    main()
