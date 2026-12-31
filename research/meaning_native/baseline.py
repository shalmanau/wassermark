"""Measure the pre-S154 studio writer, pinned to 763bca3, at equal length."""
import json
from pathlib import Path
import sys
import time

from wassermark.meaning_editor import Editor
from wassermark.meaning_text import CannotWrite, width_for
from wassermark.meaning_bag import read


def main():
    source, folder, dest = map(Path, sys.argv[1:4])
    editor = Editor(folder, threads=1)
    with dest.open('w') as f:
        for record in map(json.loads, source.open()):
            elapsed = time.monotonic()
            result = dict(id=record['id'],words=record['words'],target=width_for('test'))
            try:
                packet = editor.hide(record['text'],'test')
                check = read(packet.text)
                result.update(ok=getattr(check, 'message', None)=='test',edits=len(packet.edits))
            except CannotWrite as exc:
                result.update(ok=False, detail=str(exc))
            result.update(seconds=round(time.monotonic()-elapsed,3))
            print(json.dumps(result,ensure_ascii=False),file=f,flush=True)
            print(result['id'],result['ok'],result['seconds'],flush=True)
if __name__=='__main__':main()
