"""Run four fixed attempts on a local editor, then verify the delivered text independently."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import build_opener, ProxyHandler, Request

from research.meaning_native.demo import independently_read, verify
from research.meaning_native.panels import emit
from wassermark.meaning_text import words


def run(url, reader, source, out):
    t = source.read_text()
    assert len(words(t)) == 1000
    assert independently_read(reader, t) is None
    out.mkdir(exist_ok=False, parents=True)
    local = build_opener(ProxyHandler({}))

    def post(mode, **args):
        data = json.dumps(args, ensure_ascii=False).encode()
        r = Request(url+"/api/"+mode, data=data,
                    headers={"Content-Type": "application/json", "X-Wassermark": "1"})
        with local.open(r, timeout=100) as response:
            return json.load(response)

    report = {}
    for typ, message in (("bytes", "00fe4182"), ("text", "test"), ("letters", "да"), ("three", "sos")):
        result = post("hide", text=t, message=message, **({"hex32": True} if typ == "bytes" else {}))
        row = dict(ok=result["ok"], detail=result["detail"])
        if result["ok"]:
            after = result["text"]
            assert post("reveal", text=after)["message"] == message
            verify(reader, after, message)
            row.update(words=len(words(after)), edits=result["changes"],
                       digest=sha256(after.encode()).hexdigest())
            (out/(typ+".txt")).write_text(after)
        print(typ, row["ok"], len(row.get("edits", [])), row["detail"], flush=True)
        report[typ] = row
    emit(out/"report.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url")
    for k in ("reader", "source", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
