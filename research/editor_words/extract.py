"""S44 word edits fixed by both context and every optimal alignment, without scores."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from wassermark.wordcode import words


HERE = Path(__file__).parent
ORIGINAL = HERE.parent/"word_boundary"/"answers.json"
REVISED = HERE.parent/"proofreading"/"edited.json"
ORIGINAL_SHA = "733ca54aef6eebfdf3238a9a4867f69c95672a280c8c2b4fd616c7834ee03664"
REVISED_SHA = "aadd287b7179cf879a4c385565c737606ba4be8dff30c19f9bb79fdf12e629aa"
LEX = re.compile(r"[а-яёА-ЯЁ]+|[a-zA-Z]+")


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Different source {path.name}")
    return json.loads(data)


def index(rows):
    by_key = {(r["source"],r["arm"]):r for r in rows}
    assert len(by_key) == len(rows) == 48
    return by_key


def sources():
    old = index(checked(ORIGINAL,ORIGINAL_SHA))
    new = index(checked(REVISED,REVISED_SHA))
    assert old.keys() == new.keys()
    return {k:(old[k]["text"],new[k]["text"]) for k in sorted(old)}


def grid(a,b):
    """Minimum unit edit distance and number of shortest paths to every prefix."""
    m, n = len(a), len(b)
    d = [[0]*(n+1) for _ in range(m+1)]
    ways = [[1]*(n+1) for _ in range(m+1)]
    d[0] = list(range(n+1))
    for i, x in enumerate(a,1):
        d[i][0] = i
        for j, y in enumerate(b,1):
            u,v,w = d[i-1][j]+1,d[i][j-1]+1,d[i-1][j-1]+(x!=y)
            best = d[i][j] = min(u,v,w)
            ways[i][j] = ((ways[i-1][j] if u==best else 0)
                         +(ways[i][j-1] if v==best else 0)
                         +(ways[i-1][j-1] if w==best else 0))
    return d, ways


def unique_context(tokens, k=1):
    """Keep the one center whose flanking tokens occur in this arrangement."""
    contexts = {}
    for i in range(k,len(tokens)-k):
        c = (tuple(tokens[i-k:i]), tuple(tokens[i+1:i+1+k]))
        contexts[c] = i if c not in contexts else None
    return {c:i for c,i in contexts.items() if i is not None}


def isolated(a,b):
    f,n = grid(a,b)
    g,m = grid(a[::-1],b[::-1])
    d, count = f[-1][-1],n[-1][-1]
    assert (d,count) == (g[-1][-1],m[-1][-1])

    def mandatory(i,j,k):
        if min(i,j,len(a)-i-1,len(b)-j-1)<k:
            return False
        if a[i-k:i]!=b[j-k:j] or a[i+1:i+k+1]!=b[j+1:j+k+1] or a[i]==b[j]:
            return False
        u,v = i-k,j-k
        x,y = len(a)-i-k-1,len(b)-j-k-1
        return f[u][v]+1+g[x][y] == d and n[u][v]*m[x][y] == count

    left,right = unique_context(a),unique_context(b)
    candidates = [(i,right[c]) for c,i in left.items() if c in right and a[i]!=b[right[c]]]
    chosen = [(i,j,mandatory(i,j,2)) for i,j in candidates if mandatory(i,j,1)]
    assert all(i+1<k and j+1<l for (i,j,_),(k,l,_) in zip(chosen,chosen[1:]))
    return dict(distance=d,paths=str(count),anchored=len(candidates)),chosen


def overwrite(raw, edits):
    """Original surface form preserved outside edited letter spans."""
    before = words(raw)
    expected = before.copy()
    last, pieces = 0, []
    for z in edits:
        a,b = z["span"]
        assert a>=last and raw[a:b]==z["old"]
        pieces.extend((raw[last:a],z["new"]))
        last = b
        expected[z["i"]] = words(z["new"])[0]
    out = "".join([*pieces,raw[last:]])
    assert words(out)==expected and sum(u!=v for u,v in zip(before,expected,strict=True))==len(edits)
    return out


def aligned(raw,rev):
    a,b = words(raw),words(rev)
    old,new = list(LEX.finditer(raw)),list(LEX.finditer(rev))
    assert [m[0].lower().replace("ё","е") for m in old] == a
    assert [m[0].lower().replace("ё","е") for m in new] == b
    stats,chosen = isolated(a,b)
    edits = [dict(i=i,j=j,span=list(old[i].span()),old=old[i][0],new=new[j][0],
                  context2=two) for i,j,two in chosen]
    overwrite(raw,edits)
    return dict(stats,edits=edits)


def manifest():
    rows = [dict(source=i,arm=arm,**aligned(x,y)) for (i,arm),(x,y) in sources().items()]
    assert sum(r["distance"] for r in rows) == 2807
    return rows


if __name__ == "__main__":
    data = manifest()
    (HERE/"edits.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
    for mode in ("plain","kgw","clockmark","tracks"):
        filtered = [r for r in data if r["arm"]==mode]
        print(mode,Counter(len(r["edits"]) for r in filtered),
              sum(r["anchored"] for r in filtered),
              sum(len(r["edits"]) for r in filtered),
              sum(z["context2"] for r in filtered for z in r["edits"]))
