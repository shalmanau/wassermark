"""Reproduce the longitude sidecar for the public-domain Natural Earth cities."""
import hashlib
import json
from pathlib import Path
import sys

from research.geo.build import DIGEST
from wassermark import cities as c


def sidecar(data):
    if hashlib.sha256(data).hexdigest()!=DIGEST:
        raise ValueError("Unexpected Natural Earth revision")
    source={f["properties"]["NE_ID"]:f["properties"] for f in json.loads(data)["features"]}
    places=c.vocabulary()[0]
    coordinates=[]
    for city in places:
        prop=source[city["id"]]
        lat,lon=prop["LATITUDE"],prop["LONGITUDE"]
        assert lat==city["lat"] and -180<=lon<=180
        coordinates.append((lat,lon))
    assert len(set(coordinates))==c.COUNT
    return dict(cities_sha=hashlib.sha256(Path(c.__file__).with_suffix('.json').read_bytes()).hexdigest(),
                longitude=[lon for _,lon in coordinates])


if __name__=="__main__":
    result=sidecar(Path(sys.argv[1]).read_bytes())
    Path(sys.argv[2]).write_text(json.dumps(result,separators=(',',':'))+'\n')
