"""Cross-check all canonical spellings and hemisphere signs using public location records."""
import hashlib
from pathlib import Path
import json
import sys
import geonamescache
from importlib.metadata import version
import numpy as np
from wassermark import cities as c
from .build import DIGEST


def verify(ne):
    buf=ne.read_bytes()
    assert hashlib.sha256(buf).hexdigest()==DIGEST
    primary={r["properties"]["NE_ID"]:r["properties"] for r in json.loads(buf)["features"]}
    assert version('geonamescache')=="3.0.0"
    secondary=geonamescache.GeonamesCache(min_city_population=500).get_cities()
    data,_=c.vocabulary()
    n=0
    flagged=[]
    missing=[]
    distance=[]
    for i,r in enumerate(data):
        p=primary[r['id']]
        assert p['LATITUDE']==r['lat'] and p['POP_MAX']==r['pop'] and 5<=abs(r['lat'])<=64
        assert p['FEATURECLA'].lower() not in ('scientific station','historic place','meteorological station')
        assert [p['NAME_'+k.upper()] for k in c.LANGS]==r['names']
        assert all(c.extract(w)=={i} for w in [*r['names'],*r['alt']])
        geoid=str(int(p['GEONAMESID'] or -1))
        if geoid not in secondary:
            missing.append(i)
            continue
        n+=1
        g=secondary[geoid]
        diff=abs(g['latitude']-r['lat'])
        distance.append(diff)
        names={c.normalize(x) for x in [g['name'],*g['alternatenames']]}
        disagree=not names.intersection(c.normalize(x) for x in r['names'])
        opposite=g['latitude']*r['lat']<=0
        if disagree or opposite or diff>1:
            flagged.append(dict(i=i,geo=geoid,lat_error=diff,disagree=disagree,opposite=opposite))
    gen=np.random.default_rng(634043)
    sample=[*range(72)]
    for mode in [1,2]:
        start=c.OFFSETS[mode]
        sample+=gen.choice(range(start,start+sum(c.TABLES[mode][:2])),30,replace=False).tolist()
    print('n',n,'all',len(data),'different',len(flagged),'signs',sum(x['opposite'] for x in flagged),
          'different names',sum(x['disagree'] for x in flagged),'large',sum(x['lat_error']>1 for x in flagged))
    print('first differences',[(x['i'],data[x['i']]['names'][0],secondary[x['geo']]['name'],x['opposite']) for x in flagged[:12]])
    print('signs',[(x['i'],data[x['i']]['names'][0],secondary[x['geo']]['name']) for x in flagged if x['opposite']])
    return dict(n=len(data),matched=n,missing=missing,flagged=flagged,
                absolute_latitude_error=np.percentile(distance,[50,95,99,100]).tolist(),sample=sample)


if __name__=="__main__":
    Path(sys.argv[2]).write_text(json.dumps(verify(Path(sys.argv[1])),indent=2)+"\n")
