"""Inspect suspect foreign-key links without redefining any geographic test examples."""
import json
from pathlib import Path
import math
import sys
import geonamescache
from wassermark import cities as c
from .check import verify

def distance(a,b,x,y):
    i,j,k,l=map(math.radians,(a,b,x,y))
    return 12742*math.asin(math.sqrt(min(1.,math.sin((i-k)/2)**2+math.cos(i)*math.cos(k)*math.sin((j-l)/2)**2)))


def run(ne):
    here=Path(__file__).parent
    original=json.loads((here/'check.json').read_bytes())
    assert original==verify(ne)
    origin={r['properties']['NE_ID']:r['properties'] for r in json.loads(ne.read_bytes())['features']}
    geo=geonamescache.GeonamesCache(min_city_population=500).get_cities()
    data,_=c.vocabulary()
    suspect=original['missing']+[z['i'] for z in original['flagged']]
    results=[]
    for i in suspect:
        row=data[i]
        p=origin[row['id']]
        a,b=p['LATITUDE'],p['LONGITUDE']
        possible=[]
        names={c.normalize(x) for x in row['names']}
        for k,r in geo.items():
            if abs(a-r['latitude'])>1. or abs(b-r['longitude'])>2.:
                continue
            d=distance(a,b,r['latitude'],r['longitude'])
            if d<=50 and names.intersection(c.normalize(x) for x in (r['name'],*r['alternatenames'])):
                possible.append((d,k))
        item={'i':i,'original':i not in original['missing']}
        if possible:
            d,k=min(possible)
            item.update(k=k,km=d,same_hemisphere=geo[k]['latitude']*a>0)
        results.append(item)
    print("resolved",sum('km' in x for x in results),"of",len(results))
    print("flags",[(row['i'],row.get('k'),round(row.get('km',-1),1)) for row in results if row['original']])
    return results

if __name__=="__main__":
    Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2)+"\n")
