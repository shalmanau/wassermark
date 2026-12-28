"""Compile a bibliography audit from primary arXiv and DataCite metadata.

Do not infer scientific validity from an ID match. Use the resulting table to
check the link text and inspect the corresponding section of the paper.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import html
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET
import requests

ARXIV=re.compile(r'https?://(?:www\.)?arxiv.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})')
ATOM='{http://www.w3.org/2005/Atom}'


def references():
    found=defaultdict(list)
    for p in [Path('README.md'),*sorted(Path('research').rglob('*.md'))]:
        for i,line in enumerate(p.read_text().splitlines(),1):
            for m in ARXIV.finditer(line):
                part=line[:m.start()]
                label=re.search(r'\[([^\[\]]+)\]\($',part)
                found[m.group(1)].append((str(p),i,label[1] if label else ''))
    return dict(found)


def norm(title):
    return ''.join(x for x in html.unescape(title).casefold() if x.isalnum())


def collect(root):
    root.mkdir(exist_ok=True,parents=True)
    ref=references()
    session=requests.Session()
    session.headers.update({'User-Agent':'Wassermark-Bibliography/1.0 (github.com/shalmanau/wassermark)'})
    need=[i for i in sorted(ref) if not (root/(i+'.json')).exists()]
    for l in range(0,len(need),32):
        if l:
            time.sleep(3.2)  # arXiv API etiquette
        ids=need[l:l+32]
        response=session.get('https://export.arxiv.org/api/query',
            params={'id_list':','.join(ids),'max_results':len(ids)},timeout=45)
        response.raise_for_status()
        for e in ET.fromstring(response.content).findall(ATOM+'entry'):
            tag=e.findtext(ATOM+'id')
            match=ARXIV.search(tag)
            if not match or match[1] not in ids:
                raise ValueError('unexpected API entry')
            ident=match[1]
            title=' '.join(e.findtext(ATOM+'title').split())
            meta=dict(id=ident,version=tag.split('/')[-1],title=title,
                      authors=[a.findtext(ATOM+'name') for a in e.findall(ATOM+'author')],
                      abstract=' '.join(e.findtext(ATOM+'summary').split()),
                      published=e.findtext(ATOM+'published'))
            (root/(ident+'.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2))
        print(l+len(ids),len(need),flush=True)
    for ident in sorted(ref):
        p=root/(ident+'.json')
        if not p.exists():
            print('not found',ident,flush=True)
            continue
        data=json.loads(p.read_bytes())
        if data.get('crosschecked'):
            continue
        try:
            r=session.get('https://api.datacite.org/dois/10.48550/arXiv.'+ident,timeout=12)
            if r.status_code==429:
                print('DataCite rate limited',flush=True)
                break
            r.raise_for_status()
            full=r.json()['data']['attributes']
            if full['doi'].lower()!='10.48550/arxiv.'+ident:
                raise ValueError('bad DOI')
            data['doi']=full['doi']
            data['data_title']=full['titles'][0]['title']
            data['crosschecked']=norm(data['data_title'])==norm(data['title'])
            p.write_text(json.dumps(data,ensure_ascii=False,indent=2))
        except (requests.RequestException,ValueError,KeyError) as e:
            print('DataCite',ident,type(e).__name__,flush=True)
    with (root/'audit.tsv').open('w',newline='') as f:
        writer=csv.writer(f,delimiter='\t')
        writer.writerow(['id','title','two_sources','labels','first_file'])
        for ident,lines in sorted(ref.items()):
            path=root/(ident+'.json')
            data=json.loads(path.read_text()) if path.exists() else {}
            writer.writerow([ident,data.get('title',''),data.get('crosschecked',False),
                  ', '.join(sorted(set(x[2] for x in lines if x[2]))),lines[0][0]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cache',type=Path)
    collect(p.parse_args().cache)
