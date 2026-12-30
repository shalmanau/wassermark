from pathlib import Path
import argparse
import json
from wassermark.meaning_fusion import fusion_edits
from wassermark.meaning_editor import sentences
from wassermark.meaning_text import words,apply

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parser',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('files',nargs='+',type=Path)
    a=p.parse_args()
    pairs=[]
    for filename in a.files:
        for r in json.loads(filename.read_bytes())[:6]:
            s=r.get('text') or ' '.join(r['sentences'])
            edits=fusion_edits(s,model_dir=a.parser)
            print(r['id'],len(words(s)),len(edits),flush=True)
            for ed in edits:
                intervals=[(i,i+len(t)) for i,t in sentences(s) if i<ed.end and i+len(t)>ed.start]
                i,j=intervals[0][0],intervals[-1][1]
                updated=apply(s,[ed])
                t=updated[i:j+len(updated)-len(s)]
                assert words(t)!=words(s[i:j])
                pairs.append(dict(doc=r['id'],source=s[i:j],proposal=t,kind=ed.kind,offset=i))
    a.output.write_text(json.dumps(pairs,indent=2,ensure_ascii=False)+'\n')
