"""Re-run the same edits with the predeclared S9n alignment check."""
import argparse
import json
from pathlib import Path
from research.sentence_payload.pilot import source, rewritten, test
from wassermark.sentence_payload import AlignedSentencePayload, WIDTHS

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    p=parser.parse_args()
    base=json.loads(Path(__file__).with_name("pilot.json").read_bytes())
    summary={}
    for mode,alpha in WIDTHS:
        k=f"{mode}-{alpha}"
        info=test(source(),rewritten(),mode,alpha,AlignedSentencePayload)
        assert info["attempts"]==base[k]["attempts"]
        summary[k]=info["checks"]
        print(k,summary[k]["R1h-1"],summary[k]["R1h-2"],flush=True)
    p.out.write_text(json.dumps(summary,indent=2)+"\n")
