"""Matched English tasks. One prior seed per question and architecture."""
from pathlib import Path
import math
import hashlib
import json
import numpy as np

HERE=Path(__file__).parent
KEYS=(635309,635317,635329)
assert all(math.gcd(151643,k)==1 for k in KEYS)
ARMS=("plain","kgw","clockmark","tracks")
SYSTEM=('Answer clearly and accurately in the requested language. For an explanation, aim for six to nine substantive sentences. '
        'Explain the mechanism and use a helpful example when appropriate. Respect any explicit format or length in the question. '
        'Use connected prose unless asked otherwise. Do not pad, repeat yourself or invent facts.')
QUESTIONS=(
    'Why is the shadow of a tree usually shorter at noon than it is near sunset?',
    'Sugar dissolves faster in a cup of hot tea if I stir it. Why does stirring help?',
    'Why do my ears feel blocked when a plane descends, and how does swallowing help?',
    'Why does asphalt in direct sun usually get hotter than light-colored paving stones next to it on a hot day?',
    'Where do the phases of the Moon come from if the Sun always lights up half its surface?',
    'Why does an inflated balloon fly around the room when you let it go and the air escapes?',
    'I have two copies of my school project in different folders on one laptop. Will this save my work if the drive fails, and what would be a better plan?',
    'A recipe for four servings calls for 300 grams of flour and two eggs. How can I work out the amounts for six servings and check my answer?',
    'Our class wants to find out if fertilizer helps seedlings grow. Why not just compare a plant by a window with another one in the shade, and how can we improve the experiment?',
    'Two stores sell the same backpack. One offers 15 percent off a price of 80 rubles, the other charges 70 rubles with no discount. How can I tell which deal is cheaper?',
    'I often mix up the dates of historical events. How can I organize my review and check in a week whether I remember them?',
    'On the way to school I change from a bus to a tram. How can I decide when to leave if transit sometimes runs late and I need to walk between stops?'
)


def jobs():
    for i,question in enumerate(QUESTIONS):
        for arm in np.random.default_rng([635333,i]).permutation(ARMS).tolist():
            yield dict(source=i,arm=arm,channel=arm,seed=635347+i,key=KEYS[i%3],prompt=question,system=SYSTEM)


if __name__=="__main__":
    path=HERE/"gpu_input.jsonl"
    path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in jobs()))
    spec=json.loads((HERE.parent/"word_tracks/gpu.json").read_bytes())
    spec["entry"]="research/word_boundary_en/gpu.py"
    spec["args"][-2:] = ["/kaggle/working/edgeseng",hashlib.sha256(path.read_bytes()).hexdigest()]
    (HERE/"gpu.json").write_text(json.dumps(spec,indent=2)+"\n")
