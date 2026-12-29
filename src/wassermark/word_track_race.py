"""S33. An online row per word head, occurrence and offset within the word."""
from __future__ import annotations

from collections import Counter
import hashlib
import struct
from functools import lru_cache

from .local_race import BOS, VOCAB, LocalRace


class TrackRace(LocalRace):
    version = 2  # Three-component addresses are incompatible with v1 readers.

    def __init__(self,tokenizer,key):
        super().__init__(tokenizer,key)
        # A tokenized ordinary space has this internal byte encoding in the
        # vocabulary. We neither add nor detect special characters in any text.
        @lru_cache(maxsize=16384)
        def starts(v):
            if not 0<=v<VOCAB:
                raise ValueError("Invalid projected ID")
            return tokenizer.id_to_token(v).startswith("Ġ")
        self.starts=starts

    def address(self,base):
        for i in range(len(base)-1,-1,-1):
            h=int(base[i])
            if self.starts(h):
                return h,sum(int(v)==h for v in base[:i]),len(base)-1-i
        return BOS,0,len(base)

    def addresses(self,ids):
        sequence=[]
        head,k,d=BOS,0,0
        counts=Counter()
        for v in map(int,ids):
            sequence.append((head,k,d))
            if self.starts(v):
                head,k,d=v,counts[v],0
                counts[v]+=1
            else:
                d+=1
        return sequence

    def uniform(self,address,token_id):
        h,k,d=address
        if d==0 and h!=BOS:
            return super().uniform((h,k),token_id)
        if not (0<=token_id<VOCAB and 0<=k<2**32 and 0<=d<2**64 and
                (0<=h<VOCAB or h==BOS and k==0)):
            raise ValueError("Invalid S33 row")
        data=struct.pack("<iIQI",h,k,d,token_id)
        raw=hashlib.blake2b(data,key=self.key,person=b"wm.wordtrack1",digest_size=8).digest()
        return ((int.from_bytes(raw,"little")>>12)+.5)*2.**-52
