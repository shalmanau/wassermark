"""Portable S50 batch labels. Optional native loop calls the system libsodium."""
from __future__ import annotations

from array import array
import ctypes
from ctypes.util import find_library
from functools import lru_cache
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


@lru_cache(maxsize=1)
def _load():
    path = find_library("sodium")
    if path is None:
        raise OSError("libsodium required for the native batch option")
    lib = ctypes.CDLL(path)
    if lib.sodium_init() < 0:
        raise OSError("libsodium initialization failed")
    with tempfile.TemporaryDirectory() as dest:
        out = Path(dest)/"batch.so"
        subprocess.run(["cc", "-O2", "-fPIC", "-std=c99", "-shared",
                        str(Path(__file__).with_name("library.c")), "-o", str(out)], check=True)
        worker = ctypes.CDLL(str(out)).batch
    p, n = ctypes.c_void_p, ctypes.c_size_t
    worker.argtypes = [p, p, n, p, n, p, n, p]
    worker.restype = ctypes.c_int
    return lib.crypto_generichash_blake2b_salt_personal, worker


class Packed:
    """Encode variable length byte strings once. No user text or keys stored on disk."""

    def __init__(self, iterable):
        data, offsets = bytearray(), array("I",[0])
        for a,h in iterable:
            if not a:
                raise ValueError("empty previous term")
            data.extend(struct.pack("<BI",1,h))
            data.extend(a.encode())
            offsets.append(len(data))
        self.blob = bytes(data)
        self.starts = np.array(offsets,dtype=np.uint32)

    def evaluate(self, keys, *, native=False):
        if not len(keys) or any(type(k) is not bytes or len(k)!=32 for k in keys):
            raise ValueError("32-byte keys required")
        n = len(self.starts)-1
        seeds = b"".join(keys)
        out = np.empty((n,len(keys)),np.int64)
        if native:
            digest, batch = _load()
            status = batch(digest,self.blob,len(self.blob),self.starts.ctypes.data,n,
                           seeds,len(keys),out.ctypes.data)
            if status != 0:
                raise ValueError(f"batch library failed with {status}")
        else:
            for i,(l,r) in enumerate(zip(self.starts[:-1],self.starts[1:],strict=True)):
                data = self.blob[l:r]
                for j,k in enumerate(keys):
                    z = hashlib.blake2b(data,key=k,person=b"wm.lex.pivot1",digest_size=8).digest()
                    out[i,j] = int.from_bytes(z,"little") >> 12
        return out
