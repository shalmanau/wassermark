"""Access only the pre-inspected DMark source revision. Do not redistribute it."""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import requests

REPOSITORY = 'celve/dmark'
REVISION = '616bf0e5f0584219c848c6734d42541cacfdb975'
FILES = {
    'dmark/gen/llada.py': 'bb3ae7f999e35256751cb9d03d8ac49107d37cb19f9400e5a4b8e366c2411d59',
    'dmark/watermark/config.py': '739fe04900daaee637b65214ff94b81bf24275282eaea783ceb968f24d751ec0',
    'dmark/watermark/detect.py': '073848c3167a86c950e66d20932decf78fe761a30be398971fa8a21d316ca6e6',
    'dmark/watermark/persistent_bitmap.py': '0dbbec9aeda4ea9a8a4b5a7fbf156a6111f3f3bb8b3a9143bd8c9673c169cb54',
    'dmark/watermark/watermark.py': '0b0a3ddba7f304d756ae0a86f56830b56fdc87d12214a4ff386a0793bf0273cf',
}
INITS = ('dmark/__init__.py', 'dmark/gen/__init__.py', 'dmark/watermark/__init__.py')


def _get(name, digest):
    for base in (f'https://raw.githubusercontent.com/{REPOSITORY}/{REVISION}/',
                 f'https://github.com/{REPOSITORY}/raw/{REVISION}/'):
        try:
            response = requests.get(base+name, timeout=(12, 45))
            if response.ok and hashlib.sha256(response.content).hexdigest() == digest:
                return response.content
        except requests.RequestException:
            pass
    raise RuntimeError(f'Cannot verify pinned {REPOSITORY}/{name}')


def load(root, download=False):
    """The downloaded folder is an empty temporary directory, never a package asset."""
    root = Path(root).resolve()
    for name in INITS:
        path = root/name
        if download and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        if path.read_bytes():
            raise ValueError(f'Unexpected nonempty package initialization in {path}')
    for name, digest in FILES.items():
        path = root/name
        if download and not path.exists():
            path.write_bytes(_get(name, digest))
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'DMark source mismatch in {name}')
    for key, module in sys.modules.copy().items():
        if key == 'dmark' or key.startswith('dmark.'):
            if not Path(module.__file__).resolve().is_relative_to(root):
                raise ImportError('A different DMark package has been imported')
    sys.path.insert(0, str(root))
    try:
        from dmark.gen.llada import add_gumbel_noise
        from dmark.watermark.config import WatermarkConfig
        from dmark.watermark.detect import Detector
        from dmark.watermark.watermark import Watermark
        return SimpleNamespace(noise=add_gumbel_noise, Config=WatermarkConfig,
                               Detector=Detector, Watermark=Watermark)
    finally:
        sys.path.pop(0)
