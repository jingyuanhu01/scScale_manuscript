#!/usr/bin/env python3
"""Download the published, ready-to-use COMBAT file; verify before using it."""
from pathlib import Path
import hashlib
import subprocess

URL = 'https://zenodo.org/api/records/5139561/files/COMBAT-CITESeq-DATA.h5ad/content'
MD5 = '87c6b1a733ea1adc37c808d9a357de74'
path = Path(__file__).resolve().parent / 'data/COMBAT-CITESeq-DATA.h5ad'
path.parent.mkdir(exist_ok=True)
def checksum(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'md5').hexdigest()
if not (path.exists() and checksum(path) == MD5):
    partial = path.with_suffix('.h5ad.part')
    subprocess.run(['curl', '--fail', '--location', '--retry', '8', '--continue-at', '-',
                    '--output', str(partial), URL], check=True)
    if checksum(partial) != MD5:
        raise RuntimeError('Download checksum mismatch; remove the .part file and retry.')
    partial.replace(path)
print(f'Verified {path}')
